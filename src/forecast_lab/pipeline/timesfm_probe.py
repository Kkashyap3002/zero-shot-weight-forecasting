"""Phase 8a: probe TimesFM 2.5 and 3.0 on CPU before writing the real backtest.

``make probe-timesfm`` runs this once per model, each in its own process so the peak memory
of one does not hide the other. It forecasts a small, fixed sample of M5 series from the
``val_1`` history and prints:

* package versions and the signatures of the calls we will use (the real API, not the docs),
* the type and shape of what the model returns,
* load time, seconds per series and peak memory, and an estimate for the full backtest,
* whether a second identical call gives identical numbers.

It prints no accuracy numbers on purpose: 24 series say nothing about the model, and the
probe only has to show that the model runs, how fast, and in what format. The only check on
the values is a scale check (forecast mean next to the recent history mean).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import platform
import resource
import time
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import load_backtest_config, load_data_config
from forecast_lab.data.prepared import load_sales, load_series, prepared_dir
from forecast_lab.pipeline.backtest import M5_COLUMNS, validation_windows
from forecast_lab.pipeline.linear_backtest import PreparedWindow, prepare_window

HORIZON = 28
CHECKPOINTS = {
    "2.5": "google/timesfm-2.5-200m-pytorch",
    "3.0": "google/timesfm-3.0-pytorch",
}
FULL_RUN_SERIES = {"m5": 1520 * 3, "electricity": 370 * 3}  # series x validation windows


def select_rows(ids: np.ndarray, series: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """Row positions of ``n`` series, spread over the demand classes, fixed by ``seed``.

    Each class gets a share of ``n`` proportional to its size (at least one), so the probe
    sees intermittent and smooth series alike.
    """
    classes = series.set_index("unique_id")["demand_class"].reindex(ids.astype(str))
    counts = classes.value_counts()
    takes = {c: max(1, round(n * size / counts.sum())) for c, size in counts.items()}
    while sum(takes.values()) > n and max(takes.values()) > 1:  # trim the largest class
        takes[max(takes, key=lambda c: takes[c])] -= 1
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for cls, take in takes.items():
        rows = np.flatnonzero((classes == cls).to_numpy())
        picked.extend(rng.choice(rows, size=min(take, len(rows)), replace=False).tolist())
    return np.array(sorted(picked))


def contexts(y: np.ndarray, rows: np.ndarray, origin: int) -> tuple[list[np.ndarray], int]:
    """History up to and including ``origin`` for each row, days before launch removed.

    Returns:
        The float32 contexts and how many NaN days were left inside a context after the
        launch (filled with 0; expected to be 0 for prepared data).
    """
    out, inner_nan = [], 0
    for r in rows:
        h = y[r, : origin + 1]
        live = np.flatnonzero(~np.isnan(h))
        h = h[live[0] :] if len(live) else h[-1:]
        inner_nan += int(np.isnan(h).sum())
        out.append(np.nan_to_num(h, nan=0.0).astype(np.float32))
    return out, inner_nan


def _signature(obj: Any, name: str) -> str:
    fn = getattr(obj, name, None)
    if fn is None:
        return f"{name}: not found"
    try:
        return f"{name}{inspect.signature(fn)}"
    except (TypeError, ValueError):
        return f"{name}: signature not available"


def _describe(value: Any, depth: int = 0) -> str:
    pad = "  " * depth
    if hasattr(value, "shape"):
        return f"{pad}{type(value).__name__} shape={tuple(value.shape)} dtype={value.dtype}"
    if isinstance(value, (list, tuple)):
        head = f"{pad}{type(value).__name__} of {len(value)}"
        return head + ("\n" + _describe(value[0], depth + 1) if value else "")
    fields = {k: v for k, v in vars(value).items()} if hasattr(value, "__dict__") else {}
    if fields:
        inner = "\n".join(f"{pad}  .{k}: {_describe(v).strip()}" for k, v in fields.items())
        return f"{pad}{type(value).__name__}\n{inner}"
    return f"{pad}{type(value).__name__}: {value!r}"[:200]


def peak_mb() -> float:
    """Peak resident memory of this process so far (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ---------------------------------------------------------------- per-model adapters


def load_25() -> tuple[Any, Callable[[list[np.ndarray]], Any]]:
    """TimesFM 2.5 with the model card's settings, compiled for CPU without torch.compile."""
    import timesfm

    print(_signature(timesfm.TimesFM_2p5_200M_torch, "from_pretrained"))
    print(_signature(timesfm.TimesFM_2p5_200M_torch, "forecast"))
    print("ForecastConfig fields:", list(inspect.signature(timesfm.ForecastConfig).parameters))
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(CHECKPOINTS["2.5"], torch_compile=False)
    model.compile(
        timesfm.ForecastConfig(
            max_context=2048,
            max_horizon=256,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    return model, lambda ctx: model.forecast(horizon=HORIZON, inputs=ctx)


def load_30() -> tuple[Any, Callable[[list[np.ndarray]], Any]]:
    """TimesFM 3.0 on CPU, each series on its own (``univariate=True``).

    ``predict_batch`` returns a generator, so it is turned into a list: nothing is computed
    until it is consumed.
    """
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    print("ModelConfig fields:", list(inspect.signature(ModelConfig).parameters))
    print(_signature(TimesFM3Evaluator, "predict_batch"))
    config = ModelConfig(checkpoint_path=CHECKPOINTS["3.0"], per_core_batch_size=32, device="cpu")
    model = TimesFM3Evaluator(config)
    return model, lambda ctx: list(
        model.predict_batch(ctx, horizon=HORIZON, return_quantiles=True, univariate=True)
    )


def point_forecast(version: str, raw: Any) -> np.ndarray:
    """``(n, HORIZON)`` point forecasts from either model's raw output."""
    if version == "2.5":
        return np.asarray(raw[0], dtype=float)
    return np.stack([np.asarray(o.forecast, dtype=float) for o in raw])


def quantile_forecast(version: str, raw: Any) -> np.ndarray:
    """``(n, HORIZON, k)`` quantile forecasts as returned (2.5: mean first, then 0.1-0.9)."""
    if version == "2.5":
        return np.asarray(raw[1], dtype=float)
    return np.stack([np.asarray(o.quantiles, dtype=float) for o in raw])


def mean_forecast(version: str, raw: Any) -> np.ndarray:
    """``(n, HORIZON)`` mean forecasts: 2.5's mean column, or 3.0's average of its quantiles."""
    if version == "2.5":
        return np.asarray(raw[1], dtype=float)[..., 0]
    return quantile_forecast(version, raw).mean(axis=-1)


def truncate(ctx: list[np.ndarray], days: int | None) -> list[np.ndarray]:
    """Keep only the last ``days`` days of every context (``None`` keeps everything)."""
    return ctx if days is None else [c[-days:] for c in ctx]


# ---------------------------------------------------------------- main


def probe_window(
    processed_dir: str, data_config: str, backtest_config: str
) -> tuple[PreparedWindow, pd.DataFrame]:
    """The M5 ``val_1`` history (with the hierarchy columns the scorer needs) and series table."""
    cfg = load_backtest_config(backtest_config)
    folder = prepared_dir(processed_dir, "m5", load_data_config(data_config))
    sales = load_sales(folder, columns=M5_COLUMNS)
    window = [w for w in validation_windows(sales, cfg) if w.name == "val_1"][0]
    return prepare_window(sales, window, cfg, "m5"), load_series(folder)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make probe-timesfm``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(CHECKPOINTS), required=True)
    parser.add_argument("--n-series", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--context-days", type=int, default=None, help="keep the last N days")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    print(f"== TimesFM {args.model} probe")
    print(f"python {platform.python_version()}, torch {torch.__version__}, threads {args.threads}")
    print(f"timesfm package {importlib.metadata.version('timesfm')}")

    pw, series = probe_window(args.processed_dir, args.data_config, args.backtest_config)
    rows = select_rows(pw.ids, series, args.n_series, args.seed)
    ctx, inner_nan = contexts(pw.y, rows, pw.origin)
    ctx = truncate(ctx, args.context_days)
    lengths = [len(c) for c in ctx]
    print(
        f"window val_1, origin {pw.forecast_dates[0].date()} - 1 day; {len(ctx)} series, "
        f"context {min(lengths)}-{max(lengths)} days, NaN inside contexts: {inner_nan}"
    )

    t0 = time.perf_counter()
    try:
        _, predict = (load_25 if args.model == "2.5" else load_30)()
    except Exception:
        traceback.print_exc()
        raise SystemExit(f"TimesFM {args.model}: loading failed (see above)") from None
    load_s = time.perf_counter() - t0
    print(f"loaded in {load_s:.1f}s, peak memory {peak_mb():.0f} MB")

    timings, outputs = [], []
    for attempt in (1, 2):
        t0 = time.perf_counter()
        try:
            raw = predict(ctx)
        except Exception:
            traceback.print_exc()
            raise SystemExit(f"TimesFM {args.model}: forecast failed (see above)") from None
        timings.append(time.perf_counter() - t0)
        outputs.append(raw)
        print(f"forecast call {attempt}: {timings[-1]:.1f}s for {len(ctx)} series")

    print("raw output:\n" + _describe(outputs[0]))
    print(f"forecasts returned: {len(outputs[0]) if args.model == '3.0' else len(outputs[0][0])}")
    p1, p2 = point_forecast(args.model, outputs[0]), point_forecast(args.model, outputs[1])
    q1 = quantile_forecast(args.model, outputs[0])
    print(f"point forecast shape {p1.shape}, quantile forecast shape {q1.shape}")
    diff = float(np.abs(p1 - p2).max())
    print(f"identical on a second call: {np.array_equal(p1, p2)} (max diff {diff:.2e})")
    print(f"negative point forecasts: {(p1 < 0).sum()} of {p1.size}")
    crossing = (np.diff(q1[..., -9:], axis=-1) < -1e-9).sum()
    print(f"quantile crossings among the last 9 columns: {crossing}")

    m1 = mean_forecast(args.model, outputs[0])
    recent = np.array([float(np.mean(c[-28:])) for c in ctx])
    scale = pd.DataFrame(
        {
            "series": pw.ids[rows].astype(str),
            "last 28 days mean": recent,
            "point forecast": p1.mean(axis=1),
            "mean forecast": m1.mean(axis=1),
        }
    )
    print("scale check (first 8 series, values averaged over the 28 days):")
    print(scale.head(8).round(3).to_string(index=False))
    print(
        f"all {len(ctx)} series: last 28 days {recent.mean():.3f}/day, point forecast "
        f"{p1.mean():.3f}/day, mean forecast {m1.mean():.3f}/day"
    )

    per_series = min(timings) / len(ctx)
    print(f"seconds per series: {per_series:.3f}; peak memory {peak_mb():.0f} MB")
    for dataset, n in FULL_RUN_SERIES.items():
        print(f"estimate for {dataset} ({n} forecasts): {per_series * n / 60:.1f} min + load")


if __name__ == "__main__":
    main()
