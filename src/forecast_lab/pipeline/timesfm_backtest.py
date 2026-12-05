"""Phase 8b: backtest TimesFM 2.5 or 3.0 zero-shot (``make timesfm MODEL=3.0``).

For every validation window each scored series gets its last ``context_days`` days before the
origin (M5 Christmas filled, D-043); the model forecasts the next 28 days. Nothing is trained
or tuned, so all three validation windows are fair checks; the test window is never used.

Two rows come out of one run (D-052):

* ``timesfm_<v>``: the mean forecast, which is what a squared-error metric like WRMSSE needs.
* ``timesfm_<v>_median``: the model's own point forecast (the median), for comparison.

Both carry the deciles 0.1-0.9, so the report shows the coverage of the 80% interval; WSPL
needs quantiles down to 0.005 and waits for Phase 9.

A run takes hours on a CPU, so each finished window is saved to ``cache_dir`` and a rerun
skips it. The cache key covers the model, its settings, the dataset version and the window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    TimesFMConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_models_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepared import (
    dataset_version,
    load_calendar,
    load_sales,
    load_series,
    prepared_dir,
)
from forecast_lab.evaluation.metrics import KEYS, interval_report, quantile_col
from forecast_lab.evaluation.splits import Window, split
from forecast_lab.features.covariates import PAST_FUTURE, PAST_ONLY, Covariates, build_covariates
from forecast_lab.features.lags import CalendarInputs, Panel
from forecast_lab.models.timesfm_model import (
    DECILES,
    Predict,
    TimesFMOutput,
    contexts,
    truncate,
)
from forecast_lab.pipeline.backtest import (
    ModelResult,
    _md_table,
    class_table,
    resolve_windows,
    sales_columns,
    save_forecasts,
)
from forecast_lab.pipeline.lgbm_backtest import comparison_tables
from forecast_lab.pipeline.linear_backtest import PreparedWindow, prepare_window

MODEL_NAMES = {"2.5": "timesfm_2p5", "3.0": "timesfm_3p0"}
REFERENCE_REPORTS = ("baselines", "lightgbm", "lightgbm_tuned", "linear_ridge", "dlinear")
COV_SUFFIX = "_cov"
LICENCES = {
    "2.5": "Apache-2.0 weights",
    "3.0": "TimesFM Non-Commercial License v1.0 (benchmarking allowed, production use not)",
}


def cache_key(
    version: str,
    cfg: TimesFMConfig,
    version_of_data: str,
    window: str,
    covariates: bool = False,
) -> str:
    """Short hash of everything that changes the forecasts of one window."""
    payload: dict[str, Any] = {
        "version": version,
        "checkpoint": cfg.checkpoints[version],
        "context_days": cfg.context_days,
        "max_horizon": cfg.max_horizon,
        "batch_size": cfg.batch_size,
        "data": version_of_data,
        "window": window,
    }
    if covariates:  # keeps the keys of runs without covariates unchanged
        payload |= {
            "covariates": [*PAST_FUTURE, *PAST_ONLY],
            "covariate_univariate": cfg.covariate_univariate,
        }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def scored_rows(pw: PreparedWindow) -> np.ndarray:
    """Panel rows of the series that are scored in this window."""
    return np.flatnonzero(np.isin(pw.ids.astype(str), list(pw.scored_ids)))


def forecast_window(
    predict: Predict,
    pw: PreparedWindow,
    cfg: TimesFMConfig,
    horizon: int,
    log: Callable[[str], None] | None = None,
    make_covariates: Callable[[np.ndarray, list[int]], Covariates] | None = None,
) -> tuple[np.ndarray, TimesFMOutput]:
    """Forecast every scored series of one window, chunk by chunk, with progress lines.

    ``make_covariates(rows, context_lengths)`` builds covariates matching the contexts.

    Returns:
        The series ids (in row order) and the clipped forecasts.
    """
    rows = scored_rows(pw)
    ctx, inner_nan = contexts(pw.y, rows, pw.origin)
    ctx = truncate(ctx, cfg.context_days)
    if inner_nan and log:
        log(f" note: {inner_nan} NaN days inside contexts were filled with 0")
    covs = make_covariates(rows, [len(c) for c in ctx]) if make_covariates else None
    parts: list[TimesFMOutput] = []
    started = time.perf_counter()
    for start in range(0, len(ctx), cfg.chunk_series):
        stop = start + cfg.chunk_series
        if covs is None:
            parts.append(predict(ctx[start:stop], horizon))
        else:
            parts.append(predict(ctx[start:stop], horizon, covariates=covs.slice(start, stop)))
        done = min(start + cfg.chunk_series, len(ctx))
        if log:
            spent = time.perf_counter() - started
            left = spent / done * (len(ctx) - done)
            log(f" {done}/{len(ctx)} series, {spent / 60:.1f} min, about {left / 60:.1f} min left")
    return pw.ids[rows].astype(str), TimesFMOutput.concat(parts).clipped()


def covariate_factory(
    sales: pd.DataFrame,
    calendar: pd.DataFrame,
    pw: PreparedWindow,
    horizon: int,
) -> Callable[[np.ndarray, list[int]], Covariates]:
    """Covariate builder for one window: prices up to the origin, SNAP and events throughout.

    Raises:
        ValueError: If the price panel's series differ from the window's.
    """
    train, _ = split(sales, pw.window)
    panel = Panel.from_long(
        train[["unique_id", "ds", "y", "sell_price"]], horizon, pw.window.train_end, with_price=True
    )
    if not np.array_equal(panel.ids.astype(str), pw.ids.astype(str)) or panel.origin != pw.origin:
        raise ValueError("price panel and window history are not aligned")
    first = sales.drop_duplicates("unique_id")
    states = pd.Series(first["state_id"].to_numpy(), index=first["unique_id"].astype(str))
    cal = CalendarInputs.from_frame(
        calendar, panel, states.reindex(panel.ids.astype(str)).to_numpy()
    )
    return lambda rows, lengths: build_covariates(panel, cal, rows, lengths, horizon)


def save_cache(path: Path, ids: np.ndarray, out: TimesFMOutput, seconds: float) -> None:
    """Write one finished window (compressed numpy archive)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, ids=ids, mean=out.mean, point=out.point, deciles=out.deciles, seconds=seconds
    )
    tmp.replace(path)  # never leave a half-written file under the real name


def load_cache(path: Path) -> tuple[np.ndarray, TimesFMOutput, float]:
    """Read a window written by :func:`save_cache`."""
    with np.load(path, allow_pickle=False) as data:
        out = TimesFMOutput(data["mean"], data["point"], data["deciles"])
        return data["ids"], out, float(data["seconds"])


def to_frame(
    ids: np.ndarray, dates: pd.DatetimeIndex, y_hat: np.ndarray, deciles: np.ndarray
) -> pd.DataFrame:
    """Long forecast frame: ``unique_id, ds, y_hat`` and ``q0.1 ... q0.9``."""
    n, horizon = y_hat.shape
    frame = pd.DataFrame(
        {
            "unique_id": np.repeat(ids, horizon),
            "ds": np.tile(dates[:horizon], n),
            "y_hat": y_hat.ravel(),
        }
    )
    for k, q in enumerate(DECILES):
        frame[quantile_col(q)] = deciles[..., k].ravel()
    return frame


def decile_intervals(pw: PreparedWindow, frame: pd.DataFrame) -> dict[str, float]:
    """Coverage and mean width of the 80% interval (0.1-0.9) on the scored item x store rows."""
    scored = pw.scorer.actual.merge(
        frame.astype({"unique_id": str}), on=KEYS, how="inner", validate="one_to_one"
    )
    report = interval_report(scored, DECILES).set_index("nominal")
    return {
        "coverage_80": float(report.loc[0.8, "coverage"]),
        "width_80": float(report.loc[0.8, "mean_width"]),
    }


def run_timesfm(
    sales: pd.DataFrame,
    cfg: BacktestConfig,
    tf_cfg: TimesFMConfig,
    version: str,
    dataset: str,
    data_version: str,
    cache_root: Path,
    loader: Callable[[str, TimesFMConfig], Predict] | None = None,
    log: bool = True,
    calendar: pd.DataFrame | None = None,
    windows: list[Window] | None = None,
) -> tuple[ModelResult, ModelResult]:
    """Forecast and score one TimesFM version on every validation window.

    The model is loaded only if some window is not in the cache yet. With a ``calendar``
    (M5 only) TimesFM 3.0 also gets SNAP, event and price covariates and the model name ends
    in ``_cov``.

    Args:
        sales: Prepared long sales.
        cfg: Backtest settings.
        tf_cfg: TimesFM settings.
        version: ``"2.5"`` or ``"3.0"``.
        dataset: ``"m5"`` or ``"electricity"``.
        data_version: Dataset version, part of the cache key.
        cache_root: Folder of the finished-window cache.
        loader: Replaces :func:`timesfm_model.load` (tests).
        log: Print progress.
        calendar: M5 calendar; given, 3.0 also gets covariates.
        windows: Windows to run (default: the validation windows).

    Raises:
        ValueError: If covariates are asked for with TimesFM 2.5.

    Returns:
        The mean-forecast result and the median (point) result.
    """
    if loader is None:
        from forecast_lab.models.timesfm_model import load as loader
    with_cov = calendar is not None
    if with_cov and version != "3.0":
        raise ValueError("covariates are used with TimesFM 3.0 only")
    name = MODEL_NAMES[version] + (COV_SUFFIX if with_cov else "")
    mean_res, median_res = ModelResult(name), ModelResult(f"{name}_median")
    predict: Predict | None = None

    for window in resolve_windows(sales, cfg, windows):
        pw = prepare_window(sales, window, cfg, dataset)
        key = cache_key(version, tf_cfg, data_version, window.name, with_cov)
        path = cache_root / name / f"{window.name}_{key}.npz"
        prefix = f"[{dataset}] {name} {window.name}"
        printer = (lambda msg, p=prefix: print(f"{p}{msg}", flush=True)) if log else None
        if path.is_file():
            ids, out, seconds = load_cache(path)
            if printer:
                printer(f": loaded from cache ({path.name})")
        else:
            if predict is None:
                t0 = time.perf_counter()
                predict = loader(version, tf_cfg)
                if printer:
                    printer(f": model loaded in {time.perf_counter() - t0:.0f}s")
            t0 = time.perf_counter()
            factory = covariate_factory(sales, calendar, pw, cfg.horizon) if with_cov else None
            ids, out = forecast_window(predict, pw, tf_cfg, cfg.horizon, printer, factory)
            seconds = time.perf_counter() - t0
            save_cache(path, ids, out, seconds)

        for res, y_hat in ((mean_res, out.mean), (median_res, out.point)):
            frame = to_frame(ids, pw.forecast_dates, y_hat, out.deciles)
            metrics, bottom = pw.scorer.score_detail(frame)
            metrics |= decile_intervals(pw, frame) | {"forecast_seconds": seconds}
            res.by_window[window.name] = metrics
            res.bottom.append(bottom.assign(window=window.name))
            res.forecasts[window.name] = frame
            res.seconds += seconds
        if printer:
            m, md = mean_res.by_window[window.name], median_res.by_window[window.name]
            printer(
                f": {seconds / 60:.1f} min, WRMSSE mean {m['wrmsse']:.4f} / median "
                f"{md['wrmsse']:.4f}, 80% coverage {m['coverage_80']:.3f}"
            )
    return mean_res, median_res


# ---------------------------------------------------------------- report


def load_references(
    reports_dir: Path, dataset: str, tag: str, own: set[str]
) -> dict[str, Any] | None:
    """Saved results of earlier phases (and the other TimesFM version, if run)."""
    models: dict[str, Any] = {}
    sources = (*REFERENCE_REPORTS, *MODEL_NAMES.values(), MODEL_NAMES["3.0"] + COV_SUFFIX)
    for source in sources:
        path = reports_dir / f"{source}_{dataset}_{tag}.json"
        if path.is_file():
            models |= json.loads(path.read_text(encoding="utf-8"))["models"]
    for name in own:
        models.pop(name, None)
    return {"models": models} if models else None


def interval_table(results: tuple[ModelResult, ...]) -> pd.DataFrame:
    """80% interval coverage and width per window (nominal coverage 0.80)."""
    rows = {}
    for res in results:
        row: dict[str, float] = {}
        for window, m in res.by_window.items():
            row[f"coverage {window}"] = m["coverage_80"]
            row[f"width {window}"] = m["width_80"]
        rows[res.name] = row
    return pd.DataFrame(rows).T


def write_report(
    mean_res: ModelResult,
    median_res: ModelResult,
    series: pd.DataFrame,
    references: dict[str, Any] | None,
    tf_cfg: TimesFMConfig,
    version: str,
    dataset: str,
    tag: str,
    provenance: dict[str, str],
    reports_dir: Path,
    covariates: bool = False,
) -> Path:
    """Write ``reports/timesfm_<v>_<dataset>_<tag>.md|json``. Numbers only, no conclusions."""
    median_entry = {
        median_res.name: {"mean": median_res.mean_metrics(), "by_window": median_res.by_window}
    }
    refs = {"models": {**(references or {}).get("models", {}), **median_entry}}
    head, levels = comparison_tables(mean_res, refs)
    classes = class_table({mean_res.name: mean_res, median_res.name: median_res}, series)
    intervals = interval_table((mean_res, median_res))
    warning = (
        [
            "**Possibly memorised (D-051):** TimesFM's pretraining data includes an hourly "
            "version of the UCI electricity data, so these scores support no claim.",
            "",
        ]
        if dataset == "electricity"
        else []
    )
    seconds = {w: m["forecast_seconds"] for w, m in mean_res.by_window.items()}
    lines = [
        f"# {mean_res.name}: {dataset} ({tag})",
        "",
        "Validation windows only; the test window stays locked until Phase 10.",
        "Zero-shot: nothing was trained or tuned on these windows.",
        "",
        *warning,
        f"- checkpoint: `{tf_cfg.checkpoints[version]}` ({LICENCES[version]})",
        f"- context: last {tf_cfg.context_days} days per series; forecasts clipped at 0",
        *(
            [
                f"- covariates: {', '.join(PAST_FUTURE)} (past and future), "
                f"{', '.join(PAST_ONLY)} (past only); univariate={tf_cfg.covariate_univariate}"
            ]
            if covariates
            else []
        ),
        f"- `{mean_res.name}` = mean forecast (scored); `{median_res.name}` = the model's own "
        "point forecast (median)",
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        "",
        "## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)",
        "",
        *_md_table(head, "model"),
        "",
        "## RMSSE per aggregation level (mean over validation windows)",
        "",
        *_md_table(levels, "model"),
        "",
        "## 80% interval (quantiles 0.1 to 0.9) on item x store rows, nominal coverage 0.80",
        "",
        *_md_table(intervals, "forecast"),
        "",
        "## Median item x store RMSSE by demand class (validation windows pooled)",
        "",
        *_md_table(classes, "model"),
        "",
        "Forecast minutes per window: "
        + ", ".join(f"{w} {s / 60:.1f}" for w, s in seconds.items())
        + " (0 or old values mean the window came from the cache).",
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"{mean_res.name}_{dataset}_{tag}"
    payload = {
        "dataset": dataset,
        "subset": tag,
        "provenance": provenance,
        "windows": list(mean_res.by_window),
        "settings": tf_cfg.model_dump(mode="json") | {"version": version, "covariates": covariates},
        "models": {
            r.name: {"mean": r.mean_metrics(), "by_window": r.by_window}
            for r in (mean_res, median_res)
        },
    }
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return stem.with_suffix(".md")


def log_to_mlflow(
    results: tuple[ModelResult, ...],
    version: str,
    raw_cfg: dict[str, Any],
    project_base: Path,
    data_version: str,
    dataset: str,
    tag: str,
    report: Path,
    covariates: bool = False,
) -> list[str]:
    """One MLflow run per row (mean and median); returns the run ids."""
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(project_base)
    run_ids = []
    for res in results:
        tags = {
            "stage": "backtest",
            "phase": "8b",
            "model": res.name,
            "model_family": "foundation",
            "dataset": dataset,
            "subset": tag,
            "zero_shot": "true",
            "possibly_memorised": str(dataset == "electricity").lower(),
            "covariates": str(covariates).lower(),
        }
        with tracked_run(
            f"{res.name}-{dataset}", project.tracking, raw_cfg, data_version, tags
        ) as run:
            mlflow.log_params(
                {f"timesfm.{k}": str(v) for k, v in raw_cfg["models"]["timesfm"].items()}
            )
            mlflow.log_param("timesfm_version", version)
            mlflow.log_metrics(res.mean_metrics())
            for window, metrics in res.by_window.items():
                mlflow.log_metrics({f"{k}_{window}": v for k, v in metrics.items()})
            mlflow.log_artifact(str(report))
            run_ids.append(run.info.run_id)
    return run_ids


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make timesfm MODEL=3.0``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), required=True)
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="all")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--forecasts-dir", default="data/interim/forecasts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    parser.add_argument(
        "--covariates", action="store_true", help="3.0 with SNAP, event and price inputs (M5)"
    )
    args = parser.parse_args(argv)
    if args.covariates and args.model != "3.0":
        parser.error("--covariates needs --model 3.0")

    cfg = load_backtest_config(args.backtest_config)
    tf_cfg = load_models_config(args.models_config).timesfm
    data_cfg = load_data_config(args.data_config)
    raw_cfg = deep_merge(
        deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config)),
        load_yaml(args.models_config),
    )
    if args.subset:
        data_cfg = data_cfg.model_copy(
            update={"subset": data_cfg.subset.model_copy(update={"mode": args.subset})}
        )
    raw_cfg = deep_merge(raw_cfg, {"data": {"subset": data_cfg.subset.model_dump(mode="json")}})
    reports = Path(args.reports_dir)

    for dataset in ("m5", "electricity"):
        if args.dataset not in (dataset, "all"):
            continue
        if args.covariates and dataset != "m5":
            print(f"[{dataset}] skipped: covariates exist for M5 only")
            continue
        folder = prepared_dir(args.processed_dir, dataset, data_cfg)
        sales, series = load_sales(folder, columns=sales_columns(dataset)), load_series(folder)
        calendar = load_calendar(folder) if args.covariates else None
        if args.covariates and calendar is None:
            raise SystemExit(f"[{dataset}] no calendar.parquet in {folder}")
        tag, version = folder.name, dataset_version(folder)
        provenance = {"dataset_version": version, "config_hash": config_hash(raw_cfg)}
        started = time.perf_counter()
        cache_root = Path(tf_cfg.cache_dir) / dataset / tag
        mean_res, median_res = run_timesfm(
            sales, cfg, tf_cfg, args.model, dataset, version, cache_root, calendar=calendar
        )
        own = {mean_res.name, median_res.name}
        references = load_references(reports, dataset, tag, own)
        report = write_report(
            mean_res,
            median_res,
            series,
            references,
            tf_cfg,
            args.model,
            dataset,
            tag,
            provenance,
            reports,
        )
        save_forecasts(
            {mean_res.name: mean_res, median_res.name: median_res},
            Path(args.forecasts_dir) / dataset / tag,
        )
        print(f"[{dataset}] wrote {report} in {(time.perf_counter() - started) / 60:.1f} min")
        if not args.no_track:
            ids = log_to_mlflow(
                (mean_res, median_res),
                args.model,
                raw_cfg,
                Path(args.base_config),
                version,
                dataset,
                tag,
                report,
            )
            print(f"[{dataset}] logged MLflow runs {', '.join(ids)}")
        refs = {
            "models": {
                **(references or {}).get("models", {}),
                median_res.name: {
                    "mean": median_res.mean_metrics(),
                    "by_window": median_res.by_window,
                },
            }
        }
        head, _ = comparison_tables(mean_res, refs)
        print(head.round(4).to_string())


if __name__ == "__main__":
    main()
