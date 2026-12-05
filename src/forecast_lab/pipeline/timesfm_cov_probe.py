"""Phase 8c probe: does TimesFM 3.0 use our covariates, and how slow is it with them?

The docs give the covariate shapes but not how ``univariate`` interacts with them. This runs
TimesFM 3.0 on the same 24 M5 series (val_1, last 1,024 days) as the 8a probe, four ways:

    A  no covariates, univariate=True    (the 8b setting)
    B  no covariates, univariate=False
    C  covariates,    univariate=False
    D  covariates,    univariate=True

and prints the time of each call, the mean forecast level, and how far each differs from A.
If D equals A, ``univariate=True`` ignores covariates; if C differs from B, the covariates
change the forecast. As in 8a, no accuracy is printed: 24 series say nothing about it.
"""

from __future__ import annotations

import argparse
import time
import traceback
from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import load_backtest_config, load_data_config
from forecast_lab.data.prepared import load_calendar, load_sales, load_series, prepared_dir
from forecast_lab.features.covariates import PAST_FUTURE, PAST_ONLY
from forecast_lab.models.timesfm_model import contexts, from_30, truncate
from forecast_lab.pipeline.backtest import M5_COLUMNS, validation_windows
from forecast_lab.pipeline.linear_backtest import prepare_window
from forecast_lab.pipeline.timesfm_backtest import covariate_factory, scored_rows
from forecast_lab.pipeline.timesfm_probe import peak_mb, select_rows

HORIZON = 28


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make probe-timesfm-cov``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-series", type=int, default=24)
    parser.add_argument("--context-days", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args(argv)

    import torch
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    torch.set_num_threads(args.threads)
    cfg = load_backtest_config(args.backtest_config)
    folder = prepared_dir(args.processed_dir, "m5", load_data_config(args.data_config))
    sales = load_sales(folder, columns=[*M5_COLUMNS, "sell_price"])
    series, calendar = load_series(folder), load_calendar(folder)
    if calendar is None:
        raise SystemExit("no calendar.parquet; covariates need it")
    window = [w for w in validation_windows(sales, cfg) if w.name == "val_1"][0]
    pw = prepare_window(sales, window, cfg, "m5")

    scored = scored_rows(pw)
    picked = select_rows(pw.ids[scored], series, args.n_series, args.seed)
    rows = scored[picked]
    ctx, _ = contexts(pw.y, rows, pw.origin)
    ctx = truncate(ctx, args.context_days)
    covs = covariate_factory(sales, calendar, pw, HORIZON)(rows, [len(c) for c in ctx])
    print(f"== TimesFM 3.0 covariate probe: {len(ctx)} series, context {min(map(len, ctx))}-"
          f"{max(map(len, ctx))} days")  # fmt: skip
    print(f"past+future covariates {PAST_FUTURE}: shape {covs.past_future[0].shape} (first series)")
    print(f"past-only covariates {PAST_ONLY}: shape {covs.past_only[0].shape} (first series)")
    pf = np.concatenate([c for c in covs.past_future], axis=1)
    print(f"share of days with SNAP {pf[0].mean():.3f}, with an event {pf[1].mean():.3f}; "
          f"price_rel range {min(c.min() for c in covs.past_only):.2f}-"
          f"{max(c.max() for c in covs.past_only):.2f}")  # fmt: skip

    t0 = time.perf_counter()
    model = TimesFM3Evaluator(
        ModelConfig(
            checkpoint_path="google/timesfm-3.0-pytorch", per_core_batch_size=32, device="cpu"
        )  # fmt: skip
    )
    print(f"loaded in {time.perf_counter() - t0:.0f}s, peak memory {peak_mb():.0f} MB")

    def call(with_cov: bool, univariate: bool) -> Any:
        extra = (
            {"past_only_covariates": covs.past_only, "past_future_covariates": covs.past_future}
            if with_cov
            else {}
        )
        return from_30(
            list(
                model.predict_batch(
                    ctx, horizon=HORIZON, return_quantiles=True, univariate=univariate, **extra
                )
            )  # fmt: skip
        )

    call(False, True)  # warm-up, not timed
    variants = {
        "A no cov, univariate=True": (False, True),
        "B no cov, univariate=False": (False, False),
        "C cov, univariate=False": (True, False),
        "D cov, univariate=True": (True, True),
    }
    results, rows_out = {}, []
    for label, (with_cov, univariate) in variants.items():
        t0 = time.perf_counter()
        try:
            out = call(with_cov, univariate)
        except Exception:
            traceback.print_exc()
            print(f"{label}: FAILED (see above)")
            continue
        seconds = time.perf_counter() - t0
        results[label] = out
        rows_out.append(
            {
                "variant": label,
                "seconds": round(seconds, 1),
                "s/series": round(seconds / len(ctx), 2),
                "mean forecast/day": round(float(out.mean.mean()), 3),
            }
        )
    base = results.get("A no cov, univariate=True")
    for row in rows_out:
        out = results[row["variant"]]
        row["max diff vs A"] = float(np.abs(out.mean - base.mean).max()) if base else float("nan")
    print(pd.DataFrame(rows_out).to_string(index=False))
    recent = float(np.mean([c[-28:].mean() for c in ctx]))
    print(f"recent level (last 28 days, all series): {recent:.3f}/day")
    if "B no cov, univariate=False" in results and "C cov, univariate=False" in results:
        b, c = results["B no cov, univariate=False"], results["C cov, univariate=False"]
        print(f"covariates change the forecast (C vs B): {not np.allclose(b.mean, c.mean)}")
    if base is not None and "D cov, univariate=True" in results:
        d = results["D cov, univariate=True"]
        print(f"univariate=True ignores covariates (D equals A): {np.allclose(base.mean, d.mean)}")
    print(f"peak memory {peak_mb():.0f} MB")


if __name__ == "__main__":
    main()
