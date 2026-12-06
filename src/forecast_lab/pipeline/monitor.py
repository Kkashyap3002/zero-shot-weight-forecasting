"""Phase 11b: drift monitoring (``make monitor``).

Two checks for the production model (tuned LightGBM with its conformal quantiles):

* **Input drift**, available at once: PSI of per-series 28-day statistics (mean demand, share of
  zero days, price change) in the 28 days before an origin, against the year before
  (``monitoring.drift``).
* **Performance drift**, available once a window's actuals arrive: WRMSSE, bias and interval
  coverage.

There are no actuals after the last day of data, so performance is shown as a **replay**: the four
scored windows (val_3, val_2, val_1, test) are treated as if they arrived one after another in
production. Each window's quantiles are calibrated only on the windows before it, and its accuracy
is compared only with the windows before it, exactly as a live system would see them. The latest
block (the input of the production forecast) gets input drift only. Thresholds are in
``configs/models.yaml`` (``monitoring``) and were fixed before the first run (D-066).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    ConformalConfig,
    MonitoringConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_models_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepared import dataset_version, load_sales, prepared_dir
from forecast_lab.evaluation.metrics import KEYS, WindowScorer
from forecast_lab.evaluation.splits import drop_excluded_days, split
from forecast_lab.monitoring.drift import STATS, input_drift, psi_status
from forecast_lab.pipeline.backtest import _md_table, sales_columns
from forecast_lab.pipeline.conformal_backtest import uncertainty_scores
from forecast_lab.pipeline.forecast import calibration_windows, residual_files
from forecast_lab.uncertainty.conformal import (
    Calibration,
    ConformalSpec,
    scaled_residuals,
    series_scale,
)

ORDER = {"n/a": 0, "ok": 1, "warn": 2, "alert": 3}


def worst(statuses: list[str]) -> str:
    """The most serious status in a list (``n/a`` < ``ok`` < ``warn`` < ``alert``)."""
    return max(statuses, key=ORDER.__getitem__) if statuses else "n/a"


def drift_row(
    sales: pd.DataFrame, end: pd.Timestamp, cfg: BacktestConfig, mon: MonitoringConfig
) -> dict:
    """Input-drift numbers and statuses for the block ending at ``end``."""
    out = input_drift(sales, end, cfg.horizon, mon.reference_blocks, mon.psi_bins)
    for s in STATS:
        out[f"status_{s}"] = psi_status(out[f"psi_{s}"], mon.psi_warn, mon.psi_alert)
    out["input_status"] = worst([out[f"status_{s}"] for s in STATS])
    return out


def replay(
    sales: pd.DataFrame,
    cfg: BacktestConfig,
    mon: MonitoringConfig,
    conf: ConformalConfig,
    entry: dict,
    files: dict[str, Path],
    dataset: str,
) -> pd.DataFrame:
    """One row per scored window, oldest first, as production would have seen it.

    Returns:
        Input drift at each window's origin, then WRMSSE, bias, coverage and their statuses.
    """
    quantiles = cfg.quantiles
    spec = ConformalSpec(scale=entry["scale"], grouping=entry["grouping"], base=entry["method"])
    residuals: list[pd.DataFrame] = []
    seen: list[str] = []  # windows whose residuals are in ``residuals``
    earlier: list[float] = []
    rows = []
    for window in calibration_windows(sales, cfg):
        if window.name not in files:
            continue
        train, actual = split(sales, window)
        scorer = WindowScorer(train, actual, cfg, dataset)
        fc = pd.read_parquet(files[window.name])
        scale = series_scale(train, cfg.horizon, spec.scale, conf.scale_floor)
        point = scorer.score(fc[[*KEYS, "y_hat"]])
        row = {"window": window.name, "origin": str(window.train_end.date())}
        row |= drift_row(sales, window.train_end, cfg, mon)
        mean_demand = float(scorer.actual["y"].mean())
        row |= {
            "wrmsse": point["wrmsse"],
            "rmsse_total": point["rmsse_total"],
            "bias": point["bias"],
            "bias_share": abs(point["bias"]) / mean_demand if mean_demand > 0 else np.nan,
        }
        if earlier:
            limit = (1 + mon.wrmsse_tolerance) * max(earlier)
            row["status_wrmsse"] = "alert" if point["wrmsse"] > limit else "ok"
        else:
            row["status_wrmsse"] = "n/a"  # nothing earlier to compare with
        row["status_bias"] = "alert" if row["bias_share"] > mon.bias_share_alert else "ok"
        if residuals:
            cal = Calibration.fit(residuals, quantiles, spec)
            quant = cal.apply(fc, scale, window.test_start)
            unc = uncertainty_scores(scorer, quant, quantiles)
            row |= {k: unc[k] for k in ("wspl", "coverage_95", "coverage_99")}
            low = unc["coverage_95"] < mon.coverage95_min or unc["coverage_99"] < mon.coverage99_min
            row["status_coverage"] = "alert" if low else "ok"
            row["calibrated_on"] = ", ".join(seen)
        else:
            row["status_coverage"] = "n/a"  # no earlier window to calibrate on
            row["calibrated_on"] = "-"
        row["performance_status"] = worst(
            [row["status_wrmsse"], row["status_bias"], row["status_coverage"]]
        )
        rows.append(row)
        earlier.append(point["wrmsse"])
        seen.append(window.name)
        exclude = cfg.exclude_for(dataset)
        residuals.append(
            scaled_residuals(
                fc, drop_excluded_days(actual, exclude), scale, window.test_start, quantiles, spec
            )
        )
    return pd.DataFrame(rows).set_index("window")


def write_report(
    windows: pd.DataFrame,
    latest: dict,
    mon: MonitoringConfig,
    dataset: str,
    tag: str,
    provenance: dict[str, str],
    reports_dir: Path,
) -> Path:
    """Write ``reports/monitor_<dataset>_<tag>.md|json``. Numbers and statuses only."""
    drift_cols = [f"psi_{s}" for s in STATS] + ["silent_series", "new_series", "input_status"]
    perf_cols = [
        "wrmsse",
        "rmsse_total",
        "bias",
        "bias_share",
        "coverage_95",
        "coverage_99",
        "calibrated_on",
        "performance_status",
    ]
    latest_row = pd.DataFrame([latest], index=[f"latest ({latest['origin']})"])
    drift = pd.concat([windows, latest_row])[["origin", *drift_cols]]
    lines = [
        f"# Drift monitoring: {dataset} ({tag})",
        "",
        "Production model: tuned LightGBM with conformal quantiles (D-065). **Performance rows are "
        "a replay** of the four scored windows, as if they arrived one after another: each "
        "window's quantiles are calibrated only on earlier windows and its accuracy is compared "
        "only with earlier windows. The latest block is the input of the production forecast; "
        "its actuals do not exist in this dataset.",
        "",
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        f"- thresholds (D-066): PSI warn {mon.psi_warn}, alert {mon.psi_alert}; WRMSSE alert above "
        f"{1 + mon.wrmsse_tolerance:.2f}x the worst earlier window; |bias| above "
        f"{mon.bias_share_alert:.0%} of mean demand; coverage below {mon.coverage95_min} (95%) "
        f"or {mon.coverage99_min} (99%)",
        "",
        "## Input drift (28 days before each origin vs the year before)",
        "",
        *_md_table(drift, "block"),
        "",
        "## Performance replay",
        "",
        *_md_table(windows[perf_cols], "window"),
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"monitor_{dataset}_{tag}"
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "provenance": provenance,
        "thresholds": mon.model_dump(mode="json"),
        "windows": json.loads(windows.to_json(orient="index")),
        "latest": latest,
    }
    stem.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, default=float) + "\n", "utf-8"
    )
    return stem.with_suffix(".md")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make monitor``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--forecasts-dir", default="data/interim/forecasts")
    parser.add_argument("--test-forecasts-dir", default="data/interim/test_forecasts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    dataset = "m5"
    cfg = load_backtest_config(args.backtest_config)
    models = load_models_config(args.models_config)
    prod, conf, mon = models.production, models.conformal, models.monitoring
    data_cfg = load_data_config(args.data_config)
    if args.subset:
        data_cfg = data_cfg.model_copy(
            update={"subset": data_cfg.subset.model_copy(update={"mode": args.subset})}
        )
    folder = prepared_dir(args.processed_dir, dataset, data_cfg)
    tag = folder.name
    reports = Path(args.reports_dir)
    choice = json.loads((reports / f"conformal_{dataset}_{tag}.json").read_text("utf-8"))
    entry = choice["chosen"][prod.conformal_entry]
    sales = load_sales(folder, columns=sales_columns(dataset))
    files = residual_files(
        sales,
        cfg,
        prod,
        Path(args.forecasts_dir) / dataset / tag,
        Path(args.test_forecasts_dir) / dataset / tag,
    )
    windows = replay(sales, cfg, mon, conf, entry, files, dataset)
    last = pd.Timestamp(sales["ds"].max())
    latest = {"origin": str(last.date())} | drift_row(sales, last, cfg, mon)
    latest |= {"performance_status": "awaiting actuals"}
    raw_cfg = deep_merge(
        deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config)),
        {"monitoring": mon.model_dump(mode="json")},
    )
    version = dataset_version(folder)
    provenance = {"dataset_version": version, "config_hash": config_hash(raw_cfg)}
    report = write_report(windows, latest, mon, dataset, tag, provenance, reports)
    print(f"[{dataset}] wrote {report}")
    show = ["origin", *[f"psi_{s}" for s in STATS], "input_status"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pd.concat([windows[show], pd.DataFrame([latest], index=["latest"])[show]]).round(3))
        perf = ["wrmsse", "bias", "coverage_95", "coverage_99", "performance_status"]
        print(windows[perf].round(4))
    if not args.no_track:
        _log(windows, latest, raw_cfg, Path(args.base_config), version, tag, report)


def _log(
    windows: pd.DataFrame,
    latest: dict,
    raw_cfg: dict,
    base: Path,
    version: str,
    tag: str,
    report: Path,
) -> None:
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(base)
    tags = {"stage": "monitoring", "phase": "11", "dataset": "m5", "subset": tag}
    with tracked_run("monitor-m5", project.tracking, raw_cfg, version, tags):
        for name, row in windows.iterrows():
            for k in ("wrmsse", "bias", "coverage_95", "coverage_99", *[f"psi_{s}" for s in STATS]):
                value = row.get(k)
                if value is not None and np.isfinite(value):
                    mlflow.log_metric(f"{name}_{k}", float(value))
        for s in STATS:
            if np.isfinite(latest[f"psi_{s}"]):
                mlflow.log_metric(f"latest_psi_{s}", float(latest[f"psi_{s}"]))
        mlflow.set_tag("latest_input_status", latest["input_status"])
        mlflow.log_artifact(str(report))
        mlflow.log_artifact(str(report.with_suffix(".json")))


if __name__ == "__main__":
    main()
