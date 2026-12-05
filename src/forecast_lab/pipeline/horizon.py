"""Phase 6b: error by forecast week, from the saved validation forecasts (``make horizon``).

LightGBM's features come from days at least 28 before each target day, so a forecast for the
first day after the origin sees information that is 28 days old, while a baseline such as
``seasonal_mean`` uses the last week. This analysis checks whether that costs accuracy early in
the horizon: every saved forecast is scored separately on forecast days 1-7, 8-14, 15-21 and
22-28, with the same scales and weights as the full-window score. Nothing is retrained.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepared import dataset_version, load_sales, prepared_dir
from forecast_lab.evaluation.metrics import WindowScorer
from forecast_lab.evaluation.splits import Window, split
from forecast_lab.pipeline.backtest import M5_COLUMNS, _md_table, validation_windows

DEFAULT_MODELS = (
    "lightgbm",
    "lightgbm_tuned",
    "linear_ridge",
    "dlinear",
    "timesfm_2p5",
    "timesfm_3p0",
    "timesfm_3p0_cov",
    "seasonal_mean",
    "seasonal_naive",
    "tsb",
)
WEEK_DAYS = 7


def week_days(window: Window, horizon: int) -> dict[int, pd.DatetimeIndex]:
    """Forecast days of each week of the horizon: ``{1: days 1-7, 2: days 8-14, ...}``."""
    days = pd.date_range(window.test_start, periods=horizon)
    return {i // WEEK_DAYS + 1: days[i : i + WEEK_DAYS] for i in range(0, horizon, WEEK_DAYS)}


def load_forecasts(
    forecasts_dir: Path, models: tuple[str, ...], windows: list[Window]
) -> dict[str, dict[str, pd.DataFrame]]:
    """Saved forecasts ``<dir>/<model>/<window>.parquet``.

    Models with any window missing are skipped.
    """
    out = {}
    for model in models:
        paths = {w.name: forecasts_dir / model / f"{w.name}.parquet" for w in windows}
        if all(p.is_file() for p in paths.values()):
            out[model] = {name: pd.read_parquet(p) for name, p in paths.items()}
    return out


def horizon_scores(
    sales: pd.DataFrame,
    forecasts: dict[str, dict[str, pd.DataFrame]],
    cfg: BacktestConfig,
    dataset: str,
) -> pd.DataFrame:
    """Score every model on every week of every validation window.

    Returns:
        One row per (model, window, week) with ``wrmsse``, ``rmsse_total`` and
        ``rmsse_unique_id`` (item x store level).
    """
    rows = []
    for window in validation_windows(sales, cfg):
        train, actual = split(sales, window)
        scorer = WindowScorer(train, actual, cfg, dataset)
        for week, days in week_days(window, cfg.horizon).items():
            part = scorer.restricted(days)
            for model, by_window in forecasts.items():
                fc = by_window[window.name]
                fc = fc.loc[fc["ds"].isin(days)]
                metrics = part.score(fc)
                rows.append(
                    {
                        "model": model,
                        "window": window.name,
                        "week": week,
                        "wrmsse": metrics["wrmsse"],
                        "rmsse_total": metrics["rmsse_total"],
                        "rmsse_unique_id": metrics["rmsse_unique_id"],
                    }
                )
    return pd.DataFrame(rows)


def week_table(scores: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean of ``metric`` over windows: one row per model, one column per forecast week."""
    table = scores.pivot_table(index="model", columns="week", values=metric, aggfunc="mean")
    table.columns = [f"week {c} (days {7 * c - 6}-{7 * c})" for c in table.columns]
    return table.sort_values(table.columns[0])


def write_report(
    scores: pd.DataFrame, dataset: str, tag: str, provenance: dict[str, str], reports_dir: Path
) -> Path:
    """Write ``reports/horizon_<dataset>_<tag>.md|csv``. Numbers only, no conclusions."""
    lines = [
        f"# Error by forecast week: {dataset} ({tag})",
        "",
        "Saved validation forecasts, scored on each week of the 28-day horizon separately, with "
        "the scales and weights of the full window. Mean over the validation windows.",
        "",
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        "",
    ]
    for metric, title in (
        ("wrmsse", "WRMSSE (all 12 levels)"),
        ("rmsse_total", "RMSSE, total level"),
        ("rmsse_unique_id", "RMSSE, item x store level"),
    ):
        lines += [f"## {title}", "", *_md_table(week_table(scores, metric), "model"), ""]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"horizon_{dataset}_{tag}"
    scores.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return stem.with_suffix(".md")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make horizon``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="all")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="comma-separated")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--forecasts-dir", default="data/interim/forecasts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    cfg = load_backtest_config(args.backtest_config)
    data_cfg = load_data_config(args.data_config)
    if args.subset:
        data_cfg = data_cfg.model_copy(
            update={"subset": data_cfg.subset.model_copy(update={"mode": args.subset})}
        )
    raw_cfg = deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config))
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())

    for dataset in ("m5", "electricity"):
        if args.dataset not in (dataset, "all"):
            continue
        folder = prepared_dir(args.processed_dir, dataset, data_cfg)
        tag = folder.name
        columns = [*M5_COLUMNS, "sell_price"] if dataset == "m5" else ["unique_id", "ds", "y"]
        sales = load_sales(folder, columns=columns)
        windows = validation_windows(sales, cfg)
        forecasts = load_forecasts(Path(args.forecasts_dir) / dataset / tag, models, windows)
        missing = sorted(set(models) - set(forecasts))
        if missing:
            print(f"[{dataset}] no saved forecasts for {missing}; skipped")
        if not forecasts:
            continue
        scores = horizon_scores(sales, forecasts, cfg, dataset)
        version = dataset_version(folder)
        provenance = {"dataset_version": version, "config_hash": config_hash(raw_cfg)}
        report = write_report(scores, dataset, tag, provenance, Path(args.reports_dir))
        print(f"[{dataset}] wrote {report}")
        print(week_table(scores, "wrmsse").round(4).to_string())
        if not args.no_track:
            _log(scores, raw_cfg, Path(args.base_config), version, dataset, tag, report)


def _log(
    scores: pd.DataFrame,
    raw_cfg: dict,
    base: Path,
    version: str,
    dataset: str,
    tag: str,
    report: Path,
) -> None:
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(base)
    tags = {"stage": "analysis", "phase": "6b", "dataset": dataset, "subset": tag}
    with tracked_run(f"horizon-{dataset}", project.tracking, raw_cfg, version, tags):
        means = scores.groupby(["model", "week"])[["wrmsse", "rmsse_total", "rmsse_unique_id"]]
        for (model, week), row in means.mean().iterrows():
            mlflow.log_metrics({f"{model}_{k}_week{week}": float(v) for k, v in row.items()})
        mlflow.log_artifact(str(report))
        mlflow.log_artifact(str(report.with_suffix(".csv")))


if __name__ == "__main__":
    main()
