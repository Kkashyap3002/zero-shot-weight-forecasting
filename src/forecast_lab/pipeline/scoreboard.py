"""Rescore every saved validation forecast with one scorer (``make scoreboard``).

Until D-057, ``linear_ridge``, ``dlinear`` and TimesFM without covariates were scored
without ``sell_price``, so their M5 series were weighted by units while every other model was
weighted by dollar sales. Their per-model reports are therefore not comparable with the rest.
This stage reads the saved forecasts of every model and scores them all with the same
scales and weights, so this table, not the per-model reports, is the validation comparison.
Nothing is retrained; it takes seconds.
"""

from __future__ import annotations

import argparse
import json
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
from forecast_lab.pipeline.backtest import _md_table, sales_columns, validation_windows
from forecast_lab.pipeline.horizon import load_forecasts

HEADLINE = ("wrmsse", "bias", "mae", "rmsse_total", "rmsse_unique_id")


def saved_models(forecasts_dir: Path, windows: list[Window]) -> tuple[str, ...]:
    """Model folders under ``forecasts_dir`` that hold a forecast for every window, sorted."""
    if not forecasts_dir.is_dir():
        return ()
    names = []
    for folder in sorted(p for p in forecasts_dir.iterdir() if p.is_dir()):
        if all((folder / f"{w.name}.parquet").is_file() for w in windows):
            names.append(folder.name)
    return tuple(names)


def score_all(
    sales: pd.DataFrame,
    forecasts: dict[str, dict[str, pd.DataFrame]],
    cfg: BacktestConfig,
    dataset: str,
) -> pd.DataFrame:
    """One row per (model, window) with every point metric, all from the same scorer.

    Quantile columns are ignored: interval scores belong to Phase 9 (``make conformal``).
    """
    rows = []
    for window in validation_windows(sales, cfg):
        train, actual = split(sales, window)
        scorer = WindowScorer(train, actual, cfg, dataset)
        for model, by_window in forecasts.items():
            fc = by_window[window.name][["unique_id", "ds", "y_hat"]]
            rows.append({"model": model, "window": window.name, **scorer.score(fc)})
    return pd.DataFrame(rows)


def summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean over windows plus WRMSSE per window, one row per model, best WRMSSE first."""
    metrics = [c for c in scores.columns if c not in ("model", "window", "scored_rows")]
    means = scores.groupby("model")[metrics].mean()
    per_window = scores.pivot_table(index="model", columns="window", values="wrmsse")
    per_window.columns = [f"wrmsse_{c}" for c in per_window.columns]
    table = means[list(HEADLINE)].join(per_window)
    return table.sort_values("wrmsse")


def level_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean RMSSE per aggregation level (columns), one row per model."""
    cols = [c for c in scores.columns if c.startswith("rmsse_")]
    table = scores.groupby("model")[cols].mean()
    table.columns = [c.removeprefix("rmsse_").replace("__", "+") for c in table.columns]
    return table.loc[summary(scores).index]


def write_report(
    scores: pd.DataFrame, dataset: str, tag: str, provenance: dict[str, str], reports_dir: Path
) -> Path:
    """Write ``reports/scoreboard_<dataset>_<tag>.md|csv|json``. Numbers only."""
    head = summary(scores)
    lines = [
        f"# Validation scoreboard: {dataset} ({tag})",
        "",
        "Every saved validation forecast, scored with the same scales and weights (M5: recent "
        "dollar sales). This table supersedes the per-model reports for comparisons (D-057).",
        "",
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        "",
        "## Mean over the validation windows",
        "",
        *_md_table(head, "model"),
        "",
        "## RMSSE by aggregation level (mean over windows)",
        "",
        *_md_table(level_table(scores), "model"),
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"scoreboard_{dataset}_{tag}"
    scores.to_csv(stem.with_suffix(".csv"), index=False)
    payload = {
        "provenance": provenance,
        "models": {m: {k: float(v) for k, v in row.items()} for m, row in head.iterrows()},
    }
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return stem.with_suffix(".md")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make scoreboard``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="all")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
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

    for dataset in ("m5", "electricity"):
        if args.dataset not in (dataset, "all"):
            continue
        folder = prepared_dir(args.processed_dir, dataset, data_cfg)
        tag = folder.name
        sales = load_sales(folder, columns=sales_columns(dataset))
        windows = validation_windows(sales, cfg)
        root = Path(args.forecasts_dir) / dataset / tag
        models = saved_models(root, windows)
        if not models:
            print(f"[{dataset}] no saved forecasts under {root}; skipped")
            continue
        forecasts = load_forecasts(root, models, windows)
        scores = score_all(sales, forecasts, cfg, dataset)
        version = dataset_version(folder)
        provenance = {"dataset_version": version, "config_hash": config_hash(raw_cfg)}
        report = write_report(scores, dataset, tag, provenance, Path(args.reports_dir))
        print(f"[{dataset}] wrote {report}")
        print(summary(scores).round(4).to_string())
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
    tags = {"stage": "analysis", "phase": "9", "dataset": dataset, "subset": tag}
    with tracked_run(f"scoreboard-{dataset}", project.tracking, raw_cfg, version, tags):
        for model, row in summary(scores).iterrows():
            mlflow.log_metrics({f"{model}_{k}": float(v) for k, v in row.items()})
        for suffix in (".md", ".csv", ".json"):
            mlflow.log_artifact(str(report.with_suffix(suffix)))


if __name__ == "__main__":
    main()
