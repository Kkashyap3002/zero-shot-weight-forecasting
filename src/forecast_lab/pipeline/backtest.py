"""Phase 5: backtest the baselines on the validation windows (``make baselines``).

For each validation window: cut the history at the origin, forecast 28 days with every
baseline, score with the Phase 4 ``WindowScorer``, and keep the forecasts for later phases
(conformal intervals in Phase 9 learn from validation errors). One MLflow run per model
holds the mean over the validation windows plus each window's score.

The locked test window is never touched here: :func:`validation_windows` drops it, and a
test checks that no forecast reaches its dates.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    BaselinesConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_models_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepared import dataset_version, load_sales, load_series, prepared_dir
from forecast_lab.evaluation.metrics import WindowScorer
from forecast_lab.evaluation.splits import Window, make_windows, split
from forecast_lab.models.baselines import ALL_BASELINES, History, forecast_baseline

M5_COLUMNS = ["unique_id", "ds", "y", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def sales_columns(dataset: str) -> list[str]:
    """Columns every backtest loads: M5 needs the hierarchy and ``sell_price`` (dollar weights).

    Without ``sell_price`` the scorer would weight M5 series by units, and scores would not be
    comparable across models (D-057); :class:`WindowScorer` refuses that.
    """
    return [*M5_COLUMNS, "sell_price"] if dataset == "m5" else ["unique_id", "ds", "y"]


def validation_windows(sales: pd.DataFrame, cfg: BacktestConfig) -> list[Window]:
    """The validation windows only. The test window stays locked until Phase 10."""
    windows = make_windows(sales["ds"].max(), cfg.horizon, cfg.n_val_windows, cfg.step)
    return [w for w in windows if w.role == "validation"]


def locked_window(sales: pd.DataFrame, cfg: BacktestConfig) -> Window:
    """The locked test window. Only :mod:`forecast_lab.pipeline.final_run` may ask for it."""
    windows = make_windows(sales["ds"].max(), cfg.horizon, cfg.n_val_windows, cfg.step)
    return [w for w in windows if w.role == "test"][0]


def resolve_windows(
    sales: pd.DataFrame, cfg: BacktestConfig, windows: list[Window] | None
) -> list[Window]:
    """The windows a runner iterates: those it was given, else the validation windows."""
    return validation_windows(sales, cfg) if windows is None else windows


@dataclass
class ModelResult:
    """Everything one model produced across the validation windows."""

    name: str
    by_window: dict[str, dict[str, float]] = field(default_factory=dict)
    bottom: list[pd.DataFrame] = field(default_factory=list)  # unique_id, rmsse, weight, window
    forecasts: dict[str, pd.DataFrame] = field(default_factory=dict)
    seconds: float = 0.0

    def mean_metrics(self) -> dict[str, float]:
        """Mean of each metric over the windows (only metrics every window has)."""
        frames = pd.DataFrame(self.by_window.values())
        means = frames.dropna(axis=1).mean().to_dict()
        means.pop("scored_rows", None)
        return {k: float(v) for k, v in means.items()}


def run_baselines(
    sales: pd.DataFrame,
    cfg: BacktestConfig,
    model_cfg: BaselinesConfig,
    dataset: str,
    models: tuple[str, ...] = ALL_BASELINES,
    log: bool = True,
    windows: list[Window] | None = None,
) -> dict[str, ModelResult]:
    """Forecast and score every model on every validation window (or the given ``windows``).

    Args:
        sales: Prepared long sales (with hierarchy columns and prices for M5).
        cfg: Backtest settings (windows, quantiles, levels).
        model_cfg: Baseline settings.
        dataset: ``"m5"`` or ``"electricity"``.
        models: Baseline names to run.
        log: Print progress.
        windows: Windows to run (default: the validation windows).

    Returns:
        One :class:`ModelResult` per model, in the order given.
    """
    results = {name: ModelResult(name) for name in models}
    for window in resolve_windows(sales, cfg, windows):
        started = time.perf_counter()
        train, actual = split(sales, window)
        scorer = WindowScorer(train, actual, cfg, dataset)
        history = History.from_long(train[["unique_id", "ds", "y"]])
        scored_ids = set(actual["unique_id"].astype(str))
        if log:
            print(
                f"[{dataset}] {window.name}: train to {window.train_end.date()}, "
                f"score {window.test_start.date()}..{window.test_end.date()} "
                f"({len(scored_ids):,} series)",
                flush=True,
            )
        for name in models:
            t0 = time.perf_counter()
            fc = forecast_baseline(name, history, cfg.horizon, model_cfg, cfg.quantiles)
            frame = fc.to_frame(history)
            frame = frame.loc[frame["unique_id"].isin(scored_ids)].reset_index(drop=True)
            fit_seconds = time.perf_counter() - t0
            metrics, bottom = scorer.score_detail(frame)
            metrics["fit_seconds"] = fit_seconds
            res = results[name]
            res.by_window[window.name] = metrics
            res.bottom.append(bottom.assign(window=window.name))
            res.forecasts[window.name] = frame
            res.seconds += fit_seconds
            if log:
                print(f"    {name:<20} WRMSSE {metrics['wrmsse']:.4f}", flush=True)
        if log:
            print(f"    window done in {time.perf_counter() - started:.1f}s", flush=True)
    return results


# ---------------------------------------------------------------- report


def class_table(results: dict[str, ModelResult], series: pd.DataFrame) -> pd.DataFrame:
    """Median item x store RMSSE per demand class (all validation windows pooled)."""
    classes = series.assign(unique_id=series["unique_id"].astype(str)).set_index("unique_id")[
        "demand_class"
    ]
    rows = {}
    for name, res in results.items():
        bottom = pd.concat(res.bottom, ignore_index=True)
        bottom["demand_class"] = bottom["unique_id"].map(classes)
        rows[name] = bottom.groupby("demand_class")["rmsse"].median()
    table = pd.DataFrame(rows).T
    counts = series["demand_class"].value_counts()
    table.columns = [f"{c} (n={counts.get(c, 0):,})" for c in table.columns]
    return table


def _md_table(df: pd.DataFrame, index_name: str, digits: int = 4) -> list[str]:
    cols = [index_name, *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [
            "" if pd.isna(v) else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))
            for v in row
        ]
        lines.append("| " + " | ".join([str(idx), *cells]) + " |")
    return lines


def summary_tables(
    results: dict[str, ModelResult], windows: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Headline table (one row per model, sorted by mean WRMSSE) and the per-level table."""
    head, levels = {}, {}
    for name, res in results.items():
        mean = res.mean_metrics()
        row = {"WRMSSE (mean)": mean["wrmsse"]}
        row |= {f"WRMSSE {w}": res.by_window[w]["wrmsse"] for w in windows}
        row |= {
            "MAE": mean["mae"],
            "bias": mean["bias"],
            "WSPL": mean.get("wspl", np.nan),
            "coverage 95%": mean.get("coverage_95", np.nan),
            "seconds": res.seconds,
        }
        head[name] = row
        levels[name] = {
            k.removeprefix("rmsse_").replace("__", "+"): v
            for k, v in mean.items()
            if k.startswith("rmsse_")
        }
    head_df = pd.DataFrame(head).T.sort_values("WRMSSE (mean)")
    return head_df, pd.DataFrame(levels).T.loc[head_df.index]


def write_report(
    results: dict[str, ModelResult],
    series: pd.DataFrame,
    windows: list[Window],
    dataset: str,
    tag: str,
    provenance: dict[str, str],
    reports_dir: Path,
) -> Path:
    """Write ``reports/baselines_<dataset>_<tag>.md|json``. Numbers only, no conclusions."""
    names = [w.name for w in windows]
    head, levels = summary_tables(results, names)
    classes = class_table(results, series)
    lines = [
        f"# Baselines: {dataset} ({tag})",
        "",
        "Validation windows only; the test window stays locked until Phase 10.",
        "",
        *(
            f"- {w.name}: trained to {w.train_end.date()}, scored "
            f"{w.test_start.date()} to {w.test_end.date()}"
            for w in windows
        ),
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        "",
        "## Headline (lower WRMSSE / WSPL is better; bias > 0 = forecasts too high)",
        "",
        *_md_table(head, "model"),
        "",
        "WSPL and coverage exist only for `empirical_quantiles`; the point baselines get "
        "intervals in Phase 9.",
        "",
        "## RMSSE per aggregation level (mean over validation windows)",
        "",
        *_md_table(levels, "model"),
        "",
        "## Median item x store RMSSE by demand class (validation windows pooled)",
        "",
        *_md_table(classes, "model"),
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"baselines_{dataset}_{tag}"
    payload = {
        "dataset": dataset,
        "subset": tag,
        "provenance": provenance,
        "windows": names,
        "models": {
            n: {"mean": r.mean_metrics(), "by_window": r.by_window} for n, r in results.items()
        },
    }
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return stem.with_suffix(".md")


def save_forecasts(results: dict[str, ModelResult], out_dir: Path) -> None:
    """Keep every validation forecast: ``<out_dir>/<model>/<window>.parquet``."""
    for name, res in results.items():
        folder = out_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        for window, frame in res.forecasts.items():
            frame.to_parquet(folder / f"{window}.parquet", index=False)


def log_to_mlflow(
    results: dict[str, ModelResult],
    raw_cfg: dict[str, Any],
    project_base: Path,
    version: str,
    dataset: str,
    tag: str,
    report: Path,
) -> dict[str, str]:
    """One MLflow run per model; returns ``{model: run_id}``."""
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(project_base)
    baseline_params = raw_cfg.get("models", {}).get("baselines", {})
    run_ids = {}
    for name, res in results.items():
        tags = {
            "stage": "backtest",
            "phase": "5",
            "model": name,
            "model_family": "baseline",
            "dataset": dataset,
            "subset": tag,
        }
        with tracked_run(f"{name}-{dataset}", project.tracking, raw_cfg, version, tags) as run:
            mlflow.log_params({f"baselines.{k}": v for k, v in baseline_params.items()})
            mlflow.log_metrics(res.mean_metrics())
            for window, metrics in res.by_window.items():
                mlflow.log_metrics({f"{k}_{window}": v for k, v in metrics.items()})
            mlflow.log_metric("total_fit_seconds", res.seconds)
            mlflow.log_artifact(str(report))
            run_ids[name] = run.info.run_id
    return run_ids


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make baselines``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="all")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--models", default=",".join(ALL_BASELINES), help="comma-separated")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--forecasts-dir", default="data/interim/forecasts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    unknown = sorted(set(models) - set(ALL_BASELINES))
    if unknown:
        raise SystemExit(f"unknown models {unknown}; choose from {', '.join(ALL_BASELINES)}")

    cfg = load_backtest_config(args.backtest_config)
    model_cfg = load_models_config(args.models_config).baselines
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

    for dataset in ("m5", "electricity"):
        if args.dataset not in (dataset, "all"):
            continue
        folder = prepared_dir(args.processed_dir, dataset, data_cfg)
        tag = folder.name
        sales = load_sales(folder, columns=sales_columns(dataset))
        series = load_series(folder)
        version = dataset_version(folder)
        provenance = {
            "dataset_version": version,
            "config_hash": config_hash(raw_cfg),
            "models": ", ".join(models),
        }
        started = time.perf_counter()
        results = run_baselines(sales, cfg, model_cfg, dataset, models)
        windows = validation_windows(sales, cfg)
        report = write_report(
            results, series, windows, dataset, tag, provenance, Path(args.reports_dir)
        )
        save_forecasts(results, Path(args.forecasts_dir) / dataset / tag)
        print(f"[{dataset}] wrote {report} in {time.perf_counter() - started:.0f}s")
        if not args.no_track:
            run_ids = log_to_mlflow(
                results, raw_cfg, Path(args.base_config), version, dataset, tag, report
            )
            print(f"[{dataset}] logged {len(run_ids)} MLflow runs (stage=backtest, phase=5)")
        head, _ = summary_tables(results, [w.name for w in windows])
        print(head.round(4).to_string())


if __name__ == "__main__":
    main()
