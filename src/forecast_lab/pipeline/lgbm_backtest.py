"""Phase 6a: backtest the global LightGBM model on the validation windows (``make lightgbm``).

For each validation window: cut the history at the origin, build leakage-safe features
(``forecast_lab.features.lags``), train one LightGBM model on the last ``train_days`` target
days, forecast the next 28 days with it, and score with the same ``WindowScorer`` the
baselines used. The locked test window is never touched.

The report puts LightGBM next to the Phase 5 baselines (read from their saved report) so
the comparison is one table. It holds numbers only; conclusions are written after reading
them.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    DataConfig,
    FeaturesConfig,
    LightGBMConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_features_config,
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
from forecast_lab.evaluation.metrics import WindowScorer
from forecast_lab.evaluation.splits import Window, split
from forecast_lab.features.lags import WindowData, window_data
from forecast_lab.models import lightgbm_model
from forecast_lab.pipeline.backtest import (
    M5_COLUMNS,
    ModelResult,
    _md_table,
    class_table,
    resolve_windows,
    save_forecasts,
)

MODEL_NAME = "lightgbm"


def predict_frame(
    booster: Any, data: WindowData, lgb_cfg: LightGBMConfig, scored_ids: set[str]
) -> pd.DataFrame:
    """Forecast the window's 28 days in units, for the series that are scored."""
    pred = lightgbm_model.predict(booster, data.predict, lgb_cfg)
    if data.predict_level is not None:  # scaled mode: back to units
        level = np.where(data.predict_level > 0, data.predict_level, 0.0)
        pred = pred * np.nan_to_num(level, nan=0.0)
    frame = pd.DataFrame({"unique_id": data.predict_ids, "ds": data.predict_dates, "y_hat": pred})
    return frame.loc[frame["unique_id"].isin(scored_ids)].reset_index(drop=True)


def load_inputs(
    processed_dir: str | Path, dataset: str, data_cfg: DataConfig
) -> tuple[Path, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Prepared folder, sales, series table and calendar of one dataset."""
    folder = prepared_dir(processed_dir, dataset, data_cfg)
    columns = [*M5_COLUMNS, "sell_price"] if dataset == "m5" else ["unique_id", "ds", "y"]
    return folder, load_sales(folder, columns=columns), load_series(folder), load_calendar(folder)


def run_lightgbm(
    sales: pd.DataFrame,
    series: pd.DataFrame,
    calendar: pd.DataFrame | None,
    cfg: BacktestConfig,
    feat_cfg: FeaturesConfig,
    lgb_cfg: LightGBMConfig,
    dataset: str,
    log: bool = True,
    trainer: Callable[..., Any] | None = None,
    name: str = MODEL_NAME,
    windows: list[Window] | None = None,
) -> tuple[ModelResult, dict[str, pd.Series]]:
    """Train, forecast and score LightGBM on every validation window.

    Args:
        sales: Prepared long sales (with ``sell_price`` and hierarchy columns for M5).
        series: One row per series (static columns, demand class).
        calendar: Prepared M5 calendar, or ``None``.
        cfg: Backtest settings.
        feat_cfg: Feature settings.
        lgb_cfg: LightGBM settings.
        dataset: ``"m5"`` or ``"electricity"``.
        log: Print progress.
        trainer: Replaces :func:`lightgbm_model.train_booster` (used by tests).
        name: Model name used for forecasts, reports and MLflow (``lightgbm_tuned`` in 6b).
        windows: Windows to run (default: the validation windows).

    Returns:
        The model's :class:`ModelResult` and its feature importance per window.
    """
    train_fn = trainer or lightgbm_model.train_booster
    scaled = feat_cfg.scaled(dataset)
    exclude = cfg.exclude_for(dataset)
    needed = ["unique_id", "ds", "y", *(["sell_price"] if "sell_price" in sales else [])]
    result = ModelResult(name)
    importances: dict[str, pd.Series] = {}

    for window in resolve_windows(sales, cfg, windows):
        train, actual = split(sales, window)
        scorer = WindowScorer(train, actual, cfg, dataset)
        scored_ids = set(actual["unique_id"].astype(str))

        t0 = time.perf_counter()
        data = window_data(
            train[needed],
            series,
            calendar,
            window.train_end,
            cfg.horizon,
            feat_cfg,
            scaled,
            exclude,
        )
        feature_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        booster = train_fn(data.train, data.train_target, lgb_cfg)
        fit_seconds = time.perf_counter() - t1

        frame = predict_frame(booster, data, lgb_cfg, scored_ids)

        metrics, bottom = scorer.score_detail(frame)
        metrics |= {
            "fit_seconds": fit_seconds,
            "feature_seconds": feature_seconds,
            "n_train_rows": float(data.n_train_rows),
        }
        result.by_window[window.name] = metrics
        result.bottom.append(bottom.assign(window=window.name))
        result.forecasts[window.name] = frame
        result.seconds += fit_seconds + feature_seconds
        importances[window.name] = lightgbm_model.importance(booster)
        if log:
            print(
                f"[{dataset}] {window.name}: {data.n_train_rows:,} training rows, "
                f"features {feature_seconds:.0f}s, fit {fit_seconds:.0f}s, "
                f"WRMSSE {metrics['wrmsse']:.4f}",
                flush=True,
            )
    return result, importances


# ---------------------------------------------------------------- report


def load_baselines(
    reports_dir: Path, dataset: str, tag: str, name: str = MODEL_NAME
) -> dict[str, Any] | None:
    """Saved results to compare against, or ``None`` if none are saved.

    These are the Phase 5 baselines and, when reporting a variant such as ``lightgbm_tuned``,
    the untuned LightGBM of step 6a.
    """
    models: dict[str, Any] = {}
    sources = [f"baselines_{dataset}_{tag}.json"]
    if name != MODEL_NAME:
        sources.append(f"{MODEL_NAME}_{dataset}_{tag}.json")
    for source in sources:
        path = reports_dir / source
        if path.is_file():
            models |= json.loads(path.read_text(encoding="utf-8"))["models"]
    models.pop(name, None)
    return {"models": models} if models else None


def _level_means(mean: dict[str, float]) -> dict[str, float]:
    """``{"rmsse_state_id__cat_id": v}`` -> ``{"state_id+cat_id": v}``."""
    return {
        k.removeprefix("rmsse_").replace("__", "+"): v
        for k, v in mean.items()
        if k.startswith("rmsse_")
    }


def _headline_row(
    mean: dict[str, float], by_window: dict[str, dict[str, float]]
) -> dict[str, float]:
    row = {"WRMSSE (mean)": mean["wrmsse"]}
    row |= {f"WRMSSE {w}": m["wrmsse"] for w, m in by_window.items()}
    return row | {"MAE": mean["mae"], "bias": mean["bias"]}


def comparison_tables(
    result: ModelResult, baselines: dict[str, Any] | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LightGBM next to the baselines: headline per window, and RMSSE per level.

    The level table lists LightGBM plus the best baseline overall and the best baseline at the
    total and the item x store level (they differ, see the Phase 5 results).
    """
    windows = list(result.by_window)
    own = result.mean_metrics()
    rows = {result.name: _headline_row(own, result.by_window)}
    levels = {result.name: _level_means(own)}
    if baselines:
        models = baselines["models"]
        for name, info in models.items():
            rows[name] = _headline_row(info["mean"], {w: info["by_window"][w] for w in windows})
        per_level = {name: _level_means(info["mean"]) for name, info in models.items()}
        picks = {min(models, key=lambda n: models[n]["mean"]["wrmsse"])}
        for level in ("total", "unique_id"):
            picks.add(min(per_level, key=lambda n, lv=level: per_level[n][lv]))
        levels |= {n: per_level[n] for n in sorted(picks)}
    head = pd.DataFrame(rows).T.sort_values("WRMSSE (mean)")
    return head, pd.DataFrame(levels).T


def write_report(
    result: ModelResult,
    importances: dict[str, pd.Series],
    series: pd.DataFrame,
    baselines: dict[str, Any] | None,
    dataset: str,
    tag: str,
    provenance: dict[str, str],
    reports_dir: Path,
) -> Path:
    """Write ``reports/lightgbm_<dataset>_<tag>.md|json``. Numbers only, no conclusions."""
    windows = list(result.by_window)
    head, levels = comparison_tables(result, baselines)
    classes = class_table({result.name: result}, series)
    share = pd.DataFrame(importances).mean(axis=1).sort_values(ascending=False)
    top = share.head(15).to_frame("mean gain share")
    own = result.mean_metrics()
    note = (
        "Other rows come from saved reports (Phase 5 baselines, and step 6a LightGBM for "
        "variants): same windows, same scorer."
        if baselines
        else "No Phase 5 report found, so there are no baseline rows. Run `make baselines`."
    )
    lines = [
        f"# {result.name}: {dataset} ({tag})",
        "",
        "Validation windows only; the test window stays locked until Phase 10.",
        "",
        *(f"- {w}: {result.by_window[w]['n_train_rows']:,.0f} training rows" for w in windows),
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        "",
        "## Against the baselines (lower WRMSSE is better; bias > 0 = forecasts too high)",
        "",
        *_md_table(head, "model"),
        "",
        note,
        "",
        "## RMSSE per aggregation level (mean over validation windows)",
        "",
        *_md_table(levels, "model"),
        "",
        "## Median item x store RMSSE by demand class (validation windows pooled)",
        "",
        *_md_table(classes, "model"),
        "",
        "## Feature importance (share of total split gain, mean over windows)",
        "",
        *_md_table(top, "feature"),
        "",
        f"Time per window: features {own['feature_seconds']:.1f}s, fit {own['fit_seconds']:.1f}s.",
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"{result.name}_{dataset}_{tag}"
    payload = {
        "dataset": dataset,
        "subset": tag,
        "provenance": provenance,
        "windows": windows,
        "models": {result.name: {"mean": own, "by_window": result.by_window}},
        "importance": share.round(6).to_dict(),
    }
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return stem.with_suffix(".md")


def log_to_mlflow(
    result: ModelResult,
    importances: dict[str, pd.Series],
    raw_cfg: dict[str, Any],
    project_base: Path,
    version: str,
    dataset: str,
    tag: str,
    report: Path,
) -> str:
    """One MLflow run for the model on this dataset; returns the run id."""
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(project_base)
    tags = {
        "stage": "backtest",
        "phase": "6a" if result.name == MODEL_NAME else "6b",
        "model": result.name,
        "model_family": "gbm",
        "dataset": dataset,
        "subset": tag,
    }
    with tracked_run(f"{result.name}-{dataset}", project.tracking, raw_cfg, version, tags) as run:
        mlflow.log_params({f"lightgbm.{k}": v for k, v in raw_cfg["models"]["lightgbm"].items()})
        mlflow.log_params({f"features.{k}": str(v) for k, v in raw_cfg["features"].items()})
        mlflow.log_metrics(result.mean_metrics())
        for window, metrics in result.by_window.items():
            mlflow.log_metrics({f"{k}_{window}": v for k, v in metrics.items()})
        mlflow.log_metric("total_seconds", result.seconds)
        mlflow.log_artifact(str(report))
        importance_csv = report.with_name(f"{result.name}_{dataset}_{tag}_importance.csv")
        pd.DataFrame(importances).to_csv(importance_csv)
        mlflow.log_artifact(str(importance_csv))
        return run.info.run_id


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make lightgbm``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="all")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--features-config", default="configs/features.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--forecasts-dir", default="data/interim/forecasts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--model-name", default=MODEL_NAME, help="e.g. lightgbm_tuned")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    cfg = load_backtest_config(args.backtest_config)
    lgb_cfg = load_models_config(args.models_config).lightgbm
    feat_cfg = load_features_config(args.features_config)
    data_cfg = load_data_config(args.data_config)
    if cfg.horizon > min(feat_cfg.lags):
        raise SystemExit(
            f"horizon {cfg.horizon} is longer than the shortest lag {min(feat_cfg.lags)}: "
            "a feature would reach into the days being forecast"
        )
    raw_cfg = deep_merge(
        deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config)),
        deep_merge(load_yaml(args.models_config), load_yaml(args.features_config)),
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
        folder, sales, series, calendar = load_inputs(args.processed_dir, dataset, data_cfg)
        tag = folder.name
        version = dataset_version(folder)
        provenance = {"dataset_version": version, "config_hash": config_hash(raw_cfg)}

        started = time.perf_counter()
        result, importances = run_lightgbm(
            sales, series, calendar, cfg, feat_cfg, lgb_cfg, dataset, name=args.model_name
        )
        reference = load_baselines(reports, dataset, tag, args.model_name)
        report = write_report(
            result,
            importances,
            series,
            reference,
            dataset,
            tag,
            provenance,
            reports,
        )
        save_forecasts({result.name: result}, Path(args.forecasts_dir) / dataset / tag)
        print(f"[{dataset}] wrote {report} in {time.perf_counter() - started:.0f}s")
        if not args.no_track:
            run_id = log_to_mlflow(
                result, importances, raw_cfg, Path(args.base_config), version, dataset, tag, report
            )
            print(f"[{dataset}] logged MLflow run {run_id} ({result.name}, stage=backtest)")
        head, _ = comparison_tables(result, reference)
        print(head.round(4).to_string())


if __name__ == "__main__":
    main()
