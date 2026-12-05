"""Phase 7b: backtest DLinear trained with Adam (``make dlinear``).

For each validation window: cut the history at the origin, train DLinear on it
(``forecast_lab.models.dlinear``), collapse it to one linear map and forecast with the same
code as ``linear_ridge``. The settings are fixed in advance (lookbacks chosen in step 7a), so
every validation window is a fair check; the test window is never used.

The report adds one comparison no other model has: DLinear's final training loss against the
closed-form optimum on exactly the same training windows (``NormalEquations.mean_loss``). A gap
near 0 means Adam found the least-squares solution; a large gap means the training procedure,
not the architecture, limits DLinear.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    DLinearConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_models_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepared import dataset_version, load_sales, load_series, prepared_dir
from forecast_lab.evaluation.splits import Window
from forecast_lab.models.linear import normal_equations, solve
from forecast_lab.pipeline.backtest import (
    ModelResult,
    _md_table,
    class_table,
    resolve_windows,
    sales_columns,
    save_forecasts,
)
from forecast_lab.pipeline.lgbm_backtest import comparison_tables
from forecast_lab.pipeline.linear_backtest import (
    PreparedWindow,
    forecast_frame,
    prepare_window,
    weight_by_input_week,
)

if TYPE_CHECKING:
    from forecast_lab.models.dlinear import TrainingHistory

MODEL_NAME = "dlinear"
REFERENCE_REPORTS = ("baselines", "lightgbm", "lightgbm_tuned", "linear_ridge")


def optimality_gap(
    pw: PreparedWindow, model: Any, lookback: int, horizon: int, cfg: DLinearConfig
) -> dict[str, float]:
    """Training loss of DLinear vs the closed-form optimum on the same training windows.

    Both losses are the weighted mean squared error on the scaled scale over every training
    window with targets up to the origin (what the refit trains on).
    """
    eq = normal_equations(
        pw.y,
        pw.origin,
        lookback,
        horizon,
        cfg.train_days,
        cfg.min_live_days,
        cfg.weighting,
        cfg.chunk_rows,
    )
    ridge = solve(eq, cfg.gap_alpha)
    dl = eq.mean_loss(model.coef, model.intercept)
    best = eq.mean_loss(ridge.coef, ridge.intercept)
    return {
        "train_loss_dlinear": dl,
        "train_loss_closed_form": best,
        "loss_gap_pct": 100.0 * (dl - best) / best,
    }


def run_dlinear(
    sales: pd.DataFrame,
    cfg: BacktestConfig,
    dl_cfg: DLinearConfig,
    dataset: str,
    prepared: dict[str, PreparedWindow] | None = None,
    log: bool = True,
    trainer: Callable[..., Any] | None = None,
    name: str = MODEL_NAME,
    windows: list[Window] | None = None,
) -> tuple[ModelResult, dict[str, TrainingHistory], dict[str, Any]]:
    """Train, forecast and score DLinear on every validation window.

    Args:
        sales: Prepared long sales.
        cfg: Backtest settings.
        dl_cfg: DLinear settings.
        dataset: ``"m5"`` or ``"electricity"``.
        prepared: Windows already built by :func:`prepare_window` (others are built here).
        log: Print progress.
        trainer: Replaces :func:`forecast_lab.models.dlinear.train_dlinear` (tests).
        name: Model name for forecasts, reports and MLflow.
        windows: Windows to run (default: the validation windows).

    Returns:
        The :class:`ModelResult`, the training history per window, and the collapsed linear
        model per window.
    """
    if trainer is None:
        from forecast_lab.models.dlinear import train_dlinear

        trainer = train_dlinear
    lookback = dl_cfg.lookback_for(dataset)
    prepared = dict(prepared or {})
    result = ModelResult(name)
    histories: dict[str, TrainingHistory] = {}
    linears: dict[str, Any] = {}

    for window in resolve_windows(sales, cfg, windows):
        pw = prepared.get(window.name) or prepare_window(sales, window, cfg, dataset)
        prefix = f"[{dataset}] {window.name}"
        printer = (lambda msg, p=prefix: print(f"{p}{msg}", flush=True)) if log else None
        model, history = trainer(pw.y, pw.origin, cfg.horizon, lookback, dl_cfg, printer)
        linear = model.as_linear()
        frame = forecast_frame(linear, pw)
        metrics, bottom = pw.scorer.score_detail(frame)
        metrics |= {
            "fit_seconds": history.seconds,
            "best_epoch": float(history.best_epoch),
            "n_train_pairs": float(history.n_train_pairs),
        }
        if dl_cfg.report_gap:
            metrics |= optimality_gap(pw, linear, lookback, cfg.horizon, dl_cfg)
        result.by_window[window.name] = metrics
        result.bottom.append(bottom.assign(window=window.name))
        result.forecasts[window.name] = frame
        result.seconds += history.seconds
        histories[window.name] = history
        linears[window.name] = linear
        if log:
            gap = f", loss gap {metrics['loss_gap_pct']:+.2f}%" if dl_cfg.report_gap else ""
            print(
                f"[{dataset}] {window.name}: best epoch {history.best_epoch}, "
                f"fit {history.seconds:.0f}s{gap}, WRMSSE {metrics['wrmsse']:.4f}",
                flush=True,
            )
    return result, histories, linears


# ---------------------------------------------------------------- report


def load_references(reports_dir: Path, dataset: str, tag: str) -> dict[str, Any] | None:
    """Saved results of earlier phases, including step 7a's ``linear_ridge``."""
    models: dict[str, Any] = {}
    for source in REFERENCE_REPORTS:
        path = reports_dir / f"{source}_{dataset}_{tag}.json"
        if path.is_file():
            models |= json.loads(path.read_text(encoding="utf-8"))["models"]
    models.pop(MODEL_NAME, None)
    return {"models": models} if models else None


def training_table(result: ModelResult, histories: dict[str, TrainingHistory]) -> pd.DataFrame:
    """One row per window: data size, epochs, losses, optimality gap and time."""
    rows = {}
    for window, h in histories.items():
        m = result.by_window[window]
        rows[window] = {
            "training windows": h.n_train_pairs,
            "holdout windows": h.n_holdout_pairs,
            "epochs run": len(h.train_loss),
            "best epoch": h.best_epoch,
            "best holdout loss": min(h.holdout_loss) if h.holdout_loss else float("nan"),
            "train loss (DLinear)": m.get("train_loss_dlinear", float("nan")),
            "train loss (closed form)": m.get("train_loss_closed_form", float("nan")),
            "gap %": m.get("loss_gap_pct", float("nan")),
            "seconds": h.seconds,
        }
    return pd.DataFrame(rows).T


def write_report(
    result: ModelResult,
    histories: dict[str, TrainingHistory],
    linears: dict[str, Any],
    series: pd.DataFrame,
    references: dict[str, Any] | None,
    dl_cfg: DLinearConfig,
    dataset: str,
    tag: str,
    provenance: dict[str, str],
    reports_dir: Path,
) -> Path:
    """Write ``reports/dlinear_<dataset>_<tag>.md|json``. Numbers only, no conclusions."""
    head, levels = comparison_tables(result, references)
    classes = class_table({result.name: result}, series)
    train = training_table(result, histories)
    weeks = pd.DataFrame({w: weight_by_input_week(m) for w, m in linears.items()})
    note = (
        "Other rows come from saved reports (Phase 5 baselines, Phase 6 LightGBM, step 7a "
        "linear_ridge): same windows, same scorer."
        if references
        else "No earlier report found, so there are no comparison rows."
    )
    settings = (
        f"lookback {dl_cfg.lookback_for(dataset)}, weighting {dl_cfg.weighting}, kernel "
        f"{dl_cfg.kernel}, batch {dl_cfg.batch_size}, lr {dl_cfg.learning_rate:g}"
        f"{' halved every epoch' if dl_cfg.lr_halving else ''}, at most {dl_cfg.max_epochs} "
        f"epochs, patience {dl_cfg.patience}, refit {dl_cfg.refit}, seed {dl_cfg.seed}"
    )
    lines = [
        f"# {result.name}: {dataset} ({tag})",
        "",
        "Validation windows only; the test window stays locked until Phase 10.",
        "Settings were fixed before this run (no tuning on these windows).",
        "",
        f"- settings: {settings}",
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        "",
        "## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)",
        "",
        *_md_table(head, "model"),
        "",
        note,
        "",
        "## Training, and the gap to the closed-form optimum",
        "",
        "Losses are the weighted mean squared error on the mean-scaled scale over the training",
        "windows. The closed-form loss is the lowest any linear map (so any DLinear) can reach",
        "on those windows; the gap is how far above it training ended.",
        "",
        *_md_table(train, "window"),
        "",
        "## RMSSE per aggregation level (mean over validation windows)",
        "",
        *_md_table(levels, "model"),
        "",
        "## Median item x store RMSSE by demand class (validation windows pooled)",
        "",
        *_md_table(classes, "model"),
        "",
        "## Weight on each input week (DLinear collapsed to one linear map)",
        "",
        *_md_table(weeks, "input"),
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"{result.name}_{dataset}_{tag}"
    payload = {
        "dataset": dataset,
        "subset": tag,
        "provenance": provenance,
        "windows": list(result.by_window),
        "settings": dl_cfg.model_dump(mode="json"),
        "models": {result.name: {"mean": result.mean_metrics(), "by_window": result.by_window}},
        "training": {
            w: {
                "train_loss": h.train_loss,
                "holdout_loss": h.holdout_loss,
                "best_epoch": h.best_epoch,
                "refit_loss": h.refit_loss,
            }
            for w, h in histories.items()
        },
    }
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return stem.with_suffix(".md")


def log_to_mlflow(
    result: ModelResult,
    histories: dict[str, TrainingHistory],
    raw_cfg: dict[str, Any],
    project_base: Path,
    version: str,
    dataset: str,
    tag: str,
    report: Path,
) -> str:
    """One MLflow run for DLinear on this dataset, with per-epoch losses; returns the run id."""
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(project_base)
    tags = {
        "stage": "backtest",
        "phase": "7b",
        "model": result.name,
        "model_family": "neural",
        "dataset": dataset,
        "subset": tag,
    }
    with tracked_run(f"{result.name}-{dataset}", project.tracking, raw_cfg, version, tags) as run:
        mlflow.log_params({f"dlinear.{k}": str(v) for k, v in raw_cfg["models"]["dlinear"].items()})
        mlflow.log_metrics(result.mean_metrics())
        for window, metrics in result.by_window.items():
            mlflow.log_metrics({f"{k}_{window}": v for k, v in metrics.items()})
        for window, h in histories.items():
            for step, (tr, ho) in enumerate(zip(h.train_loss, h.holdout_loss, strict=True), 1):
                mlflow.log_metric(f"train_loss_{window}", tr, step=step)
                mlflow.log_metric(f"holdout_loss_{window}", ho, step=step)
        mlflow.log_metric("total_seconds", result.seconds)
        mlflow.log_artifact(str(report))
        return run.info.run_id


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make dlinear``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    args = parser.parse_args(argv)

    cfg = load_backtest_config(args.backtest_config)
    dl_cfg = load_models_config(args.models_config).dlinear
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
        folder = prepared_dir(args.processed_dir, dataset, data_cfg)
        sales, series = load_sales(folder, columns=sales_columns(dataset)), load_series(folder)
        tag, version = folder.name, dataset_version(folder)
        provenance = {"dataset_version": version, "config_hash": config_hash(raw_cfg)}

        started = time.perf_counter()
        result, histories, linears = run_dlinear(sales, cfg, dl_cfg, dataset)
        references = load_references(reports, dataset, tag)
        report = write_report(
            result,
            histories,
            linears,
            series,
            references,
            dl_cfg,
            dataset,
            tag,
            provenance,
            reports,
        )
        save_forecasts({result.name: result}, Path(args.forecasts_dir) / dataset / tag)
        print(f"[{dataset}] wrote {report} in {time.perf_counter() - started:.0f}s")
        if not args.no_track:
            run_id = log_to_mlflow(
                result, histories, raw_cfg, Path(args.base_config), version, dataset, tag, report
            )
            print(f"[{dataset}] logged MLflow run {run_id} ({result.name}, stage=backtest)")
        head, _ = comparison_tables(result, references)
        print(head.round(4).to_string())


if __name__ == "__main__":
    main()
