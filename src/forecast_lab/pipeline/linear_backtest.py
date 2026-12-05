"""Phase 7a: backtest the closed-form global linear model (``make linear``).

The model maps the last ``L`` days of a series (divided by their mean) to the next 28 days
with one shared ridge regression (``forecast_lab.models.linear``). It is the best DLinear
can do under squared error, so step 7b's DLinear is judged against it.

How it stays honest, as in the LightGBM tuning (D-039):

* The grid (lookback x weighting x ridge strength) is scored on the ``tune_windows`` only.
* The best setting is then run on every validation window; the window left out of the grid
  (``val_1``) is the held-out check. The test window is never used.
* The fit is closed-form and has no randomness, so a rerun gives the same numbers.

The report puts the model next to the saved Phase 5 baselines and Phase 6 LightGBM results.
It holds numbers only; conclusions are written after reading them.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    LinearConfig,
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
from forecast_lab.evaluation.splits import Window, split
from forecast_lab.features.lags import Panel
from forecast_lab.models.linear import (
    LinearModel,
    Weighting,
    fill_excluded_days,
    input_windows,
    normal_equations,
    solve,
)
from forecast_lab.pipeline.backtest import (
    ModelResult,
    _md_table,
    class_table,
    resolve_windows,
    sales_columns,
    save_forecasts,
    validation_windows,
)
from forecast_lab.pipeline.lgbm_backtest import comparison_tables

MODEL_NAME = "linear_ridge"
REFERENCE_REPORTS = ("baselines", "lightgbm", "lightgbm_tuned")


@dataclass(frozen=True)
class Spec:
    """One point of the grid."""

    lookback: int
    weighting: Weighting
    alpha: float

    def label(self) -> str:
        """Short text for logs and reports."""
        return f"L={self.lookback}, weighting={self.weighting}, alpha={self.alpha:g}"


@dataclass
class PreparedWindow:
    """History matrix, scorer and forecast days of one validation window, built once."""

    window: Window
    y: np.ndarray  # (n, days) history; excluded month-days filled; columns after origin NaN
    origin: int  # column of the last known day
    ids: np.ndarray  # (n,) series ids
    forecast_dates: pd.DatetimeIndex  # the horizon days
    scorer: WindowScorer
    scored_ids: set[str]


def prepare_window(
    sales: pd.DataFrame, window: Window, cfg: BacktestConfig, dataset: str
) -> PreparedWindow:
    """Cut the history at the window's origin and build its matrix and scorer."""
    train, actual = split(sales, window)
    panel = Panel.from_long(
        train[["unique_id", "ds", "y"]], cfg.horizon, window.train_end, with_price=False
    )
    y = fill_excluded_days(panel.y, panel.dates, cfg.exclude_for(dataset))
    return PreparedWindow(
        window=window,
        y=y,
        origin=panel.origin,
        ids=panel.ids,
        forecast_dates=panel.dates[panel.origin + 1 :],
        scorer=WindowScorer(train, actual, cfg, dataset),
        scored_ids=set(actual["unique_id"].astype(str)),
    )


def forecast_frame(model: LinearModel, pw: PreparedWindow) -> pd.DataFrame:
    """Forecast the window's days for the series that are scored."""
    pred = model.predict(input_windows(pw.y, pw.origin, model.lookback))
    n, horizon = pred.shape
    frame = pd.DataFrame(
        {
            "unique_id": np.repeat(pw.ids.astype(str), horizon),
            "ds": np.tile(pw.forecast_dates[:horizon], n),
            "y_hat": pred.ravel(),
        }
    )
    return frame.loc[frame["unique_id"].isin(pw.scored_ids)].reset_index(drop=True)


def fit(pw: PreparedWindow, spec: Spec, lin_cfg: LinearConfig, horizon: int) -> LinearModel:
    """Fit the linear model on one window's history (targets up to the origin only)."""
    eq = normal_equations(
        pw.y,
        pw.origin,
        spec.lookback,
        horizon,
        lin_cfg.train_days,
        lin_cfg.min_live_days,
        spec.weighting,
        lin_cfg.chunk_rows,
    )
    return solve(eq, spec.alpha)


def check_tune_windows(names: tuple[str, ...], windows: list[Window]) -> None:
    """Tune windows must be validation windows, and at least one must be left out.

    Raises:
        ValueError: Otherwise.
    """
    valid = {w.name for w in windows}
    unknown = sorted(set(names) - valid)
    if unknown:
        raise ValueError(f"tune_windows {unknown} are not validation windows {sorted(valid)}")
    if not valid - set(names):
        raise ValueError("keep at least one validation window out of tuning as a held-out check")


# ---------------------------------------------------------------- grid


def run_grid(
    prepared: dict[str, PreparedWindow],
    lin_cfg: LinearConfig,
    horizon: int,
    dataset: str = "",
    log: bool = True,
) -> pd.DataFrame:
    """Score every grid point on the tuning windows.

    The normal equations are built once per (window, lookback, weighting) and solved for
    every ridge strength, which is cheap.

    Returns:
        One row per grid point: ``lookback, weighting, alpha, wrmsse_<window>...,
        wrmsse_mean, fit_seconds``, best first.
    """
    rows: dict[tuple[int, str, float], dict[str, Any]] = {}
    for lookback in lin_cfg.lookbacks:
        for weighting in lin_cfg.weightings:
            for name in lin_cfg.tune_windows:
                pw = prepared[name]
                t0 = time.perf_counter()
                eq = normal_equations(
                    pw.y,
                    pw.origin,
                    lookback,
                    horizon,
                    lin_cfg.train_days,
                    lin_cfg.min_live_days,
                    weighting,
                    lin_cfg.chunk_rows,
                )
                build = time.perf_counter() - t0
                for alpha in lin_cfg.alphas:
                    row = rows.setdefault(
                        (lookback, weighting, alpha),
                        {
                            "lookback": lookback,
                            "weighting": weighting,
                            "alpha": alpha,
                            "fit_seconds": 0.0,
                        },
                    )
                    t1 = time.perf_counter()
                    model = solve(eq, alpha)
                    row["fit_seconds"] += build / len(lin_cfg.alphas) + time.perf_counter() - t1
                    row[f"wrmsse_{name}"] = pw.scorer.score(forecast_frame(model, pw))["wrmsse"]
            if log:
                best = min(
                    np.mean(
                        [
                            rows[(lookback, weighting, a)][f"wrmsse_{w}"]
                            for w in lin_cfg.tune_windows
                        ]
                    )
                    for a in lin_cfg.alphas
                )
                print(
                    f"[{dataset}] grid L={lookback} weighting={weighting}: "
                    f"best mean WRMSSE {best:.4f} on {', '.join(lin_cfg.tune_windows)}",
                    flush=True,
                )
    grid = pd.DataFrame(rows.values())
    grid["wrmsse_mean"] = grid[[f"wrmsse_{w}" for w in lin_cfg.tune_windows]].mean(axis=1)
    order = ["wrmsse_mean", "lookback", "alpha"]  # ties: shorter lookback, stronger ridge
    return grid.sort_values(order, ascending=[True, True, False]).reset_index(drop=True)


def best_spec(grid: pd.DataFrame) -> Spec:
    """The first row of a sorted grid."""
    top = grid.iloc[0]
    weighting = cast(Weighting, str(top["weighting"]))
    return Spec(int(top["lookback"]), weighting, float(top["alpha"]))


def edge_notes(spec: Spec, lin_cfg: LinearConfig) -> list[str]:
    """Warnings for a chosen value at the edge of the grid (the best may lie beyond it)."""
    notes = []
    if len(lin_cfg.lookbacks) > 1 and spec.lookback in (
        min(lin_cfg.lookbacks),
        max(lin_cfg.lookbacks),
    ):
        notes.append(f"lookback {spec.lookback} is at the edge of the grid {lin_cfg.lookbacks}")
    if len(lin_cfg.alphas) > 1 and spec.alpha in (min(lin_cfg.alphas), max(lin_cfg.alphas)):
        notes.append(f"alpha {spec.alpha:g} is at the edge of the grid {lin_cfg.alphas}")
    return notes


# ---------------------------------------------------------------- final run


def run_linear(
    sales: pd.DataFrame,
    cfg: BacktestConfig,
    lin_cfg: LinearConfig,
    spec: Spec,
    dataset: str,
    prepared: dict[str, PreparedWindow] | None = None,
    log: bool = True,
    name: str = MODEL_NAME,
    windows: list[Window] | None = None,
) -> tuple[ModelResult, dict[str, LinearModel]]:
    """Fit, forecast and score one setting on every validation window.

    Args:
        sales: Prepared long sales.
        cfg: Backtest settings.
        lin_cfg: Linear-model settings.
        spec: Lookback, weighting and ridge strength to use.
        dataset: ``"m5"`` or ``"electricity"``.
        prepared: Windows already built by :func:`prepare_window` (others are built here).
        log: Print progress.
        name: Model name for forecasts, reports and MLflow.
        windows: Windows to run (default: the validation windows).

    Returns:
        The :class:`ModelResult` and the fitted model of every window.
    """
    prepared = dict(prepared or {})
    result = ModelResult(name)
    models: dict[str, LinearModel] = {}
    for window in resolve_windows(sales, cfg, windows):
        pw = prepared.get(window.name) or prepare_window(sales, window, cfg, dataset)
        t0 = time.perf_counter()
        model = fit(pw, spec, lin_cfg, cfg.horizon)
        fit_seconds = time.perf_counter() - t0
        frame = forecast_frame(model, pw)
        metrics, bottom = pw.scorer.score_detail(frame)
        metrics["fit_seconds"] = fit_seconds
        result.by_window[window.name] = metrics
        result.bottom.append(bottom.assign(window=window.name))
        result.forecasts[window.name] = frame
        result.seconds += fit_seconds
        models[window.name] = model
        if log:
            held = "" if window.name in lin_cfg.tune_windows else " (held out)"
            print(
                f"[{dataset}] {window.name}{held}: fit {fit_seconds:.1f}s, "
                f"WRMSSE {metrics['wrmsse']:.4f}",
                flush=True,
            )
    return result, models


def weight_by_input_week(model: LinearModel, weeks: int = 8) -> pd.Series:
    """Sum of the weights on each input week, averaged over the forecast days.

    Week 1 is the 7 days just before the origin. On mean-scaled inputs these sums show how far
    back the model looks; ``older`` collects everything before the listed weeks.
    """
    per_day = model.coef.mean(axis=1)[::-1]  # most recent input day first
    out = {
        f"week {k + 1}": float(per_day[7 * k : 7 * (k + 1)].sum())
        for k in range(min(weeks, len(per_day) // 7))
    }
    out["older"] = float(per_day[7 * weeks :].sum()) if len(per_day) > 7 * weeks else 0.0
    out["intercept"] = float(model.intercept.mean())
    return pd.Series(out)


# ---------------------------------------------------------------- report


def load_references(
    reports_dir: Path, dataset: str, tag: str, name: str = MODEL_NAME
) -> dict[str, Any] | None:
    """Saved results of earlier phases (baselines, LightGBM, tuned LightGBM), if any."""
    models: dict[str, Any] = {}
    for source in REFERENCE_REPORTS:
        path = reports_dir / f"{source}_{dataset}_{tag}.json"
        if path.is_file():
            models |= json.loads(path.read_text(encoding="utf-8"))["models"]
    models.pop(name, None)
    return {"models": models} if models else None


def write_report(
    result: ModelResult,
    spec: Spec,
    grid: pd.DataFrame,
    models: dict[str, LinearModel],
    series: pd.DataFrame,
    references: dict[str, Any] | None,
    dataset: str,
    tag: str,
    provenance: dict[str, str],
    reports_dir: Path,
    tune_windows: tuple[str, ...],
    edges: list[str] | None = None,
) -> Path:
    """Write ``reports/<name>_<dataset>_<tag>.md|json`` and the full grid as CSV."""
    edges = edges or []
    head, levels = comparison_tables(result, references)
    classes = class_table({result.name: result}, series)
    weeks = pd.DataFrame({w: weight_by_input_week(m) for w, m in models.items()})
    own = result.mean_metrics()
    held = [w for w in result.by_window if w not in tune_windows]
    note = (
        "Other rows come from saved reports (Phase 5 baselines, Phase 6 LightGBM): same "
        "windows, same scorer."
        if references
        else "No earlier report found, so there are no comparison rows."
    )
    grid_cols = [
        "lookback",
        "weighting",
        "alpha",
        *[f"wrmsse_{w}" for w in tune_windows],
        "wrmsse_mean",
    ]
    lines = [
        f"# {result.name}: {dataset} ({tag})",
        "",
        "Validation windows only; the test window stays locked until Phase 10.",
        "",
        f"- chosen setting: {spec.label()} (best mean WRMSSE on {', '.join(tune_windows)})",
        f"- held-out window(s), not used to choose: {', '.join(held) or 'none'}",
        *(f"- note: {n}" for n in edges),
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        "",
        "## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)",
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
        f"## Grid on {', '.join(tune_windows)} (top 10 of {len(grid)}; all rows in the CSV)",
        "",
        *_md_table(grid[grid_cols].head(10).set_index("lookback"), "lookback"),
        "",
        "## Weight on each input week (sum of weights, mean over the 28 forecast days)",
        "",
        "Inputs are divided by their mean, so a week whose weights sum to 0.5 contributes about",
        "half of the forecast level. Week 1 is the week just before the origin.",
        "",
        *_md_table(weeks, "input"),
        "",
        f"Fit time per window: {own['fit_seconds']:.1f}s.",
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"{result.name}_{dataset}_{tag}"
    payload = {
        "dataset": dataset,
        "subset": tag,
        "provenance": provenance,
        "windows": list(result.by_window),
        "setting": {"lookback": spec.lookback, "weighting": spec.weighting, "alpha": spec.alpha},
        "tune_windows": list(tune_windows),
        "models": {result.name: {"mean": own, "by_window": result.by_window}},
    }
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    grid.to_csv(reports_dir / f"{result.name}_{dataset}_{tag}_grid.csv", index=False)
    return stem.with_suffix(".md")


def log_to_mlflow(
    result: ModelResult,
    spec: Spec,
    raw_cfg: dict[str, Any],
    project_base: Path,
    version: str,
    dataset: str,
    tag: str,
    report: Path,
) -> str:
    """One MLflow run for the chosen setting on this dataset; returns the run id."""
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(project_base)
    tags = {
        "stage": "backtest",
        "phase": "7a",
        "model": result.name,
        "model_family": "linear",
        "dataset": dataset,
        "subset": tag,
    }
    with tracked_run(f"{result.name}-{dataset}", project.tracking, raw_cfg, version, tags) as run:
        mlflow.log_params({f"linear.{k}": str(v) for k, v in raw_cfg["models"]["linear"].items()})
        mlflow.log_params(
            {"lookback": spec.lookback, "weighting": spec.weighting, "alpha": spec.alpha}
        )
        mlflow.log_metrics(result.mean_metrics())
        for window, metrics in result.by_window.items():
            mlflow.log_metrics({f"{k}_{window}": v for k, v in metrics.items()})
        mlflow.log_metric("total_seconds", result.seconds)
        mlflow.log_artifact(str(report))
        mlflow.log_artifact(str(report.with_name(f"{result.name}_{dataset}_{tag}_grid.csv")))
        return run.info.run_id


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make linear``)."""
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
    lin_cfg = load_models_config(args.models_config).linear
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
        windows = validation_windows(sales, cfg)
        check_tune_windows(lin_cfg.tune_windows, windows)
        prepared = {w.name: prepare_window(sales, w, cfg, dataset) for w in windows}
        grid = run_grid(prepared, lin_cfg, cfg.horizon, dataset)
        spec = best_spec(grid)
        edges = edge_notes(spec, lin_cfg)
        print(f"[{dataset}] chosen: {spec.label()}", flush=True)
        for note in edges:
            print(f"[{dataset}] note: {note}", flush=True)
        result, models = run_linear(sales, cfg, lin_cfg, spec, dataset, prepared)

        references = load_references(reports, dataset, tag)
        report = write_report(
            result,
            spec,
            grid,
            models,
            series,
            references,
            dataset,
            tag,
            provenance,
            reports,
            lin_cfg.tune_windows,
            edges,
        )
        save_forecasts({result.name: result}, Path(args.forecasts_dir) / dataset / tag)
        print(f"[{dataset}] wrote {report} in {time.perf_counter() - started:.0f}s")
        if not args.no_track:
            run_id = log_to_mlflow(
                result, spec, raw_cfg, Path(args.base_config), version, dataset, tag, report
            )
            print(f"[{dataset}] logged MLflow run {run_id} ({result.name}, stage=backtest)")
        head, _ = comparison_tables(result, references)
        print(head.round(4).to_string())


if __name__ == "__main__":
    main()
