"""Phase 9: conformal quantiles for every model from its saved forecasts (``make conformal``).

For each model and each validation window that has an earlier window (val_2, val_1), the
residuals of the earlier windows calibrate quantile offsets, which turn the window's point (or
native quantile) forecast into the 9 M5 quantiles. These are scored with WSPL, the coverage
and width of the 50/67/95/99% intervals, and how often actuals fall below each quantile.

Every combination of scale, horizon grouping and calibration windows is scored, and the one
with the lowest mean WSPL per model and base is kept for Phase 10. Nothing is retrained and
the test window is never read: it takes about a minute.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    ConformalConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_models_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepared import dataset_version, load_sales, prepared_dir
from forecast_lab.evaluation.metrics import (
    KEYS,
    WindowScorer,
    interval_report,
    quantile_col,
    wspl_from_stats,
)
from forecast_lab.evaluation.splits import Window, check_forecast, drop_excluded_days, split
from forecast_lab.pipeline.backtest import _md_table, sales_columns, validation_windows
from forecast_lab.pipeline.horizon import load_forecasts
from forecast_lab.uncertainty.conformal import (
    Calibration,
    ConformalSpec,
    native_levels,
    quantile_hits,
    scaled_residuals,
    series_scale,
)


@dataclass
class PreparedWindow:
    """One validation window: its scorer and every per-series scale, all from before the origin."""

    window: Window
    scorer: WindowScorer
    scales: dict[str, pd.Series]


def prepare_windows(
    sales: pd.DataFrame, cfg: BacktestConfig, conf: ConformalConfig, dataset: str
) -> list[PreparedWindow]:
    """Validation windows, oldest first, with scorers and scales (test window excluded)."""
    out = []
    for window in validation_windows(sales, cfg):
        train, actual = split(sales, window)
        scales = {
            how: series_scale(train, cfg.horizon, how, conf.scale_floor) for how in conf.scales
        }
        out.append(PreparedWindow(window, WindowScorer(train, actual, cfg, dataset), scales))
    return out


def methods_for(forecast: pd.DataFrame, quantiles: tuple[float, ...]) -> list[str]:
    """``point`` always; ``cqr`` if the model has quantiles; ``native`` if it has all 9."""
    levels = native_levels(forecast)
    methods = ["point"]
    if levels:
        methods.append("cqr")
    if levels and all(any(abs(q - lv) < 1e-12 for lv in levels) for q in quantiles):
        methods.append("native")
    return methods


def uncertainty_scores(
    scorer: WindowScorer, forecast: pd.DataFrame, quantiles: tuple[float, ...]
) -> dict[str, float]:
    """WSPL, interval coverage and width, and the hit rate of each quantile on one window."""
    fc = drop_excluded_days(forecast, scorer.exclude).astype({"unique_id": str})
    cols = [quantile_col(q) for q in quantiles]
    check_forecast(fc, scorer.actual, cols)
    scored = scorer.actual.merge(fc[[*KEYS, *cols]], on=KEYS, how="left", validate="one_to_one")
    out = {"wspl": wspl_from_stats(scored, quantiles, scorer.stats)}
    for row in interval_report(scored, quantiles).itertuples():
        pct = f"{row.nominal * 100:g}"
        out[f"coverage_{pct}"] = row.coverage
        out[f"width_{pct}"] = row.mean_width
    for q, hit in quantile_hits(scored, quantiles).items():
        out[f"hit_{q:g}"] = hit
    return out


def run_model(
    name: str,
    by_window: dict[str, pd.DataFrame],
    prepared: list[PreparedWindow],
    cfg: BacktestConfig,
    conf: ConformalConfig,
) -> pd.DataFrame:
    """Score every method and combination of one model on the windows after the first.

    Returns:
        One row per (method, scale, grouping, calibration, window) with the metrics of
        :func:`uncertainty_scores`. ``native`` rows have no scale, grouping or calibration.
    """
    quantiles = cfg.quantiles
    rows = []
    methods = methods_for(by_window[prepared[0].window.name], quantiles)
    if "native" in methods:
        for pw in prepared[1:]:
            fc = by_window[pw.window.name]
            rows.append(
                {"method": "native", "window": pw.window.name}
                | uncertainty_scores(pw.scorer, fc, quantiles)
            )
    bases = [m for m in methods if m != "native"]
    for base, scale, grouping in itertools.product(bases, conf.scales, conf.groupings):
        spec = ConformalSpec(scale=scale, grouping=grouping, base=base)
        residuals = [
            scaled_residuals(
                by_window[pw.window.name],
                pw.scorer.actual,
                pw.scales[scale],
                pw.window.test_start,
                quantiles,
                spec,
            )
            for pw in prepared
        ]
        for k, pw in enumerate(prepared[1:], start=1):
            for calibration in conf.calibrations:
                # for val_2 "last" equals "all": val_3 is the only earlier window
                used = residuals[k - 1 : k] if calibration == "last" else residuals[:k]
                cal = Calibration.fit(used, quantiles, spec)
                fc = cal.apply(by_window[pw.window.name], pw.scales[scale], pw.window.test_start)
                rows.append(
                    {
                        "method": base,
                        "scale": scale,
                        "grouping": grouping,
                        "calibration": calibration,
                        "window": pw.window.name,
                        "n_residuals": cal.n_residuals,
                    }
                    | uncertainty_scores(pw.scorer, fc, quantiles)
                )
    return pd.DataFrame(rows).assign(model=name)


SPEC_COLS = ["method", "scale", "grouping", "calibration"]


def mean_over_windows(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean of every metric over windows, one row per (model, method, combination)."""
    keys = ["model", *SPEC_COLS]
    metrics = [c for c in scores.columns if c not in (*keys, "window", "n_residuals")]
    filled = scores.assign(**{c: scores[c].fillna("-") for c in SPEC_COLS if c in scores})
    return filled.groupby(keys, dropna=False)[metrics].mean().reset_index()


def best_specs(scores: pd.DataFrame) -> pd.DataFrame:
    """Lowest mean WSPL per (model, method): the combination Phase 10 uses."""
    means = mean_over_windows(scores)
    idx = means.groupby(["model", "method"])["wspl"].idxmin()
    return means.loc[idx].sort_values("wspl", ignore_index=True)


def per_window(scores: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    """WSPL per window of each chosen combination (index ``model / method``)."""
    filled = scores.assign(**{c: scores[c].fillna("-") for c in SPEC_COLS})
    chosen = filled.merge(best[["model", *SPEC_COLS]], on=["model", *SPEC_COLS])
    chosen["entry"] = chosen["model"] + " / " + chosen["method"]
    return chosen.pivot_table(index="entry", columns="window", values="wspl")


def refinement_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean WSPL over all models (``point`` base, every calibration) per scale x grouping.

    Shows what the per-series scale and the horizon groups each add, averaged across models.
    """
    point = mean_over_windows(scores.loc[scores["method"] == "point"])
    return point.pivot_table(index="scale", columns="grouping", values="wspl", aggfunc="mean")


def headline(best: pd.DataFrame, quantiles: tuple[float, ...]) -> pd.DataFrame:
    """Chosen combinations: WSPL, interval coverage and width, best WSPL first."""
    levels = sorted(round(1 - 2 * q, 10) for q in quantiles if q < 0.5)
    cols = ["wspl"]
    for lv in levels:
        cols += [f"coverage_{lv * 100:g}", f"width_{lv * 100:g}"]
    table = best.set_index(best["model"] + " / " + best["method"])
    out = table[["scale", "grouping", "calibration", *[c for c in cols if c in table]]]
    return out.rename_axis("entry")


def hit_table(best: pd.DataFrame, quantiles: tuple[float, ...]) -> pd.DataFrame:
    """Share of actuals at or below each quantile, for the chosen combinations."""
    table = best.set_index(best["model"] + " / " + best["method"])
    out = table[[f"hit_{q:g}" for q in quantiles]]
    out.columns = [f"{q:g}" for q in quantiles]
    return out.rename_axis("entry")


def write_report(
    scores: pd.DataFrame,
    cfg: BacktestConfig,
    dataset: str,
    tag: str,
    provenance: dict[str, str],
    reports_dir: Path,
) -> Path:
    """Write ``reports/conformal_<dataset>_<tag>.md|csv|json``. Numbers only, no conclusions."""
    best = best_specs(scores)
    windows = sorted(scores["window"].unique())
    lines = [
        f"# Conformal quantiles: {dataset} ({tag})",
        "",
        "Saved validation forecasts turned into the 9 M5 quantiles with offsets learned from "
        f"earlier windows' residuals, scored on {', '.join(windows)} (val_3 has no earlier "
        "window). Each entry shows its lowest-WSPL combination (D-058); `native` is the "
        "model's own quantiles, unchanged. Lower WSPL is better; coverage should match the "
        "nominal level.",
        "",
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        "",
        "## Chosen combinations (mean over windows)",
        "",
        *_md_table(headline(best, cfg.quantiles), "entry"),
        "",
        "## WSPL per window",
        "",
        *_md_table(per_window(scores, best), "entry"),
        "",
        "## Share of actuals at or below each quantile (ideal: the level)",
        "",
        *_md_table(hit_table(best, cfg.quantiles), "entry"),
        "",
        "## What scaling and grouping add (point base, mean WSPL over all models)",
        "",
        *_md_table(refinement_table(scores), "scale"),
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"conformal_{dataset}_{tag}"
    scores.to_csv(stem.with_suffix(".csv"), index=False)
    chosen = {
        f"{r.model} / {r.method}": {
            "model": r.model,
            "method": r.method,
            "scale": r.scale,
            "grouping": r.grouping,
            "calibration": r.calibration,
            "wspl": float(r.wspl),
        }
        for r in best.itertuples()
    }
    payload = {"provenance": provenance, "windows": windows, "chosen": chosen}
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return stem.with_suffix(".md")


def run_conformal(
    sales: pd.DataFrame,
    forecasts: dict[str, dict[str, pd.DataFrame]],
    cfg: BacktestConfig,
    conf: ConformalConfig,
    dataset: str,
) -> pd.DataFrame:
    """Every model's scores (see :func:`run_model`), stacked.

    Raises:
        ValueError: With fewer than two validation windows (nothing to calibrate on).
    """
    prepared = prepare_windows(sales, cfg, conf, dataset)
    if len(prepared) < 2:
        raise ValueError("conformal calibration needs at least two validation windows")
    frames = [run_model(m, fc, prepared, cfg, conf) for m, fc in forecasts.items()]
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make conformal``)."""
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
    conf = load_models_config(args.models_config).conformal
    data_cfg = load_data_config(args.data_config)
    if args.subset:
        data_cfg = data_cfg.model_copy(
            update={"subset": data_cfg.subset.model_copy(update={"mode": args.subset})}
        )
    raw_cfg = deep_merge(
        deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config)),
        {"models": {"conformal": load_yaml(args.models_config)["models"]["conformal"]}},
    )

    for dataset in ("m5", "electricity"):
        if args.dataset not in (dataset, "all"):
            continue
        folder = prepared_dir(args.processed_dir, dataset, data_cfg)
        tag = folder.name
        sales = load_sales(folder, columns=sales_columns(dataset))
        windows = validation_windows(sales, cfg)
        forecasts = load_forecasts(Path(args.forecasts_dir) / dataset / tag, conf.models, windows)
        missing = sorted(set(conf.models) - set(forecasts))
        if missing:
            print(f"[{dataset}] no saved forecasts for {missing}; skipped")
        if not forecasts:
            continue
        scores = run_conformal(sales, forecasts, cfg, conf, dataset)
        version = dataset_version(folder)
        provenance = {"dataset_version": version, "config_hash": config_hash(raw_cfg)}
        report = write_report(scores, cfg, dataset, tag, provenance, Path(args.reports_dir))
        print(f"[{dataset}] wrote {report}")
        with pd.option_context("display.width", 200):
            print(headline(best_specs(scores), cfg.quantiles).round(4).to_string())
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
    tags = {"stage": "uncertainty", "phase": "9", "dataset": dataset, "subset": tag}
    with tracked_run(f"conformal-{dataset}", project.tracking, raw_cfg, version, tags):
        for row in best_specs(scores).itertuples():
            prefix = f"{row.model}_{row.method}"
            metrics = {
                k: float(v)
                for k, v in row._asdict().items()
                if k.startswith(("wspl", "coverage_", "width_")) and np.isfinite(v)
            }
            mlflow.log_metrics({f"{prefix}_{k}": v for k, v in metrics.items()})
        for suffix in (".md", ".csv", ".json"):
            mlflow.log_artifact(str(report.with_suffix(suffix)))


if __name__ == "__main__":
    main()
