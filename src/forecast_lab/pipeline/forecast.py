"""Phase 11a: the production forecast (``make forecast``).

Forecasts the 28 days after the last day of data with the model the frozen evaluation chose
(tuned LightGBM, D-064), and adds the 9 M5 quantiles with its Phase 9 conformal combination,
calibrated on every scored window. Four stages run through the orchestrator:

1. ``validate``: the prepared data passes Phase 2's rules, and the calendar covers the horizon.
2. ``train``: LightGBM retrained on all history up to the last day, with the tuned settings
   (nothing is re-tuned); writes the model file and the point forecast.
3. ``calibrate``: conformal offsets from the residuals of val_3, val_2, val_1 and test; writes
   the quantile forecast.
4. ``publish``: sanity checks (complete, non-negative, ordered quantiles, total within bounds of
   recent sales), then the forecast table and a forecast card with full provenance.

A stage whose inputs have not changed since a finished run is reused (see ``orchestrator``).
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    ConformalConfig,
    FeaturesConfig,
    LightGBMConfig,
    ProductionConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_features_config,
    load_models_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepare import validate_long
from forecast_lab.data.prepared import (
    dataset_version,
    load_calendar,
    load_sales,
    load_series,
    prepared_dir,
)
from forecast_lab.evaluation.metrics import KEYS, quantile_col
from forecast_lab.evaluation.splits import Window, drop_excluded_days, split
from forecast_lab.pipeline.backtest import _md_table, locked_window, sales_columns
from forecast_lab.pipeline.backtest import validation_windows as val_windows
from forecast_lab.pipeline.orchestrator import Pipeline, Stage, StageRun, file_digest
from forecast_lab.tracking import get_git_commit, is_git_dirty
from forecast_lab.uncertainty.conformal import (
    Calibration,
    ConformalSpec,
    scaled_residuals,
    series_scale,
)

TUNED_CONFIG = Path("configs/lightgbm_tuned.yaml")


class ForecastSanityError(RuntimeError):
    """The forecast failed a publish check; nothing is published."""


@dataclass
class Inputs:
    """Data and settings shared by the stages (loaded once)."""

    dataset: str
    tag: str
    data_version: str
    sales: pd.DataFrame
    series: pd.DataFrame
    calendar: pd.DataFrame | None
    cfg: BacktestConfig
    feat_cfg: FeaturesConfig
    lgb_cfg: LightGBMConfig
    prod: ProductionConfig
    conf: ConformalConfig
    entry: dict[str, Any]  # the Phase 9 conformal combination
    residual_files: dict[str, Path]  # window name -> saved forecast of the scored window
    trust: dict[str, float] | None = None  # test-window results from the final report

    @property
    def origin(self) -> pd.Timestamp:
        """Last day of data: the forecast starts the day after."""
        return pd.Timestamp(self.sales["ds"].max())

    @property
    def horizon_days(self) -> pd.DatetimeIndex:
        """The forecast days."""
        return pd.date_range(self.origin + pd.Timedelta(days=1), periods=self.cfg.horizon)


# ---------------------------------------------------------------- stages


def run_validate(inp: Inputs) -> Callable[[StageRun], dict[str, Any]]:
    """Stage 1: Phase 2's data rules, plus a calendar that covers every forecast day."""

    def run(ctx: StageRun) -> dict[str, Any]:
        counts = validate_long(inp.sales)
        if inp.calendar is not None:
            last = pd.Timestamp(inp.calendar["ds"].max())
            if last < inp.horizon_days[-1]:
                raise ValueError(
                    f"calendar ends {last.date()}, before the last forecast day "
                    f"{inp.horizon_days[-1].date()}"
                )
        summary = counts | {
            "first_day": str(inp.sales["ds"].min().date()),
            "last_day": str(inp.origin.date()),
            "forecast_start": str(inp.horizon_days[0].date()),
            "forecast_end": str(inp.horizon_days[-1].date()),
        }
        (ctx.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        return summary

    return run


def run_train(inp: Inputs, trainer: Callable[..., Any] | None = None) -> Callable:
    """Stage 2: retrain on all history and forecast the horizon (point forecast)."""

    def run(ctx: StageRun) -> dict[str, Any]:
        from forecast_lab.features.lags import window_data
        from forecast_lab.models import lightgbm_model
        from forecast_lab.pipeline.lgbm_backtest import predict_frame

        train_fn = trainer or lightgbm_model.train_booster
        needed = ["unique_id", "ds", "y", *(["sell_price"] if "sell_price" in inp.sales else [])]
        data = window_data(
            inp.sales[needed],
            inp.series,
            inp.calendar,
            inp.origin,
            inp.cfg.horizon,
            inp.feat_cfg,
            inp.feat_cfg.scaled(inp.dataset),
            inp.cfg.exclude_for(inp.dataset),
        )
        booster = train_fn(data.train, data.train_target, inp.lgb_cfg)
        ids = set(inp.sales["unique_id"].astype(str))
        frame = predict_frame(booster, data, inp.lgb_cfg, ids)
        frame.to_parquet(ctx.out_dir / "point.parquet", index=False)
        if hasattr(booster, "save_model"):
            booster.save_model(str(ctx.out_dir / "model.txt"))
        return {"train_rows": data.n_train_rows, "forecast_rows": len(frame)}

    return run


def run_calibrate(inp: Inputs) -> Callable[[StageRun], dict[str, Any]]:
    """Stage 3: conformal offsets from every scored window, applied to the point forecast."""

    def run(ctx: StageRun) -> dict[str, Any]:
        quantiles = inp.cfg.quantiles
        spec = ConformalSpec(
            scale=inp.entry["scale"], grouping=inp.entry["grouping"], base=inp.entry["method"]
        )
        windows = {w.name: w for w in calibration_windows(inp.sales, inp.cfg)}
        residuals = []
        for name in inp.prod.calibration_windows:
            window = windows[name]
            train, actual = split(inp.sales, window)
            actual = drop_excluded_days(actual, inp.cfg.exclude_for(inp.dataset))
            scale = series_scale(train, inp.cfg.horizon, spec.scale, inp.conf.scale_floor)
            fc = pd.read_parquet(inp.residual_files[name])
            residuals.append(
                scaled_residuals(fc, actual, scale, window.test_start, quantiles, spec)
            )
        cal = Calibration.fit(residuals, quantiles, spec)
        point = pd.read_parquet(ctx.inputs["train"] / "point.parquet")
        scale = series_scale(inp.sales, inp.cfg.horizon, spec.scale, inp.conf.scale_floor)
        quant = cal.apply(point, scale, inp.horizon_days[0])
        quant.to_parquet(ctx.out_dir / "quantiles.parquet", index=False)
        cal.offsets.to_csv(ctx.out_dir / "offsets.csv")
        return {"spec": spec.label, "n_residuals": cal.n_residuals}

    return run


def sanity_checks(
    forecast: pd.DataFrame, inp: Inputs, quantiles: tuple[float, ...]
) -> dict[str, float]:
    """The publish gate. Returns the numbers checked.

    Raises:
        ForecastSanityError: Listing every failed check.
    """
    cols = [quantile_col(q) for q in quantiles]
    values = forecast[["y_hat", *cols]].to_numpy(dtype="float64")
    n_series = inp.sales["unique_id"].nunique()
    expected_rows = n_series * len(inp.horizon_days)
    recent = inp.sales.loc[inp.sales["ds"] > inp.origin - pd.Timedelta(days=inp.cfg.horizon)]
    ratio = float(forecast["y_hat"].sum() / max(recent["y"].sum(), 1e-9))
    problems = []
    if len(forecast) != expected_rows or forecast.duplicated(KEYS).any():
        problems.append(f"{len(forecast):,} rows, expected {expected_rows:,} unique (series, day)")
    if not set(forecast["ds"]) <= set(inp.horizon_days):
        problems.append("rows outside the forecast days")
    if not np.isfinite(values).all():
        problems.append("missing or infinite values")
    elif (values < 0).any():
        problems.append("negative values")
    elif (np.diff(values[:, 1:], axis=1) < 0).any():
        problems.append("quantiles out of order")
    lo, hi = inp.prod.total_ratio_bounds
    if not lo <= ratio <= hi:
        problems.append(f"forecast total is {ratio:.2f}x recent sales, outside [{lo}, {hi}]")
    if problems:
        raise ForecastSanityError("forecast not published:\n  " + "\n  ".join(problems))
    return {"rows": float(len(forecast)), "total_ratio": ratio}


def run_publish(inp: Inputs, provenance: dict[str, str]) -> Callable[[StageRun], dict[str, Any]]:
    """Stage 4: the publish gate, then the forecast table and its card."""

    def run(ctx: StageRun) -> dict[str, Any]:
        forecast = pd.read_parquet(ctx.inputs["calibrate"] / "quantiles.parquet")
        forecast = forecast.sort_values(KEYS, ignore_index=True)
        checks = sanity_checks(forecast, inp, inp.cfg.quantiles)
        forecast.to_parquet(ctx.out_dir / "forecast.parquet", index=False)
        card = forecast_card(forecast, inp, checks, provenance, ctx)
        (ctx.out_dir / "card.md").write_text(card, encoding="utf-8")
        return checks

    return run


def forecast_card(
    forecast: pd.DataFrame,
    inp: Inputs,
    checks: dict[str, float],
    provenance: dict[str, str],
    ctx: StageRun,
) -> str:
    """A one-page description of the forecast: what, from what, and how far to trust it."""
    summary = json.loads((ctx.inputs["validate"] / "summary.json").read_text("utf-8"))
    store = inp.series.assign(unique_id=inp.series["unique_id"].astype(str)).set_index("unique_id")
    frame = forecast.assign(
        store=forecast["unique_id"].map(store["store_id"]) if "store_id" in store else "all",
        week=((forecast["ds"] - inp.horizon_days[0]).dt.days // 7 + 1),
    )
    weekly = frame.pivot_table(index="store", columns="week", values="y_hat", aggfunc="sum")
    weekly.columns = [f"week {c}" for c in weekly.columns]
    widths = {
        f"{(1 - 2 * q) * 100:g}%": float(
            (forecast[quantile_col(1 - q)] - forecast[quantile_col(q)]).mean()
        )
        for q in sorted(q for q in inp.cfg.quantiles if q < 0.5)
    }
    lines = [
        f"# Forecast card: {inp.dataset} ({inp.tag})",
        "",
        f"Daily unit sales for {summary['series']:,} item x store series, "
        f"{summary['forecast_start']} to {summary['forecast_end']} (28 days), made from data "
        f"up to {summary['last_day']}. No actuals exist for these days in this dataset.",
        "",
        "## Provenance",
        "",
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        f"- model: `{inp.prod.model}`, retrained on all history with the tuned settings (D-064)",
        f"- quantiles: `{inp.prod.conformal_entry}` ({inp.entry['scale']} scale, "
        f"{inp.entry['grouping']} offsets), calibrated on "
        f"{', '.join(inp.prod.calibration_windows)}",
        "",
        "## Checks passed",
        "",
        f"- {int(checks['rows']):,} rows, one per series and day, all finite and >= 0, "
        "quantiles in order",
        f"- forecast total is {checks['total_ratio']:.2f}x the actual total of the last 28 days "
        f"(allowed {inp.prod.total_ratio_bounds[0]}-{inp.prod.total_ratio_bounds[1]})",
        "",
        "## How far to trust it",
        "",
        *trust_lines(inp),
        "",
        "Mean interval width per item-day, in units:",
        "",
        *(f"- {k}: {v:.2f}" for k, v in widths.items()),
        "",
        "## Point forecast by store and week (units)",
        "",
        "Sums of point forecasts; quantiles do not add up across series, so none are summed.",
        "",
        *_md_table(weekly, "store", digits=0),
        "",
    ]
    return "\n".join(lines)


def trust_lines(inp: Inputs) -> list[str]:
    """What the final report says about this model on the test window (or that it is missing)."""
    t = inp.trust
    if not t:
        return ["No final report found (`make final`): test-window accuracy unknown."]
    return [
        f"On the locked test window this model scored WRMSSE {t['wrmsse']:.4f}, and conformal "
        f"intervals of the same kind covered {t['coverage_95']:.1%} (95% interval) and "
        f"{t['coverage_99']:.1%} (99% interval) of actuals (`reports/final_*.md`). Weakest at "
        "item level, where TimesFM 3.0's quantiles were better (D-064)."
    ]


def load_trust(path: Path, prod: ProductionConfig) -> dict[str, float] | None:
    """Test WRMSSE and conformal coverage of the production model from ``final_*.json``."""
    if not path.is_file():
        return None
    final = json.loads(path.read_text(encoding="utf-8"))
    try:
        conformal = final["conformal"][prod.conformal_entry]
        return {
            "wrmsse": float(final["test"][prod.model]["wrmsse"]),
            "coverage_95": float(conformal["coverage_95"]),
            "coverage_99": float(conformal["coverage_99"]),
        }
    except KeyError:
        return None


# ---------------------------------------------------------------- wiring


def calibration_windows(sales: pd.DataFrame, cfg: BacktestConfig) -> list[Window]:
    """Every scored window, oldest first: the validation windows and the test window."""
    return [*val_windows(sales, cfg), locked_window(sales, cfg)]


def build_pipeline(
    inp: Inputs,
    provenance: dict[str, str],
    root: Path,
    code_version: str | None,
    trainer: Callable[..., Any] | None = None,
) -> Pipeline:
    """The four stages, with parameters that capture everything their output depends on."""
    files = {name: file_digest(path) for name, path in inp.residual_files.items()}
    return Pipeline(
        [
            Stage(
                "validate",
                run_validate(inp),
                params={"data_version": inp.data_version, "horizon": inp.cfg.horizon},
            ),
            Stage(
                "train",
                run_train(inp, trainer),
                deps=("validate",),
                params={
                    "lightgbm": inp.lgb_cfg.model_dump(mode="json"),
                    "features": inp.feat_cfg.model_dump(mode="json"),
                    "origin": str(inp.origin.date()),
                },
            ),
            Stage(
                "calibrate",
                run_calibrate(inp),
                deps=("train",),
                params={
                    "entry": inp.entry,
                    "windows": list(inp.prod.calibration_windows),
                    "residual_files": files,
                    "quantiles": list(inp.cfg.quantiles),
                    "scale_floor": inp.conf.scale_floor,
                },
            ),
            Stage(
                "publish",
                run_publish(inp, provenance),
                deps=("validate", "train", "calibrate"),
                params={
                    "bounds": list(inp.prod.total_ratio_bounds),
                    "provenance": provenance,
                    "trust": inp.trust,
                },
            ),
        ],
        root,
        code_version,
    )


def residual_files(
    sales: pd.DataFrame,
    cfg: BacktestConfig,
    prod: ProductionConfig,
    forecasts_dir: Path,
    test_dir: Path,
) -> dict[str, Path]:
    """Saved forecasts of the production model for each calibration window.

    Raises:
        FileNotFoundError: If any is missing (run the backtests and ``make final-run`` first).
    """
    out = {}
    for window in calibration_windows(sales, cfg):
        if window.name not in prod.calibration_windows:
            continue
        root = test_dir if window.role == "test" else forecasts_dir
        path = root / prod.model / f"{window.name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: needed to calibrate the quantiles")
        out[window.name] = path
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make forecast``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--features-config", default="configs/features.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--forecasts-dir", default="data/interim/forecasts")
    parser.add_argument("--test-forecasts-dir", default="data/interim/test_forecasts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--force", default="", help="comma-separated stages to rerun")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    dataset = "m5"
    cfg = load_backtest_config(args.backtest_config)
    models = load_models_config(args.models_config)
    prod, conf = models.production, models.conformal
    if not TUNED_CONFIG.is_file():
        raise SystemExit(
            f"{TUNED_CONFIG} not found: run `make tune` (it writes the tuned settings)"
        )
    lgb_cfg = load_models_config(TUNED_CONFIG).lightgbm
    feat_cfg = load_features_config(args.features_config)
    data_cfg = load_data_config(args.data_config)
    if args.subset:
        data_cfg = data_cfg.model_copy(
            update={"subset": data_cfg.subset.model_copy(update={"mode": args.subset})}
        )
    folder = prepared_dir(args.processed_dir, dataset, data_cfg)
    tag = folder.name
    reports = Path(args.reports_dir)
    choice = json.loads((reports / f"conformal_{dataset}_{tag}.json").read_text("utf-8"))
    if prod.conformal_entry not in choice["chosen"]:
        raise SystemExit(f"{prod.conformal_entry!r} not in the Phase 9 report's chosen entries")
    sales = load_sales(folder, columns=sales_columns(dataset))
    inp = Inputs(
        dataset=dataset,
        tag=tag,
        data_version=dataset_version(folder),
        sales=sales,
        series=load_series(folder),
        calendar=load_calendar(folder),
        cfg=cfg,
        feat_cfg=feat_cfg,
        lgb_cfg=lgb_cfg,
        prod=prod,
        conf=conf,
        entry=choice["chosen"][prod.conformal_entry],
        residual_files=residual_files(
            sales,
            cfg,
            prod,
            Path(args.forecasts_dir) / dataset / tag,
            Path(args.test_forecasts_dir) / dataset / tag,
        ),
        trust=load_trust(reports / f"final_{dataset}_{tag}.json", prod),
    )
    commit = None if is_git_dirty() else get_git_commit()
    if commit == "unknown":  # no repo and no baked-in commit: nothing to key a cache on
        commit = None
    if commit is None:
        print("[forecast] no clean commit known: caching is off and the card records no commit")
    raw_cfg = deep_merge(
        deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config)),
        {"production": prod.model_dump(mode="json"), "lightgbm": lgb_cfg.model_dump(mode="json")},
    )
    provenance = {
        "git_commit": commit or "uncommitted",
        "dataset_version": inp.data_version,
        "config_hash": config_hash(raw_cfg),
    }
    pipeline = build_pipeline(inp, provenance, Path(prod.cache_dir) / dataset / tag, commit)
    force = tuple(s.strip() for s in args.force.split(",") if s.strip())
    results = pipeline.run(force=force, log=lambda m: print(f"[forecast] {m}", flush=True))

    published = results["publish"].out_dir
    out_dir = Path(prod.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = str(inp.horizon_days[0].date())
    table = out_dir / f"forecast_{dataset}_{tag}_{start}.parquet"
    shutil.copyfile(published / "forecast.parquet", table)
    card = reports / f"forecast_{dataset}_{tag}.md"
    shutil.copyfile(published / "card.md", card)
    print(f"[forecast] wrote {table} and {card}")
    if not args.no_track:
        _log(results, raw_cfg, Path(args.base_config), inp, card, table)


def _log(results: dict, raw_cfg: dict, base: Path, inp: Inputs, card: Path, table: Path) -> None:
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(base)
    tags = {"stage": "forecast", "phase": "11", "dataset": inp.dataset, "subset": inp.tag}
    with tracked_run("forecast-m5", project.tracking, raw_cfg, inp.data_version, tags):
        for name, res in results.items():
            mlflow.set_tag(f"stage_{name}", f"{res.key}{' (reused)' if res.cached else ''}")
        mlflow.log_metric("total_ratio", float(results["publish"].info["total_ratio"]))
        mlflow.log_artifact(str(card))
        model = results["train"].out_dir / "model.txt"
        if model.is_file():
            mlflow.log_artifact(str(model))
        mlflow.log_param("forecast_file", str(table))


if __name__ == "__main__":
    main()
