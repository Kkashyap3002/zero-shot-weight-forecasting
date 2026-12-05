"""Phase 10b: score every frozen model once on the locked test window (``make final-run``).

This is the only module that may touch the test window. Before anything runs it checks that

* ``docs/test_plan.md`` says FROZEN (D-060, D-061), and
* no tracked file has uncommitted changes, so every result points to a clean commit.

Each model is refit at the test origin with the settings the plan froze (nothing is tuned
here), forecasts the 28 test days, and is scored by the same scorer as on validation. Forecasts
go to ``data/interim/test_forecasts/`` (never the validation folder) and a manifest records the
commit and the plan's hash.

A model that already has a test forecast is skipped: the test is scored once. ``--redo NAME`` is
for a technical failure only (a crash, a missing file) and is written to the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    DataConfig,
    FeaturesConfig,
    ModelsConfig,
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
from forecast_lab.evaluation.splits import Window
from forecast_lab.pipeline.backtest import (
    ALL_BASELINES,
    ModelResult,
    locked_window,
    run_baselines,
    sales_columns,
    save_forecasts,
)
from forecast_lab.tracking import get_git_commit, is_git_dirty

PLAN_PATH = Path("docs/test_plan.md")
FROZEN_MARK = "**Status: FROZEN**"
TUNED_CONFIG = Path("configs/lightgbm_tuned.yaml")
TEST_FORECASTS = "data/interim/test_forecasts"


class PlanError(SystemExit):
    """Raised when the test run is not allowed to start."""


def check_plan(path: Path = PLAN_PATH) -> str:
    """Require a frozen plan and return its SHA-256.

    Raises:
        PlanError: If the file is missing or not marked FROZEN.
    """
    if not path.is_file():
        raise PlanError(f"{path} not found: the test plan must exist before the test is run")
    text = path.read_text(encoding="utf-8")
    if FROZEN_MARK not in text:
        raise PlanError(f"{path} is not FROZEN: freeze the plan (D-060) before scoring the test")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_clean_tree(dirty: Callable[[], bool] = is_git_dirty) -> None:
    """Refuse to run with uncommitted changes to tracked files.

    Raises:
        PlanError: If any tracked file differs from the last commit.
    """
    if dirty():
        raise PlanError("tracked files have uncommitted changes: commit them, then run again")


# ---------------------------------------------------------------- what to run


@dataclass
class Context:
    """Everything a runner needs: data, the one window, and the frozen settings."""

    dataset: str
    tag: str
    data_version: str
    sales: pd.DataFrame
    series: pd.DataFrame
    calendar: pd.DataFrame | None
    cfg: BacktestConfig
    window: Window
    models_cfg: ModelsConfig
    tuned_cfg: ModelsConfig | None
    feat_cfg: FeaturesConfig
    reports_dir: Path
    extra: dict[str, Any] = field(default_factory=dict)


Runner = Callable[[Context], list[ModelResult]]


@dataclass(frozen=True)
class Entry:
    """A runnable model: the forecast names it writes and how to produce them."""

    outputs: tuple[str, ...]
    run: Runner
    datasets: tuple[str, ...] = ("m5", "electricity")


def frozen_linear_spec(reports_dir: Path, dataset: str, tag: str) -> Any:
    """The linear model's lookback, weighting and ridge strength chosen in Phase 7a.

    Read from the committed validation report; the grid is not rerun.

    Raises:
        PlanError: If the report is missing.
    """
    from forecast_lab.pipeline.linear_backtest import Spec

    path = reports_dir / f"linear_ridge_{dataset}_{tag}.json"
    if not path.is_file():
        raise PlanError(f"{path} not found: the frozen linear setting comes from that report")
    setting = json.loads(path.read_text(encoding="utf-8"))["setting"]
    return Spec(setting["lookback"], setting["weighting"], setting["alpha"])


def _baselines(ctx: Context) -> list[ModelResult]:
    results = run_baselines(
        ctx.sales,
        ctx.cfg,
        ctx.models_cfg.baselines,
        ctx.dataset,
        ALL_BASELINES,
        windows=[ctx.window],
    )
    return list(results.values())


def _lightgbm(ctx: Context) -> list[ModelResult]:
    from forecast_lab.pipeline.lgbm_backtest import run_lightgbm

    result, _ = run_lightgbm(
        ctx.sales,
        ctx.series,
        ctx.calendar,
        ctx.cfg,
        ctx.feat_cfg,
        ctx.models_cfg.lightgbm,
        ctx.dataset,
        windows=[ctx.window],
    )
    return [result]


def _lightgbm_tuned(ctx: Context) -> list[ModelResult]:
    from forecast_lab.pipeline.lgbm_backtest import run_lightgbm

    if ctx.tuned_cfg is None:
        raise PlanError(f"{TUNED_CONFIG} not found: run `make tune` (it writes the tuned settings)")
    result, _ = run_lightgbm(
        ctx.sales,
        ctx.series,
        ctx.calendar,
        ctx.cfg,
        ctx.feat_cfg,
        ctx.tuned_cfg.lightgbm,
        ctx.dataset,
        name="lightgbm_tuned",
        windows=[ctx.window],
    )
    return [result]


def _linear(ctx: Context) -> list[ModelResult]:
    from forecast_lab.pipeline.linear_backtest import run_linear

    spec = frozen_linear_spec(ctx.reports_dir, ctx.dataset, ctx.tag)
    print(f"[{ctx.dataset}] linear_ridge frozen setting: {spec.label()}", flush=True)
    result, _ = run_linear(
        ctx.sales, ctx.cfg, ctx.models_cfg.linear, spec, ctx.dataset, windows=[ctx.window]
    )
    return [result]


def _dlinear(ctx: Context) -> list[ModelResult]:
    from forecast_lab.pipeline.dlinear_backtest import run_dlinear

    result, _, _ = run_dlinear(
        ctx.sales, ctx.cfg, ctx.models_cfg.dlinear, ctx.dataset, windows=[ctx.window]
    )
    return [result]


def _timesfm(version: str) -> Runner:
    def run(ctx: Context) -> list[ModelResult]:
        from forecast_lab.pipeline.timesfm_backtest import run_timesfm

        tf_cfg = ctx.models_cfg.timesfm
        cache_root = Path(tf_cfg.cache_dir) / ctx.dataset / ctx.tag
        mean_res, median_res = run_timesfm(
            ctx.sales,
            ctx.cfg,
            tf_cfg,
            version,
            ctx.dataset,
            ctx.data_version,
            cache_root,
            windows=[ctx.window],
        )
        return [mean_res, median_res]

    return run


REGISTRY: dict[str, Entry] = {
    "baselines": Entry(ALL_BASELINES, _baselines),
    "lightgbm": Entry(("lightgbm",), _lightgbm),
    "lightgbm_tuned": Entry(("lightgbm_tuned",), _lightgbm_tuned, datasets=("m5",)),
    "linear_ridge": Entry(("linear_ridge",), _linear),
    "dlinear": Entry(("dlinear",), _dlinear),
    "timesfm_3p0": Entry(("timesfm_3p0", "timesfm_3p0_median"), _timesfm("3.0")),
    "timesfm_2p5": Entry(("timesfm_2p5", "timesfm_2p5_median"), _timesfm("2.5")),
}
DEFAULT_ORDER = (
    "baselines",
    "linear_ridge",
    "lightgbm",
    "lightgbm_tuned",
    "dlinear",
    "timesfm_3p0",
    "timesfm_2p5",
)


# ---------------------------------------------------------------- running


def has_forecasts(root: Path, names: tuple[str, ...], window: str) -> bool:
    """True if every output of an entry already has a saved test forecast."""
    return all((root / n / f"{window}.parquet").is_file() for n in names)


def run_final(
    ctx: Context,
    names: tuple[str, ...],
    registry: dict[str, Entry],
    forecasts_root: Path,
    redo: tuple[str, ...] = (),
    log: bool = True,
) -> dict[str, list[str]]:
    """Run the entries that have no test forecast yet; save forecasts and metrics.

    Args:
        ctx: Data and frozen settings for one dataset.
        names: Registry entries to run, in order.
        registry: Name to :class:`Entry`.
        forecasts_root: ``<test_forecasts>/<dataset>/<tag>``.
        redo: Entries to run again even if a forecast exists (technical failures only).
        log: Print progress.

    Returns:
        ``{"ran": [...], "skipped": [...], "redone": [...], "not_for_dataset": [...]}``.

    Raises:
        PlanError: For an unknown entry, or a ``redo`` entry that is not being run.
    """
    unknown = sorted((set(names) | set(redo)) - set(registry))
    if unknown:
        raise PlanError(f"unknown models {unknown}; choose from {', '.join(registry)}")
    if set(redo) - set(names):
        raise PlanError("--redo names must be among the models being run")
    done: dict[str, list[str]] = {"ran": [], "skipped": [], "redone": [], "not_for_dataset": []}
    for name in names:
        entry = registry[name]
        if ctx.dataset not in entry.datasets:
            done["not_for_dataset"].append(name)
            continue
        exists = has_forecasts(forecasts_root, entry.outputs, ctx.window.name)
        if exists and name not in redo:
            done["skipped"].append(name)
            if log:
                print(f"[{ctx.dataset}] {name}: test forecast exists, skipped", flush=True)
            continue
        started = time.perf_counter()
        results = entry.run(ctx)
        save_forecasts({r.name: r for r in results}, forecasts_root)
        for r in results:
            write_metrics(r, ctx, ctx.reports_dir)
        done["redone" if exists else "ran"].append(name)
        if log:
            line = ", ".join(
                f"{r.name} {r.by_window[ctx.window.name]['wrmsse']:.4f}" for r in results
            )
            print(f"[{ctx.dataset}] {name}: {line} ({time.perf_counter() - started:.0f}s)")
    return done


def write_metrics(result: ModelResult, ctx: Context, reports_dir: Path) -> Path:
    """``reports/test_<model>_<dataset>_<tag>.json``: the test-window metrics of one model."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"test_{result.name}_{ctx.dataset}_{ctx.tag}.json"
    payload = {
        "model": result.name,
        "dataset": ctx.dataset,
        "window": ctx.window.name,
        "test_start": str(ctx.window.test_start.date()),
        "test_end": str(ctx.window.test_end.date()),
        "metrics": result.by_window[ctx.window.name],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def write_manifest(
    ctx: Context, done: dict[str, list[str]], plan_hash: str, commit: str, reports_dir: Path
) -> Path:
    """``reports/test_run_<dataset>_<tag>.json``: what ran, on which commit and plan."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"test_run_{ctx.dataset}_{ctx.tag}.json"
    history = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.is_file() else []
    history.append(
        {
            "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": commit,
            "plan_sha256": plan_hash,
            "locked_window": [str(ctx.window.test_start.date()), str(ctx.window.test_end.date())],
            **done,
        }
    )
    path.write_text(json.dumps({"runs": history}, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make final-run``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="m5")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--models", default=",".join(DEFAULT_ORDER), help="comma-separated")
    parser.add_argument("--redo", default="", help="rerun after a technical failure only")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--features-config", default="configs/features.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--forecasts-dir", default=TEST_FORECASTS)
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--plan", default=str(PLAN_PATH))
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    plan_hash = check_plan(Path(args.plan))
    check_clean_tree()
    commit = get_git_commit()

    cfg = load_backtest_config(args.backtest_config)
    models_cfg = load_models_config(args.models_config)
    tuned_cfg = load_models_config(TUNED_CONFIG) if TUNED_CONFIG.is_file() else None
    feat_cfg = load_features_config(args.features_config)
    data_cfg: DataConfig = load_data_config(args.data_config)
    if args.subset:
        data_cfg = data_cfg.model_copy(
            update={"subset": data_cfg.subset.model_copy(update={"mode": args.subset})}
        )
    raw_cfg = deep_merge(
        deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config)),
        deep_merge(load_yaml(args.models_config), load_yaml(args.features_config)),
    )
    raw_cfg = deep_merge(raw_cfg, {"data": {"subset": data_cfg.subset.model_dump(mode="json")}})
    names = tuple(n.strip() for n in args.models.split(",") if n.strip())
    redo = tuple(n.strip() for n in args.redo.split(",") if n.strip())
    reports = Path(args.reports_dir)

    for dataset in ("m5", "electricity"):
        if args.dataset not in (dataset, "all"):
            continue
        folder = prepared_dir(args.processed_dir, dataset, data_cfg)
        sales = load_sales(folder, columns=sales_columns(dataset))
        ctx = Context(
            dataset=dataset,
            tag=folder.name,
            data_version=dataset_version(folder),
            sales=sales,
            series=load_series(folder),
            calendar=load_calendar(folder),
            cfg=cfg,
            window=locked_window(sales, cfg),
            models_cfg=models_cfg,
            tuned_cfg=tuned_cfg,
            feat_cfg=feat_cfg,
            reports_dir=reports,
        )
        root = Path(args.forecasts_dir) / dataset / ctx.tag
        print(
            f"[{dataset}] TEST window {ctx.window.test_start.date()}..{ctx.window.test_end.date()}"
            f" on commit {commit[:7]}, plan {plan_hash[:8]}",
            flush=True,
        )
        done = run_final(ctx, names, REGISTRY, root, redo)
        manifest = write_manifest(ctx, done, plan_hash, commit, reports)
        print(f"[{dataset}] wrote {manifest}: {done}")
        if not args.no_track and (done["ran"] or done["redone"]):
            _log(ctx, done, raw_cfg, Path(args.base_config), manifest)


def _log(
    ctx: Context, done: dict[str, list[str]], raw_cfg: dict, base: Path, manifest: Path
) -> None:
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(base)
    tags = {"stage": "test", "phase": "10", "dataset": ctx.dataset, "subset": ctx.tag}
    with tracked_run(f"test-{ctx.dataset}", project.tracking, raw_cfg, ctx.data_version, tags):
        for name in done["ran"] + done["redone"]:
            for out in REGISTRY[name].outputs:
                path = ctx.reports_dir / f"test_{out}_{ctx.dataset}_{ctx.tag}.json"
                metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
                mlflow.log_metrics(
                    {
                        f"{out}_{k}": float(v)
                        for k, v in metrics.items()
                        if isinstance(v, int | float)
                    }
                )
        mlflow.log_artifact(str(manifest))
        mlflow.set_tag("config_hash_final", config_hash(raw_cfg))


if __name__ == "__main__":
    main()
