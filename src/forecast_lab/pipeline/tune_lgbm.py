"""Phase 6b: tune LightGBM with Optuna, then check the result on a held-out window (``make tune``).

How it stays honest:

* Trials are scored on the ``tune_windows`` (``val_3`` and ``val_2``) only. ``val_1`` is never
  seen during the search, so the final run shows whether the tuned settings beat the untuned
  ones on a window the search could not fit. The test window is never used at all.
* Trial 0 is the untuned step 6a settings, so the search starts from the known reference.
* Features are built once per window and reused by every trial; only the model is refit.
* The study is stored in SQLite (``optuna.db``). Interrupting and rerunning ``make tune``
  continues the same study instead of starting again.

After the search, the best settings are written to ``configs/lightgbm_tuned.yaml`` and run on
all validation windows as ``lightgbm_tuned``, with the same runner, scorer and report as 6a.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from forecast_lab.config import (
    BacktestConfig,
    FeaturesConfig,
    LightGBMConfig,
    TuningConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_features_config,
    load_models_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepared import dataset_version
from forecast_lab.evaluation.metrics import WindowScorer
from forecast_lab.evaluation.splits import split
from forecast_lab.features.lags import WindowData, window_data
from forecast_lab.models import lightgbm_model
from forecast_lab.pipeline import lgbm_backtest
from forecast_lab.pipeline.backtest import _md_table, validation_windows

SPACE_VERSION = 1  # bump when the search space below changes, so a new study starts
TUNED_NAME = "lightgbm_tuned"


def suggest_config(trial: Any, base: LightGBMConfig) -> LightGBMConfig:
    """Draw one set of LightGBM settings from the search space.

    Ranges are centred on the untuned settings (which sit inside every range). Rounds are
    capped at 600 to keep a trial near 2 minutes per window on 4 cores.
    """
    return base.model_copy(
        update={
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_boost_round": trial.suggest_int("num_boost_round", 200, 600, step=100),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 1000, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            "tweedie_variance_power": trial.suggest_float("tweedie_variance_power", 1.05, 1.6),
        }
    )


SPACE_KEYS = (
    "learning_rate",
    "num_boost_round",
    "num_leaves",
    "min_data_in_leaf",
    "feature_fraction",
    "bagging_fraction",
    "lambda_l2",
    "tweedie_variance_power",
)


def start_params(base: LightGBMConfig) -> dict[str, Any]:
    """The untuned settings as trial parameters (queued as trial 0)."""
    return {k: getattr(base, k) for k in SPACE_KEYS}


@dataclass
class TuneWindow:
    """One tuning window, prepared once: features, scorer and the series being scored."""

    name: str
    data: WindowData
    scorer: WindowScorer
    scored_ids: set[str]


def prepare_windows(
    sales: pd.DataFrame,
    series: pd.DataFrame,
    calendar: pd.DataFrame | None,
    cfg: BacktestConfig,
    feat_cfg: FeaturesConfig,
    dataset: str,
    names: tuple[str, ...],
) -> list[TuneWindow]:
    """Build features and scorers for the tuning windows (validation windows only).

    Raises:
        ValueError: If a tuning window is not a validation window, or no validation window
            is left out of tuning to serve as the held-out check.
    """
    windows = {w.name: w for w in validation_windows(sales, cfg)}
    unknown = sorted(set(names) - set(windows))
    if unknown:
        raise ValueError(f"tune_windows {unknown} are not validation windows {sorted(windows)}")
    if not set(windows) - set(names):
        raise ValueError("keep at least one validation window out of tuning as a held-out check")
    needed = ["unique_id", "ds", "y", *(["sell_price"] if "sell_price" in sales else [])]
    out = []
    for name in names:
        w = windows[name]
        train, actual = split(sales, w)
        data = window_data(
            train[needed],
            series,
            calendar,
            w.train_end,
            cfg.horizon,
            feat_cfg,
            feat_cfg.scaled(dataset),
            cfg.exclude_for(dataset),
        )
        scorer = WindowScorer(train, actual, cfg, dataset)
        out.append(TuneWindow(name, data, scorer, set(actual["unique_id"].astype(str))))
    return out


def make_objective(
    windows: list[TuneWindow],
    base: LightGBMConfig,
    pruned: type[BaseException],
    trainer: Callable[..., Any] | None = None,
) -> Callable[[Any], float]:
    """Objective for Optuna: mean WRMSSE over the tuning windows (lower is better).

    After each window the trial reports that window's score, so a clearly bad trial can be
    stopped after its first window (``pruned`` is ``optuna.TrialPruned``).
    """
    train_fn = trainer or lightgbm_model.train_booster

    def objective(trial: Any) -> float:
        cfg = suggest_config(trial, base)
        scores = []
        started = time.perf_counter()
        for step, tw in enumerate(windows):
            booster = train_fn(tw.data.train, tw.data.train_target, cfg)
            frame = lgbm_backtest.predict_frame(booster, tw.data, cfg, tw.scored_ids)
            score = float(tw.scorer.score(frame)["wrmsse"])
            scores.append(score)
            trial.set_user_attr(f"wrmsse_{tw.name}", score)
            trial.report(score, step)
            if trial.should_prune():
                trial.set_user_attr("seconds", time.perf_counter() - started)
                raise pruned()
        trial.set_user_attr("seconds", time.perf_counter() - started)
        return float(np.mean(scores))

    return objective


def study_name(dataset: str, tag: str, tuning: TuningConfig, raw_cfg: dict[str, Any]) -> str:
    """Name that changes whenever anything the trials depend on changes."""
    key = {
        "space": SPACE_VERSION,
        "tuning": tuning.model_dump(mode="json", exclude={"n_trials", "storage"}),
        "features": raw_cfg.get("features", {}),
        "lightgbm": raw_cfg.get("models", {}).get("lightgbm", {}),
        "backtest": raw_cfg.get("backtest", {}),
    }
    return f"lgbm-{dataset}-{tag}-{config_hash(key, 8)}"


def run_study(
    objective: Callable[[Any], float], name: str, tuning: TuningConfig, base: LightGBMConfig
) -> Any:
    """Create or resume the study and run until ``n_trials`` trials have finished."""
    import optuna
    from optuna.trial import TrialState

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        storage=tuning.storage,
        study_name=name,
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(
            seed=tuning.seed, n_startup_trials=tuning.n_startup_trials
        ),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=tuning.prune_after_trials),
    )
    if not study.get_trials(deepcopy=False):
        study.enqueue_trial(start_params(base), user_attrs={"source": "untuned 6a settings"})
    finished = (TrialState.COMPLETE, TrialState.PRUNED)
    done = len(study.get_trials(deepcopy=False, states=finished))
    remaining = max(0, tuning.n_trials - done)
    print(f"study {name}: {done} trials finished, running {remaining} more", flush=True)

    def progress(study: Any, trial: Any) -> None:
        complete = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        best = study.best_value if complete else float("nan")
        value = "pruned" if trial.state == TrialState.PRUNED else f"{trial.value:.4f}"
        seconds = trial.user_attrs.get("seconds", float("nan"))
        print(
            f"  trial {trial.number:>3}: {value:>8}  ({seconds:.0f}s)  best {best:.4f}", flush=True
        )

    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True, callbacks=[progress])
    return study


def trials_table(study: Any) -> pd.DataFrame:
    """One row per finished trial: state, mean and per-window WRMSSE, seconds and settings."""
    rows = []
    for t in study.get_trials(deepcopy=False):
        if t.state.name not in ("COMPLETE", "PRUNED"):
            continue
        rows.append(
            {
                "trial": t.number,
                "state": t.state.name.lower(),
                "wrmsse": t.value,
                **{k: v for k, v in t.user_attrs.items() if k.startswith("wrmsse_")},
                "seconds": t.user_attrs.get("seconds"),
                **t.params,
            }
        )
    return pd.DataFrame(rows).sort_values("wrmsse", na_position="last").reset_index(drop=True)


def write_tuned_config(
    path: Path, base: LightGBMConfig, best: dict[str, Any], note: str
) -> LightGBMConfig:
    """Write ``configs/lightgbm_tuned.yaml`` (commit it): the full tuned LightGBM section."""
    tuned = base.model_copy(update=best)
    body = {"models": {"lightgbm": tuned.model_dump(mode="json")}}
    header = (
        "# Written by `make tune` (Phase 6b). Do not edit by hand; rerun `make tune` instead.\n"
        f"# {note}\n"
        "# Reproduce the tuned run: make lightgbm-tuned\n"
    )
    path.write_text(header + yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return tuned


def write_tuning_report(
    table: pd.DataFrame,
    name: str,
    best_value: float,
    dataset: str,
    tag: str,
    tuning: TuningConfig,
    reports_dir: Path,
) -> Path:
    """Write ``reports/tuning_lightgbm_<dataset>_<tag>.md|csv``. Numbers only."""
    untuned = table.loc[table["trial"] == 0, "wrmsse"]
    if len(untuned) and pd.notna(untuned.iloc[0]):
        start = f"- trial 0 (untuned settings): mean WRMSSE {untuned.iloc[0]:.4f}"
    else:
        start = "- trial 0 (untuned settings): not finished"
    lines = [
        f"# LightGBM tuning: {dataset} ({tag})",
        "",
        f"- study: `{name}` (storage `{tuning.storage}`)",
        f"- trials scored on: {', '.join(tuning.tune_windows)} (held out: the other validation "
        "windows; test window never used)",
        f"- finished trials: {len(table)} ({int((table['state'] == 'pruned').sum())} pruned)",
        start,
        f"- best: mean WRMSSE {best_value:.4f}",
        "",
        "## Trials, best first",
        "",
        *_md_table(table.set_index("trial"), "trial"),
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"tuning_lightgbm_{dataset}_{tag}"
    table.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return stem.with_suffix(".md")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make tune``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=["m5", "electricity"], default="m5")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--features-config", default="configs/features.yaml")
    parser.add_argument("--tuned-config", default="configs/lightgbm_tuned.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--search-only", action="store_true", help="skip the final tuned run")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    cfg = load_backtest_config(args.backtest_config)
    models = load_models_config(args.models_config)
    base, tuning = models.lightgbm, models.lightgbm_tuning
    feat_cfg = load_features_config(args.features_config)
    data_cfg = load_data_config(args.data_config)
    if args.subset:
        data_cfg = data_cfg.model_copy(
            update={"subset": data_cfg.subset.model_copy(update={"mode": args.subset})}
        )
    raw_cfg = deep_merge(
        deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config)),
        deep_merge(load_yaml(args.models_config), load_yaml(args.features_config)),
    )
    raw_cfg = deep_merge(raw_cfg, {"data": {"subset": data_cfg.subset.model_dump(mode="json")}})

    dataset = args.dataset
    folder, sales, series, calendar = lgbm_backtest.load_inputs(
        args.processed_dir, dataset, data_cfg
    )
    tag = folder.name
    name = study_name(dataset, tag, tuning, raw_cfg)

    t0 = time.perf_counter()
    windows = prepare_windows(sales, series, calendar, cfg, feat_cfg, dataset, tuning.tune_windows)
    print(
        f"features for {[w.name for w in windows]} built in {time.perf_counter() - t0:.0f}s",
        flush=True,
    )

    import optuna

    study = run_study(make_objective(windows, base, optuna.TrialPruned), name, tuning, base)
    table = trials_table(study)
    best = study.best_trial
    report = write_tuning_report(
        table, name, best.value, dataset, tag, tuning, Path(args.reports_dir)
    )
    note = (
        f"study {name}, best trial {best.number}: mean WRMSSE {best.value:.4f} on "
        f"{', '.join(tuning.tune_windows)}"
    )
    tuned_path = Path(args.tuned_config)
    tuned = write_tuned_config(tuned_path, base, best.params, note)
    print(f"wrote {report} and {tuned_path} ({note})", flush=True)

    if not args.no_track:
        import mlflow

        from forecast_lab.tracking import tracked_run

        project = load_project_config(args.base_config)
        tags = {
            "stage": "tuning",
            "phase": "6b",
            "model": "lightgbm",
            "dataset": dataset,
            "subset": tag,
            "study": name,
        }
        with tracked_run(
            f"tune-lightgbm-{dataset}", project.tracking, raw_cfg, dataset_version(folder), tags
        ):
            mlflow.log_params({f"tuning.{k}": str(v) for k, v in tuning.model_dump().items()})
            mlflow.log_params({f"best.{k}": v for k, v in best.params.items()})
            mlflow.log_metric("best_wrmsse_tune_windows", best.value)
            for row in table.itertuples():
                if pd.notna(row.wrmsse):
                    mlflow.log_metric("trial_wrmsse", float(row.wrmsse), step=int(row.trial))
            mlflow.log_metric("n_trials_finished", float(len(table)))
            mlflow.log_artifact(str(report))
            mlflow.log_artifact(str(report.with_suffix(".csv")))
            mlflow.log_artifact(str(tuned_path))

    if args.search_only:
        return
    del windows  # free the tuning features before the final run builds its own
    held_out = sorted({w.name for w in validation_windows(sales, cfg)} - set(tuning.tune_windows))
    print(f"final run: {TUNED_NAME} on all validation windows (held out: {held_out})", flush=True)
    final = [
        "--dataset",
        dataset,
        "--models-config",
        str(tuned_path),
        "--model-name",
        TUNED_NAME,
        "--base-config",
        args.base_config,
        "--data-config",
        args.data_config,
        "--backtest-config",
        args.backtest_config,
        "--features-config",
        args.features_config,
        "--processed-dir",
        args.processed_dir,
        "--reports-dir",
        args.reports_dir,
    ]
    if args.subset:
        final += ["--subset", args.subset]
    if args.no_track:
        final.append("--no-track")
    print(f"tuned settings: {tuned.model_dump(include=set(SPACE_KEYS))}", flush=True)
    lgbm_backtest.main(final)


if __name__ == "__main__":
    main()
