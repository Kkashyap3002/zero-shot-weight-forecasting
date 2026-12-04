"""Phase 6b tests: error by forecast week, and the Optuna tuning around LightGBM.

The tuning logic is tested with a hand-made trial object, so it runs without Optuna. One test
runs the real Optuna study (create, resume, trial 0 = untuned settings) where it is installed.
"""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import (
    BacktestConfig,
    FeaturesConfig,
    LightGBMConfig,
    TuningConfig,
    load_models_config,
)
from forecast_lab.evaluation.metrics import WindowScorer
from forecast_lab.evaluation.splits import make_windows, split
from forecast_lab.pipeline.horizon import horizon_scores, week_days, week_table, write_report
from forecast_lab.pipeline.tune_lgbm import (
    SPACE_KEYS,
    make_objective,
    prepare_windows,
    start_params,
    study_name,
    suggest_config,
    trials_table,
    write_tuned_config,
    write_tuning_report,
)

WEEK = np.array([5.0, 2.0, 0.0, 8.0, 3.0, 11.0, 1.0])
DAYS = 330
CFG = BacktestConfig(horizon=28, n_val_windows=3, step=28, exclude_mmdd={})
FEAT = FeaturesConfig(lags=(28, 35), rolling_windows=(7, 28), train_days=120, use_yoy=False)


def _sales(periodic: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds = pd.date_range("2015-06-01", periods=DAYS)
    rng = np.random.default_rng(0)
    frames = []
    for i in range(3):
        base = np.tile(WEEK, DAYS // 7 + 1)[:DAYS] * (i + 1)
        y = base if periodic else rng.poisson(base + 1).astype(float)
        frames.append(pd.DataFrame({"unique_id": f"s{i}", "ds": ds, "y": y}))
    series = pd.DataFrame({"unique_id": ["s0", "s1", "s2"], "demand_class": "smooth"})
    return pd.concat(frames, ignore_index=True), series


class FakeTrial:
    """Stands in for ``optuna.trial.Trial``: returns fixed values and records every call."""

    def __init__(self, values=None, prune_after=None, number=0):
        self.values = values or {}
        self.ranges = {}
        self.attrs = {}
        self.reports = []
        self.prune_after = prune_after
        self.number = number

    def suggest_float(self, name, low, high, *, step=None, log=False):
        self.ranges[name] = (low, high)
        return self.values.get(name, low)

    def suggest_int(self, name, low, high, *, step=1, log=False):
        self.ranges[name] = (low, high)
        return self.values.get(name, low)

    def set_user_attr(self, key, value):
        self.attrs[key] = value

    def report(self, value, step):
        self.reports.append((step, value))

    def should_prune(self):
        return self.prune_after is not None and len(self.reports) >= self.prune_after


class Lag28:
    def __init__(self, columns):
        self.columns = list(columns)

    def predict(self, x, raw_score=False):
        return x["lag_28"].to_numpy(dtype="float64")


def lag28_trainer(x, y, cfg):
    return Lag28(x.columns)


class PrunedError(Exception):
    pass


# ---------------------------------------------------------------- search space


def test_search_space_contains_the_untuned_settings():
    base = load_models_config("configs/models.yaml").lightgbm
    trial = FakeTrial(values=start_params(base))
    cfg = suggest_config(trial, base)
    assert set(trial.ranges) == set(SPACE_KEYS)
    for key in SPACE_KEYS:
        low, high = trial.ranges[key]
        assert low <= getattr(base, key) <= high, key
    assert cfg == base  # trial 0 reproduces the untuned settings exactly
    assert cfg.num_threads == 4  # physical cores (D-038)


def test_suggested_values_reach_the_config():
    trial = FakeTrial(values={"num_leaves": 200, "learning_rate": 0.1})
    cfg = suggest_config(trial, LightGBMConfig())
    assert cfg.num_leaves == 200 and cfg.learning_rate == 0.1
    assert cfg.min_data_in_leaf == 20  # FakeTrial returns the low end otherwise


# ---------------------------------------------------------------- windows and objective


def test_prepare_windows_uses_validation_windows_and_keeps_one_out():
    sales, series = _sales()
    windows = prepare_windows(sales, series, None, CFG, FEAT, "electricity", ("val_3", "val_2"))
    assert [w.name for w in windows] == ["val_3", "val_2"]
    with pytest.raises(ValueError, match="not validation windows"):
        prepare_windows(sales, series, None, CFG, FEAT, "electricity", ("test",))
    with pytest.raises(ValueError, match="held-out"):
        prepare_windows(sales, series, None, CFG, FEAT, "electricity", ("val_3", "val_2", "val_1"))


def test_objective_averages_the_tuning_windows_and_reports_each():
    sales, series = _sales()  # weekly data: lag 28 is a perfect forecast
    windows = prepare_windows(sales, series, None, CFG, FEAT, "electricity", ("val_3", "val_2"))
    objective = make_objective(windows, LightGBMConfig(), PrunedError, trainer=lag28_trainer)
    trial = FakeTrial()
    assert objective(trial) == pytest.approx(0.0, abs=1e-6)  # square root of rounding noise
    assert [step for step, _ in trial.reports] == [0, 1]
    assert {"wrmsse_val_3", "wrmsse_val_2", "seconds"} <= set(trial.attrs)


def test_objective_stops_a_pruned_trial_after_the_first_window():
    sales, series = _sales(periodic=False)
    windows = prepare_windows(sales, series, None, CFG, FEAT, "electricity", ("val_3", "val_2"))
    calls = []

    def counting(x, y, cfg):
        calls.append(len(x))
        return Lag28(x.columns)

    objective = make_objective(windows, LightGBMConfig(), PrunedError, trainer=counting)
    trial = FakeTrial(prune_after=1)
    with pytest.raises(PrunedError):
        objective(trial)
    assert len(calls) == 1 and "wrmsse_val_2" not in trial.attrs


def test_study_name_tracks_what_the_trials_depend_on():
    raw = {"features": {"lags": [28]}, "models": {"lightgbm": {"seed": 42}}, "backtest": {}}
    base = study_name("m5", "s", TuningConfig(), raw)
    assert base == study_name("m5", "s", TuningConfig(n_trials=50), raw)  # budget: same study
    assert base != study_name("m5", "s", TuningConfig(), {**raw, "features": {"lags": [35]}})
    assert base != study_name("m5", "s", TuningConfig(tune_windows=("val_3",)), raw)
    assert base.startswith("lgbm-m5-s-")


# ---------------------------------------------------------------- outputs


def test_tuned_config_file_round_trips(tmp_path):
    base = load_models_config("configs/models.yaml").lightgbm
    best = {"num_leaves": 127, "learning_rate": 0.031, "num_boost_round": 500}
    path = tmp_path / "lightgbm_tuned.yaml"
    tuned = write_tuned_config(path, base, best, "note")
    loaded = load_models_config(path).lightgbm
    assert loaded == tuned
    assert (loaded.num_leaves, loaded.num_boost_round) == (127, 500)
    assert loaded.num_threads == base.num_threads and loaded.seed == base.seed
    assert path.read_text().startswith("# Written by `make tune`")


class _State:
    def __init__(self, name):
        self.name = name


class _Frozen:
    def __init__(self, number, state, value, attrs, params):
        self.number, self.state, self.value = number, _State(state), value
        self.user_attrs, self.params = attrs, params


class _Study:
    def __init__(self, trials):
        self._trials = trials

    def get_trials(self, deepcopy=True, states=None):
        return self._trials


def test_trials_table_and_report(tmp_path):
    study = _Study(
        [
            _Frozen(0, "COMPLETE", 0.80, {"wrmsse_val_3": 0.8, "seconds": 200}, {"num_leaves": 63}),
            _Frozen(1, "PRUNED", None, {"wrmsse_val_3": 1.2, "seconds": 90}, {"num_leaves": 15}),
            _Frozen(2, "COMPLETE", 0.70, {"wrmsse_val_3": 0.7}, {"num_leaves": 255}),
            _Frozen(3, "FAIL", None, {}, {"num_leaves": 31}),
        ]
    )
    table = trials_table(study)
    assert table["trial"].tolist() == [2, 0, 1]  # best first, pruned last, failed dropped
    md = write_tuning_report(table, "lgbm-x", 0.70, "m5", "t", TuningConfig(), tmp_path)
    text = md.read_text()
    assert "1 pruned" in text and "0.8000" in text and "val_3, val_2" in text
    assert (tmp_path / "tuning_lightgbm_m5_t.csv").is_file()


# ---------------------------------------------------------------- error by forecast week


def test_week_days_split_the_horizon():
    w = make_windows("2016-05-22", horizon=28, n_val_windows=0, step=28)[0]
    weeks = week_days(w, 28)
    assert list(weeks) == [1, 2, 3, 4] and all(len(d) == 7 for d in weeks.values())
    assert weeks[1][0] == w.test_start and weeks[4][-1] == w.test_end


def test_restricted_scorer_shares_scales_with_the_full_window():
    sales, _ = _sales(periodic=False)
    w = make_windows(sales["ds"].max(), horizon=28, n_val_windows=0, step=28)[0]
    train, actual = split(sales, w)
    scorer = WindowScorer(train, actual, CFG, "electricity")
    fc = actual[["unique_id", "ds"]].assign(y_hat=3.0)
    week1 = week_days(w, 28)[1]
    part = scorer.restricted(week1).score(fc.loc[fc["ds"].isin(week1)])
    assert part["scored_rows"] == 3 * 7
    assert scorer.stats is scorer.restricted(week1).stats
    assert len(scorer.actual) == 3 * 28  # the original scorer is untouched


def test_horizon_scores_find_the_week_a_forecast_gets_wrong(tmp_path):
    sales, _ = _sales()
    windows = make_windows(sales["ds"].max(), 28, 3, 28)[:-1]
    perfect, late_bad = {}, {}
    for w in windows:
        actual = sales.loc[sales["ds"].between(w.test_start, w.test_end)]
        perfect[w.name] = actual.rename(columns={"y": "y_hat"})
        bad = actual.rename(columns={"y": "y_hat"}).copy()
        bad.loc[bad["ds"] >= w.test_start + pd.Timedelta(days=14), "y_hat"] += 10.0  # weeks 3-4
        late_bad[w.name] = bad
    scores = horizon_scores(sales, {"perfect": perfect, "late_bad": late_bad}, CFG, "electricity")
    assert len(scores) == 2 * 3 * 4
    table = week_table(scores, "wrmsse")
    assert (table.loc["perfect"] == 0).all()
    late = table.loc["late_bad"]
    assert (late.iloc[:2] == 0).all() and (late.iloc[2:] > 0).all()
    md = write_report(scores, "electricity", "t", {"dataset_version": "x"}, tmp_path)
    assert "week 1 (days 1-7)" in md.read_text()
    assert (tmp_path / "horizon_electricity_t.csv").is_file()


# ---------------------------------------------------------------- real Optuna


def test_real_optuna_study_starts_from_the_untuned_settings_and_resumes(tmp_path):
    pytest.importorskip("optuna")
    import optuna

    from forecast_lab.pipeline.tune_lgbm import run_study

    base = LightGBMConfig()
    tuning = TuningConfig(
        n_trials=4,
        n_startup_trials=2,
        prune_after_trials=2,
        storage=f"sqlite:///{tmp_path / 'optuna.db'}",
    )

    def objective(trial):
        cfg = suggest_config(trial, base)
        return (np.log(cfg.learning_rate) - np.log(0.05)) ** 2 + cfg.num_leaves / 1000

    study = run_study(objective, "unit", tuning, base)
    finished = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    assert len(finished) == 4
    assert finished[0].params == start_params(base)  # trial 0 = untuned settings
    again = run_study(objective, "unit", tuning.model_copy(update={"n_trials": 6}), base)
    assert len(again.get_trials(states=(optuna.trial.TrialState.COMPLETE,))) == 6  # resumed
    assert again.get_trials()[0].params == start_params(base)  # not re-queued
