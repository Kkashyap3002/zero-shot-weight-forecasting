"""Phase 6a tests: the runner and the LightGBM wrapper.

Most tests use a hand-made "booster" that returns the lag-28 feature, so they run without
LightGBM and have exact answers: on data that repeats weekly, "same weekday 28 days ago" is a
perfect forecast, so every error must be zero. Tests marked with ``importorskip`` run the real
LightGBM and are skipped where it is not installed.
"""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import BacktestConfig, FeaturesConfig, LightGBMConfig, load_models_config
from forecast_lab.models import lightgbm_model
from forecast_lab.pipeline.backtest import ModelResult
from forecast_lab.pipeline.lgbm_backtest import (
    comparison_tables,
    run_lightgbm,
    validation_windows,
    write_report,
)

START = "2015-06-01"
DAYS = 330
WEEK = np.array([5.0, 2.0, 0.0, 8.0, 3.0, 11.0, 1.0])  # a fixed weekly pattern


class Lag28Booster:
    """Pretends to be a trained model: predicts the same weekday four weeks earlier."""

    def __init__(self, columns):
        self.columns = list(columns)

    def predict(self, x, raw_score=False):
        return x["lag_28"].to_numpy(dtype="float64")

    def feature_importance(self, importance_type="split"):
        return np.eye(len(self.columns))[0]  # all the gain on the first column

    def feature_name(self):
        return self.columns


def lag28_trainer(x, y, cfg):
    assert len(x) == len(y) and np.isfinite(y).all() and (y >= 0).all()
    return Lag28Booster(x.columns)


def _m5_like(periodic: bool = True):
    """Four item x store series with M5-style hierarchy, prices, SNAP and an event."""
    ds = pd.date_range(START, periods=DAYS)
    rng = np.random.default_rng(0)
    rows, meta = [], []
    for item, dept, cat in (("F_1", "FOODS_1", "FOODS"), ("H_1", "HOBBIES_1", "HOBBIES")):
        for store, state in (("CA_1", "CA"), ("TX_1", "TX")):
            uid = f"{item}_{store}"
            base = np.tile(WEEK, DAYS // 7 + 1)[:DAYS] * (1 + (uid[0] == "H"))
            y = base if periodic else rng.poisson(base + 1).astype(float)
            rows.append(
                pd.DataFrame(
                    {
                        "unique_id": uid,
                        "item_id": item,
                        "dept_id": dept,
                        "cat_id": cat,
                        "store_id": store,
                        "state_id": state,
                        "ds": ds,
                        "y": y,
                        "sell_price": 2.5,
                    }
                )
            )
            meta.append(
                {
                    "unique_id": uid,
                    "item_id": item,
                    "dept_id": dept,
                    "cat_id": cat,
                    "store_id": store,
                    "state_id": state,
                    "demand_class": "smooth",
                }
            )
    calendar = pd.DataFrame(
        {
            "ds": pd.date_range(START, periods=DAYS + 40),
            "snap_CA": rng.integers(0, 2, DAYS + 40),
            "snap_TX": rng.integers(0, 2, DAYS + 40),
            "snap_WI": 0,
            "event_name_1": [None] * (DAYS + 39) + ["Cinco"],
            "event_type_1": [None] * (DAYS + 39) + ["Cultural"],
            "event_name_2": None,
            "event_type_2": None,
        }
    )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(meta), calendar


def _electricity_like():
    ds = pd.date_range(START, periods=DAYS)
    rows = []
    weekly = np.tile(WEEK + 1, DAYS // 7 + 1)[:DAYS]
    for i, level in enumerate((10.0, 1000.0, 1e6)):
        rows.append(pd.DataFrame({"unique_id": f"MT_{i}", "ds": ds, "y": weekly * level}))
    series = pd.DataFrame({"unique_id": [f"MT_{i}" for i in range(3)], "demand_class": "smooth"})
    return pd.concat(rows, ignore_index=True), series


CFG = BacktestConfig(horizon=28, n_val_windows=3, step=28, exclude_mmdd={})
FEAT = FeaturesConfig(lags=(28, 35), rolling_windows=(7, 28), train_days=120, use_yoy=False)
LGB = LightGBMConfig(num_boost_round=20)


# ---------------------------------------------------------------- runner, no LightGBM needed


def test_perfect_periodic_data_gives_zero_error_on_m5_like_data():
    sales, series, calendar = _m5_like()
    result, imp = run_lightgbm(sales, series, calendar, CFG, FEAT, LGB, "m5", False, lag28_trainer)
    assert list(result.by_window) == ["val_3", "val_2", "val_1"]
    for metrics in result.by_window.values():
        assert metrics["wrmsse"] == pytest.approx(0.0, abs=1e-9)
        assert metrics["mae"] == pytest.approx(0.0, abs=1e-9)
        assert metrics["scored_rows"] == 4 * 28
        assert metrics["n_train_rows"] > 0
    assert imp["val_1"].index[0] == "lag_28"  # importance is passed through


def test_scaled_mode_returns_forecasts_in_original_units():
    sales, series = _electricity_like()  # clients differ by a factor of 100,000
    feat = FEAT.model_copy(update={"scale_by_level": {"electricity": True}})
    result, _ = run_lightgbm(
        sales, series, None, CFG, feat, LGB, "electricity", False, lag28_trainer
    )
    for metrics in result.by_window.values():
        assert metrics["wrmsse"] == pytest.approx(0.0, abs=1e-6)
    frame = result.forecasts["val_1"]
    actual = sales.merge(frame, on=["unique_id", "ds"])
    np.testing.assert_allclose(actual["y_hat"], actual["y"], rtol=1e-4)


def test_only_validation_windows_are_run_and_the_test_window_is_never_forecast():
    sales, series, calendar = _m5_like()
    test_start = sales["ds"].max() - pd.Timedelta(days=27)
    assert [w.name for w in validation_windows(sales, CFG)] == ["val_3", "val_2", "val_1"]
    result, _ = run_lightgbm(sales, series, calendar, CFG, FEAT, LGB, "m5", False, lag28_trainer)
    for frame in result.forecasts.values():
        assert frame["ds"].max() < test_start


def test_training_never_sees_days_after_the_origin():
    sales, series, calendar = _m5_like()
    seen = {}

    def spy(x, y, cfg):
        seen.setdefault("rows", []).append(len(x))
        return Lag28Booster(x.columns)

    # Poison every day from the test window onward: results must not change.
    test_start = sales["ds"].max() - pd.Timedelta(days=27)
    poisoned = sales.assign(y=np.where(sales["ds"] >= test_start, 9999.0, sales["y"]))
    a, _ = run_lightgbm(sales, series, calendar, CFG, FEAT, LGB, "m5", False, spy)
    b, _ = run_lightgbm(poisoned, series, calendar, CFG, FEAT, LGB, "m5", False, spy)
    for w in a.forecasts:
        pd.testing.assert_frame_equal(a.forecasts[w], b.forecasts[w])


def test_late_launching_series_is_not_scored_and_does_not_break_the_run():
    sales, series, calendar = _m5_like()
    late = sales["ds"].max() - pd.Timedelta(days=10)
    sales = sales.loc[~((sales["unique_id"] == "H_1_TX_1") & (sales["ds"] < late))]
    result, _ = run_lightgbm(sales, series, calendar, CFG, FEAT, LGB, "m5", False, lag28_trainer)
    assert all(m["scored_rows"] == 3 * 28 for m in result.by_window.values())


# ---------------------------------------------------------------- report


def test_report_puts_lightgbm_next_to_the_baselines(tmp_path):
    sales, series, calendar = _m5_like(periodic=False)
    result, imp = run_lightgbm(sales, series, calendar, CFG, FEAT, LGB, "m5", False, lag28_trainer)
    own = result.mean_metrics()
    fake = {
        "models": {
            "seasonal_mean": {
                "mean": {**own, "wrmsse": 0.9, "rmsse_total": 0.5, "rmsse_unique_id": 1.2},
                "by_window": {w: {"wrmsse": 0.9} for w in result.by_window},
            },
            "tsb": {
                "mean": {**own, "wrmsse": 1.1, "rmsse_total": 1.3, "rmsse_unique_id": 0.8},
                "by_window": {w: {"wrmsse": 1.1} for w in result.by_window},
            },
        }
    }
    head, levels = comparison_tables(result, fake)
    assert set(head.index) == {"lightgbm", "seasonal_mean", "tsb"}
    assert head["WRMSSE (mean)"].is_monotonic_increasing
    # LightGBM, the best baseline overall, and the best baseline at the total / item levels
    assert {"lightgbm", "seasonal_mean", "tsb"} <= set(levels.index)
    md = write_report(result, imp, series, fake, "m5", "test", {"dataset_version": "x"}, tmp_path)
    text = md.read_text()
    assert "Against the baselines" in text and "lag_28" in text and "seasonal_mean" in text
    assert (tmp_path / "lightgbm_m5_test.json").is_file()
    no_base, _ = comparison_tables(result, None)
    assert list(no_base.index) == ["lightgbm"]


# ---------------------------------------------------------------- config


def test_lightgbm_config_file_and_params():
    cfg = load_models_config("configs/models.yaml").lightgbm
    params = cfg.params()
    assert params["objective"] == "tweedie" and params["tweedie_variance_power"] == 1.2
    assert params["deterministic"] and params["force_row_wise"]
    assert "num_iterations" not in params  # rounds are passed to lightgbm.train separately
    assert "tweedie_variance_power" not in LightGBMConfig(objective="poisson").params()
    with pytest.raises(ValueError):
        LightGBMConfig(tweedie_variance_power=2.0)


def test_model_result_defaults():
    assert ModelResult("x").seconds == 0.0


# ---------------------------------------------------------------- real LightGBM


def test_real_lightgbm_trains_predicts_and_is_deterministic():
    pytest.importorskip("lightgbm")
    sales, series, calendar = _m5_like(periodic=False)
    cfg = LightGBMConfig(num_boost_round=15, num_leaves=7, min_data_in_leaf=5, num_threads=1)
    runs = []
    for _ in range(2):
        result, imp = run_lightgbm(sales, series, calendar, CFG, FEAT, cfg, "m5", False)
        runs.append((result, imp))
    (r1, i1), (r2, _) = runs
    for w in r1.forecasts:  # same data and params -> identical forecasts
        pd.testing.assert_frame_equal(r1.forecasts[w], r2.forecasts[w])
        assert (r1.forecasts[w]["y_hat"] >= 0).all() and r1.forecasts[w]["y_hat"].notna().all()
    assert i1["val_1"].sum() == pytest.approx(1.0)
    assert np.isfinite(r1.mean_metrics()["wrmsse"])


def test_real_lightgbm_learns_a_weekly_pattern_with_the_weekday_feature():
    pytest.importorskip("lightgbm")
    noise = np.random.default_rng(0).random(1400)
    x = pd.DataFrame({"dow": np.tile(np.arange(7.0), 200), "noise": noise})
    y = np.tile(WEEK, 200)
    cfg = LightGBMConfig(num_boost_round=200, learning_rate=0.1, num_leaves=15, min_data_in_leaf=5)
    booster = lightgbm_model.train_booster(x, y, cfg)
    pred = lightgbm_model.predict(booster, x.iloc[:7], cfg)
    np.testing.assert_allclose(pred, WEEK, atol=0.6)
    assert lightgbm_model.importance(booster).index[0] == "dow"


def test_negative_targets_are_rejected_for_tweedie():
    pytest.importorskip("lightgbm")
    with pytest.raises(ValueError, match="non-negative"):
        lightgbm_model.train_booster(
            pd.DataFrame({"a": [1.0, 2.0]}), np.array([1.0, -1.0]), LightGBMConfig()
        )
