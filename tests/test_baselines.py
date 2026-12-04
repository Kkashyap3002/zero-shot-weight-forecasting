"""Phase 5 tests: every baseline on tiny series whose forecasts can be worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import BacktestConfig, BaselinesConfig, load_models_config
from forecast_lab.models.baselines import (
    ALL_BASELINES,
    History,
    croston_sba,
    empirical_quantiles,
    forecast_baseline,
    moving_average,
    naive,
    seasonal_mean,
    seasonal_naive,
    ses,
    ses_levels,
    tsb,
)
from forecast_lab.pipeline.backtest import class_table, run_baselines, validation_windows

CFG = BaselinesConfig()


def _long(values: dict[str, list[float]], start: str = "2016-01-01") -> pd.DataFrame:
    frames = [
        pd.DataFrame({"unique_id": uid, "ds": pd.date_range(start, periods=len(ys)), "y": ys})
        for uid, ys in values.items()
    ]
    return pd.concat(frames, ignore_index=True)


def _hist(values: dict[str, list[float]], start: str = "2016-01-01") -> History:
    return History.from_long(_long(values, start))


# ---------------------------------------------------------------- History


def test_history_matrix_marks_days_before_launch_as_missing():
    df = pd.concat([_long({"a": [1.0, 2.0, 3.0]}), _long({"b": [5.0]}, start="2016-01-03")])
    h = History.from_long(df)
    assert list(h.ids) == ["a", "b"]
    assert h.last_date == pd.Timestamp("2016-01-03")
    np.testing.assert_array_equal(h.matrix[0], [1.0, 2.0, 3.0])
    assert np.isnan(h.matrix[1, :2]).all() and h.matrix[1, 2] == 5.0


def test_forecast_frame_dates_start_the_day_after_the_origin():
    h = _hist({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    frame = naive(h, 3, CFG).to_frame(h)
    assert len(frame) == 6
    assert frame["ds"].min() == pd.Timestamp("2016-01-03")
    assert frame["ds"].max() == pd.Timestamp("2016-01-05")
    assert frame.loc[frame["unique_id"] == "b", "y_hat"].tolist() == [4.0] * 3


# ---------------------------------------------------------------- point baselines


def test_naive_and_moving_average():
    h = _hist({"a": [1.0, 2.0, 3.0, 6.0]})
    assert naive(h, 2, CFG).point.tolist() == [[6.0, 6.0]]
    cfg = CFG.model_copy(update={"moving_average_window": 2})
    assert moving_average(h, 2, cfg).point.tolist() == [[4.5, 4.5]]


def test_seasonal_naive_repeats_last_week_on_the_right_weekday():
    # 14 days starting Friday 2016-01-01; values = day number, so the forecast is readable.
    h = _hist({"a": [float(i) for i in range(1, 15)]})
    point = seasonal_naive(h, 9, CFG).point[0]
    # Day 15 is the same weekday as day 8, day 21 as day 14, day 22 wraps back to day 8.
    assert point.tolist() == [8, 9, 10, 11, 12, 13, 14, 8, 9]


def test_seasonal_naive_falls_back_to_last_value_with_short_history():
    h = _hist({"a": [2.0, 5.0]})
    assert seasonal_naive(h, 3, CFG).point.tolist() == [[5.0, 5.0, 5.0]]


def test_seasonal_mean_averages_the_same_weekday():
    weeks = [[1.0] * 7, [3.0] * 7]
    h = _hist({"a": weeks[0] + weeks[1]})
    cfg = CFG.model_copy(update={"seasonal_mean_weeks": 2})
    assert seasonal_mean(h, 7, cfg).point.tolist() == [[2.0] * 7]


def test_ses_levels_by_hand():
    # alpha 0.5 on [4, 2, 6]: level 4 -> 4 + 0.5*(2-4) = 3 -> 3 + 0.5*(6-3) = 4.5
    # one-step errors: -2 and 3 -> SSE 13
    level, sse = ses_levels(np.array([[4.0, 2.0, 6.0]]), (0.5,))
    assert level[0, 0] == pytest.approx(4.5)
    assert sse[0, 0] == pytest.approx(13.0)


def test_ses_picks_the_best_alpha_per_series():
    h = _hist({"step": [0.0] * 20 + [10.0] * 20, "flat": [3.0] * 40})
    cfg = CFG.model_copy(update={"ses_alphas": (0.05, 0.9)})
    flat, step = ses(h, 1, cfg).point[:, 0]  # rows are in sorted id order
    assert step > 9.9  # the level shift is followed only with the large alpha
    assert flat == pytest.approx(3.0)


def test_croston_sba_by_hand():
    # [0, 4, 0, 0, 2], alpha 0.1: first sale on day 2 -> z=4, gap p=2.
    # Next sale 3 days later: z = 4 + 0.1*(2-4) = 3.8, p = 2 + 0.1*(3-2) = 2.1.
    # SBA forecast = (1 - 0.05) * 3.8 / 2.1
    h = _hist({"a": [0.0, 4.0, 0.0, 0.0, 2.0], "never": [0.0] * 5})
    point = croston_sba(h, 2, CFG).point
    assert point[0].tolist() == pytest.approx([0.95 * 3.8 / 2.1] * 2)
    assert point[1].tolist() == [0.0, 0.0]


def test_tsb_by_hand():
    # chance d: 0 -> 0.1 -> 0.09 -> 0.081 -> 0.081 + 0.1*(1-0.081) = 0.1729
    # size z: 4 -> 4 + 0.1*(2-4) = 3.8 ; forecast = 0.1729 * 3.8
    h = _hist({"a": [0.0, 4.0, 0.0, 0.0, 2.0]})
    assert tsb(h, 1, CFG).point[0, 0] == pytest.approx(0.1729 * 3.8)


def test_tsb_decays_but_croston_does_not_after_sales_stop():
    h = _hist({"a": [3.0] * 10 + [0.0] * 30})
    assert croston_sba(h, 1, CFG).point[0, 0] == pytest.approx(0.95 * 3.0)
    assert tsb(h, 1, CFG).point[0, 0] < 0.2


# ---------------------------------------------------------------- probabilistic baseline


def test_empirical_quantiles_match_numpy_and_are_ordered():
    qs = (0.025, 0.5, 0.975)
    ys = [float(v) for v in range(10)]
    h = _hist({"a": ys})
    cfg = CFG.model_copy(update={"empirical_window": 10})
    fc = empirical_quantiles(h, 3, cfg, qs)
    for q in qs:
        assert fc.quantiles[q][0, 0] == pytest.approx(np.quantile(ys, q))
    assert fc.point[0, 0] == pytest.approx(4.5)
    frame = fc.to_frame(h)
    assert (frame["q0.025"] <= frame["q0.5"]).all() and (frame["q0.5"] <= frame["q0.975"]).all()


# ---------------------------------------------------------------- all baselines


@pytest.mark.parametrize("name", ALL_BASELINES)
def test_every_baseline_is_complete_and_non_negative(name):
    rng = np.random.default_rng(0)
    h = History.from_long(
        pd.concat(
            [
                _long({"busy": rng.poisson(5, 60).astype(float).tolist()}),
                _long({"rare": rng.binomial(1, 0.1, 60).astype(float).tolist()}),
                _long({"new": [1.0, 0.0]}, start="2016-02-28"),  # 2 days of history
            ]
        )
    )
    fc = forecast_baseline(name, h, 28, CFG, BacktestConfig().quantiles)
    assert fc.point.shape == (3, 28)
    assert np.isfinite(fc.point).all() and (fc.point >= 0).all()


def test_unknown_baseline_is_rejected():
    with pytest.raises(ValueError, match="unknown baseline"):
        forecast_baseline("prophet", _hist({"a": [1.0]}), 1, CFG, (0.5,))


def test_models_config_file_matches_defaults():
    assert load_models_config("configs/models.yaml").baselines == BaselinesConfig()


# ---------------------------------------------------------------- MLflow metric names


def test_metric_names_are_valid_for_mlflow():
    # MLflow allows only letters, digits, _ - . : / and spaces in metric names.
    import re

    from forecast_lab.evaluation.metrics import WindowScorer
    from forecast_lab.evaluation.splits import make_windows, split

    df = _long({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "b": [0.0, 1.0, 0.0, 2.0, 0.0, 1.0]})
    df = df.assign(state_id="CA", cat_id=df["unique_id"].map({"a": "FOODS", "b": "HOBBIES"}))
    levels = {"electricity": ((), ("state_id", "cat_id"), ("unique_id",))}
    cfg = BacktestConfig(horizon=2, levels=levels)
    w = make_windows(df["ds"].max(), horizon=2, n_val_windows=0, step=2)[0]
    train, actual = split(df, w)
    scorer = WindowScorer(train, actual, cfg, "electricity")
    metrics = scorer.score(actual[["unique_id", "ds"]].assign(y_hat=1.0))
    assert "rmsse_state_id__cat_id" in metrics
    assert [k for k in metrics if not re.fullmatch(r"[A-Za-z0-9_\-. :/]+", k)] == []


# ---------------------------------------------------------------- runner


def test_runner_scores_validation_windows_only_and_never_the_test_window():
    rng = np.random.default_rng(1)
    days = 7 * 20
    sales = _long(
        {
            "a": rng.poisson(4, days).astype(float).tolist(),
            "b": rng.binomial(2, 0.3, days).astype(float).tolist(),
        },
        start="2015-11-01",
    )
    cfg = BacktestConfig(horizon=7, n_val_windows=2, step=7, quantiles=(0.1, 0.5, 0.9))
    windows = validation_windows(sales, cfg)
    assert [w.name for w in windows] == ["val_2", "val_1"]
    test_start = sales["ds"].max() - pd.Timedelta(days=6)

    results = run_baselines(sales, cfg, CFG, "electricity", log=False)
    assert set(results) == set(ALL_BASELINES)
    for res in results.values():
        assert set(res.by_window) == {"val_2", "val_1"}
        for frame in res.forecasts.values():
            assert frame["ds"].max() < test_start  # the locked test window is never forecast
        assert np.isfinite(res.mean_metrics()["wrmsse"])
    assert "wspl" in results["empirical_quantiles"].mean_metrics()
    assert "wspl" not in results["naive"].mean_metrics()

    series = pd.DataFrame({"unique_id": ["a", "b"], "demand_class": ["smooth", "lumpy"]})
    table = class_table(results, series)
    assert list(table.columns) == ["lumpy (n=1)", "smooth (n=1)"]
