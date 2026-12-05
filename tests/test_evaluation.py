"""Phase 4 tests: windows, leakage guards and metrics on hand-checkable numbers."""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import M5_LEVELS, BacktestConfig, load_backtest_config
from forecast_lab.evaluation.metrics import (
    aggregate,
    interval_report,
    naive_scale,
    pinball,
    quantile_col,
    score_window,
    wrmsse,
    wspl,
)
from forecast_lab.evaluation.plan import plan_table
from forecast_lab.evaluation.splits import (
    LeakageError,
    Window,
    assert_no_leakage,
    check_forecast,
    drop_excluded_days,
    make_windows,
    split,
)

D = pd.Timestamp


def _long(values: dict[str, list[float]], start: str = "2016-01-01", **cols) -> pd.DataFrame:
    frames = []
    for uid, ys in values.items():
        frames.append(
            pd.DataFrame(
                {"unique_id": uid, "ds": pd.date_range(start, periods=len(ys)), "y": ys, **cols}
            )
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- config


def test_backtest_config_defaults_and_repo_file():
    cfg = load_backtest_config("configs/backtest.yaml")
    assert cfg.horizon == 28 and cfg.n_val_windows == 3 and cfg.step == 28
    assert len(cfg.levels_for("m5")) == 12 and cfg.levels_for("m5") == M5_LEVELS
    assert cfg.levels_for("electricity") == ((), ("unique_id",))
    assert 0.5 in cfg.quantiles


# ---------------------------------------------------------------- windows


def test_make_windows_m5_dates():
    windows = make_windows("2016-05-22", horizon=28, n_val_windows=3, step=28)
    assert [w.name for w in windows] == ["val_3", "val_2", "val_1", "test"]
    test = windows[-1]
    assert test.role == "test"
    assert (test.train_end, test.test_start, test.test_end) == (
        D("2016-04-24"),
        D("2016-04-25"),
        D("2016-05-22"),
    )
    assert windows[-2].test_end == D("2016-04-24")  # val_1 ends where test training ends
    for w in windows:
        assert (w.test_end - w.test_start).days == 27  # 28 days inclusive


def test_make_windows_rejects_bad_args():
    with pytest.raises(ValueError):
        make_windows("2016-05-22", horizon=0, n_val_windows=1, step=28)


def test_split_has_no_leakage_and_skips_new_series():
    df = pd.concat(
        [
            _long({"old": [1.0] * 10}),
            _long({"new": [5.0] * 3}, start="2016-01-08"),  # launches inside the window
        ]
    )
    w = Window("val_1", "validation", D("2016-01-06"), D("2016-01-07"), D("2016-01-08"))
    train, actual = split(df, w)
    assert train["ds"].max() == D("2016-01-06")
    assert set(actual["unique_id"]) == {"old"}
    assert actual["ds"].tolist() == [D("2016-01-07"), D("2016-01-08")]  # nothing after test_end


def test_assert_no_leakage_raises():
    w = Window("t", "test", D("2016-01-05"), D("2016-01-06"), D("2016-01-07"))
    with pytest.raises(LeakageError):
        assert_no_leakage(_long({"a": [1.0] * 6}), w)


def test_drop_excluded_days():
    df = _long({"a": [1.0] * 3}, start="2015-12-24")
    assert drop_excluded_days(df, ("12-25",))["ds"].dt.day.tolist() == [24, 26]


def test_check_forecast_catches_every_problem():
    actual = _long({"a": [1.0, 2.0]})
    good = actual[["unique_id", "ds"]].assign(y_hat=0.0)
    check_forecast(good, actual, ["y_hat"])
    bad = pd.concat([good.iloc[[0]], good.iloc[[0]]]).assign(y_hat=[np.nan, 1.0])
    bad = pd.concat(
        [bad, pd.DataFrame({"unique_id": ["z"], "ds": [D("2020-01-01")], "y_hat": [1]})]
    )
    with pytest.raises(ValueError) as err:
        check_forecast(bad, actual, ["y_hat"])
    for text in ("duplicate", "no forecast", "outside", "missing forecast values"):
        assert text in str(err.value)


# ---------------------------------------------------------------- building blocks


def test_naive_scale_by_hand():
    train = _long({"a": [1.0, 3.0, 1.0, 3.0], "b": [0.0, 0.0, 0.0, 4.0]})
    assert naive_scale(train, "squared").to_dict() == {"a": 4.0, "b": pytest.approx(16 / 3)}
    assert naive_scale(train, "absolute").to_dict() == {"a": 2.0, "b": pytest.approx(4 / 3)}


def test_aggregate_total_and_groups():
    df = _long({"a": [1.0, 2.0], "b": [3.0, 4.0]}).assign(store=["s1", "s1", "s2", "s2"])
    total = aggregate(df, (), ["y"])
    assert total["y"].tolist() == [4.0, 6.0] and set(total["unique_id"]) == {"total"}
    by_store = aggregate(df, ("store",), ["y"])
    assert sorted(by_store["unique_id"].unique()) == ["s1", "s2"]


def test_pinball_by_hand():
    assert pinball(np.array([10.0]), np.array([8.0]), 0.9)[0] == pytest.approx(1.8)
    assert pinball(np.array([10.0]), np.array([12.0]), 0.9)[0] == pytest.approx(0.2)


# ---------------------------------------------------------------- WRMSSE


def _window_data():
    train = _long({"a": [1.0, 3.0, 1.0, 3.0], "b": [2.0, 2.0, 2.0, 4.0]}, sell_price=1.0)
    scored = _long({"a": [2.0, 2.0], "b": [4.0, 4.0]}, start="2016-01-05")
    return train, scored


def test_wrmsse_perfect_forecast_is_zero():
    train, scored = _window_data()
    result = wrmsse(train, scored.assign(y_hat=scored["y"]), ((), ("unique_id",)), horizon=2)
    assert result.wrmsse == 0.0


def test_wrmsse_by_hand():
    train, scored = _window_data()
    # a: scale 4, errors 2 -> rmsse 1.   b: scale 4/3, errors 0 -> rmsse 0
    result = wrmsse(train, scored.assign(y_hat=[0.0, 0.0, 4.0, 4.0]), (("unique_id",),), horizon=2)
    bottom = result.bottom.set_index("unique_id")
    assert bottom.loc["a", "rmsse"] == pytest.approx(1.0)
    assert bottom.loc["b", "rmsse"] == pytest.approx(0.0)
    # dollar weights over the last 2 training days: a = 1+3 = 4, b = 2+4 = 6
    assert result.wrmsse == pytest.approx(4 / 10 * 1.0)


def test_wrmsse_counts_series_with_flat_history():
    train = _long({"flat": [2.0, 2.0, 2.0], "moves": [1.0, 2.0, 1.0]})
    scored = _long({"flat": [2.0], "moves": [1.0]}, start="2016-01-04").assign(y_hat=0.0)
    result = wrmsse(train, scored, (("unique_id",),), horizon=3)
    assert result.unscorable_series == 1
    assert result.wrmsse == pytest.approx(1.0)  # only "moves": error 1, scale 1


# ---------------------------------------------------------------- uncertainty


def test_wspl_and_intervals_by_hand():
    train = _long({"a": [1.0, 3.0, 1.0, 3.0]})
    scored = _long({"a": [2.0, 6.0]}, start="2016-01-05").assign(
        **{"q0.25": 1.0, "q0.5": 4.0, "q0.75": 5.0}
    )
    # median errors 2 and 2 -> pinball 1 each; absolute scale 2 -> 0.5 (median only)
    assert wspl(train, scored, (0.5,), horizon=4) == pytest.approx(0.5)
    report = interval_report(scored, (0.25, 0.5, 0.75))
    assert report.to_dict("records") == [{"nominal": 0.5, "coverage": 0.5, "mean_width": 4.0}]


# ---------------------------------------------------------------- whole window


def test_christmas_exclusion_is_per_dataset():
    cfg = load_backtest_config("configs/backtest.yaml")
    assert cfg.exclude_for("m5") == ("12-25",)
    assert cfg.exclude_for("electricity") == ()  # clients still use power on Christmas
    assert BacktestConfig().exclude_for("electricity") == ()


def test_score_window_end_to_end_skips_excluded_day():
    # The day is excluded through the config, so the rule is tested without M5 columns.
    cfg = BacktestConfig(
        horizon=3, quantiles=(0.1, 0.5, 0.9), exclude_mmdd={"electricity": ("12-25",)}
    )
    df = _long({"a": [1.0, 3.0, 1.0, 3.0, 2.0, 0.0, 2.0]}, start="2015-12-20", sell_price=2.0)
    w = make_windows(df["ds"].max(), horizon=3, n_val_windows=0, step=3)[0]
    train, actual = split(df, w)
    assert actual["ds"].dt.day.tolist() == [24, 25, 26]
    forecast = actual[["unique_id", "ds"]].assign(
        y_hat=[2.0, 99.0, 2.0], **{"q0.1": 0.0, "q0.5": 2.0, "q0.9": 3.0}
    )
    m = score_window(train, actual, forecast, cfg, "electricity")
    assert m["wrmsse"] == 0.0  # the wild Christmas forecast is never scored
    assert m["scored_rows"] == 2.0
    assert m["coverage_80"] == 1.0 and m["width_80"] == 3.0
    assert {"wspl", "mae", "rmse", "bias", "rmsse_total", "rmsse_unique_id"} <= set(m)
    # With the default config, electricity scores Christmas like any other day.
    default = score_window(train, actual, forecast, BacktestConfig(horizon=3), "electricity")
    assert default["scored_rows"] == 3.0 and default["wrmsse"] > 0


def test_score_window_rejects_incomplete_forecast():
    cfg = BacktestConfig(horizon=2)
    df = _long({"a": [1.0, 2.0, 3.0, 4.0]})
    w = make_windows(df["ds"].max(), horizon=2, n_val_windows=0, step=2)[0]
    train, actual = split(df, w)
    with pytest.raises(ValueError, match="no forecast"):
        score_window(
            train,
            actual,
            actual.iloc[:1][["unique_id", "ds"]].assign(y_hat=1.0),
            cfg,
            "electricity",
        )
    with pytest.raises(ValueError, match="sell_price"):  # M5 is weighted by dollar sales
        score_window(train, actual, actual[["unique_id", "ds"]].assign(y_hat=1.0), cfg, "m5")
    priced = train.assign(sell_price=1.0)
    with pytest.raises(ValueError, match="state_id"):  # M5 levels need hierarchy columns
        score_window(priced, actual, actual[["unique_id", "ds"]].assign(y_hat=1.0), cfg, "m5")


def test_quantile_col_names():
    assert quantile_col(0.025) == "q0.025" and quantile_col(0.5) == "q0.5"


def test_plan_table_counts():
    df = pd.concat([_long({"a": [1.0] * 10}), _long({"b": [1.0] * 2}, start="2016-01-09")])
    windows = make_windows(df["ds"].max(), horizon=2, n_val_windows=1, step=2)
    table = plan_table(df, windows, BacktestConfig(horizon=2, exclude_mmdd={}))
    assert table["window"].tolist() == ["val_1", "test"]
    assert table.loc[1, "series_launched_in_window"] == 1  # "b" starts in the test window
    assert table.loc[1, "scored_series"] == 1


def test_scorer_reuses_window_stats_across_models():
    from forecast_lab.evaluation.metrics import WindowScorer

    train, scored = _window_data()
    scorer = WindowScorer(train, scored, BacktestConfig(horizon=2), "electricity")
    perfect = scorer.score(scored[["unique_id", "ds"]].assign(y_hat=scored["y"]))
    zero = scorer.score(scored[["unique_id", "ds"]].assign(y_hat=0.0))
    assert perfect["wrmsse"] == 0.0 and zero["wrmsse"] > 0
