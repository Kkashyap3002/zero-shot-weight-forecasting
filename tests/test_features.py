"""Phase 6 tests: features on hand-checkable numbers, and the leakage guarantees."""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import FeaturesConfig, load_features_config
from forecast_lab.evaluation.splits import LeakageError
from forecast_lab.features.lags import (
    CalendarInputs,
    Panel,
    build_features,
    category_frame,
    days_since_sale,
    live_days,
    trailing,
    window_data,
)

ANCHOR = 28
START = pd.Timestamp("2016-01-01")


def _panel(y: np.ndarray, price: np.ndarray | None = None, origin: int | None = None) -> Panel:
    n, length = y.shape
    return Panel(
        ids=np.array([f"s{i}" for i in range(n)], dtype=object),
        y=y.astype("float64"),
        price=price,
        start=START,
        origin=length - 1 - ANCHOR if origin is None else origin,
    )


def _cfg(**kw) -> FeaturesConfig:
    base = {"lags": (28, 35), "rolling_windows": (7, 28), "use_yoy": False}
    return FeaturesConfig(**(base | kw))


def _long(values: dict[str, list[float]], start: str = "2016-01-01", **cols) -> pd.DataFrame:
    frames = [
        pd.DataFrame({"unique_id": uid, "ds": pd.date_range(start, periods=len(ys)), "y": ys})
        for uid, ys in values.items()
    ]
    return pd.concat(frames, ignore_index=True).assign(**cols)


# ---------------------------------------------------------------- building blocks


def test_trailing_stats_by_hand():
    x = np.array([[2.0, 0.0, 4.0, 0.0, 6.0]])
    t = trailing(x, 3)
    assert t.mean[0].tolist() == pytest.approx([2.0, 1.0, 2.0, 4 / 3, 10 / 3])
    assert t.zero_share[0].tolist() == pytest.approx([0.0, 0.5, 1 / 3, 2 / 3, 1 / 3])
    assert t.std[0, 2] == pytest.approx(np.std([2.0, 0.0, 4.0]))
    assert t.n_live[0].tolist() == [1, 2, 3, 3, 3]


def test_trailing_ignores_days_before_launch():
    x = np.array([[np.nan, np.nan, 4.0, 0.0]])
    t = trailing(x, 3)
    assert np.isnan(t.mean[0, 0]) and t.mean[0, 2] == 4.0 and t.mean[0, 3] == 2.0
    assert live_days(x)[0].tolist() == [0, 0, 1, 2]


def test_days_since_sale():
    y = np.array([[np.nan, 0.0, 3.0, 0.0, 0.0, 1.0]])
    assert np.isnan(days_since_sale(y)[0, :2]).all()
    assert days_since_sale(y)[0, 2:].tolist() == [0, 1, 2, 0]


# ---------------------------------------------------------------- features by hand


def test_features_by_hand():
    # One series, y[j] = j + 1 for 200 live days; target column 100 -> anchor column 72.
    y = (np.arange(200) + 1.0)[None, :]
    panel = _panel(y)
    fs = build_features(panel, np.array([100]), _cfg(), ANCHOR, scaled=False)
    row = fs.frame.iloc[0]
    assert row["lag_28"] == 73 and row["lag_35"] == 66  # y[72], y[65]
    assert row["roll_mean_7"] == pytest.approx(70.0)  # mean of y[66..72] = 67..73
    assert row["roll_mean_28"] == pytest.approx(59.5)  # mean of y[45..72] = 46..73
    assert row["wd_mean_4w"] == pytest.approx(62.5)  # y[72], y[65], y[58], y[51]
    assert row["days_since_sale"] == 0 and row["age_days"] == 73
    assert row["roll_zero_7"] == 0
    assert fs.target[0] == 101  # y[100]
    assert (fs.series_idx[0], fs.target_idx[0]) == (0, 100)


def test_calendar_columns_describe_the_target_day():
    panel = _panel(np.ones((1, 200)))
    fs = build_features(panel, np.array([100]), _cfg(), ANCHOR, scaled=False)
    day = START + pd.Timedelta(days=100)  # 2016-04-10, a Sunday
    assert fs.frame.loc[0, ["dow", "dom", "month", "doy"]].tolist() == [
        day.day_of_week,
        day.day,
        day.month,
        day.day_of_year,
    ]


def test_yoy_ratio_needs_a_year_of_history():
    y = np.ones((1, 600))
    y[0, 300:] = 2.0
    panel = _panel(y, origin=571)
    fs = build_features(panel, np.array([500, 400]), _cfg(use_yoy=True), ANCHOR, scaled=False)
    # target 400: the year-ago window (columns 8 back) holds only 9 live days -> not used
    assert np.isnan(fs.frame.loc[1, "yoy_ratio"])
    assert fs.frame.loc[0, "yoy_ratio"] == pytest.approx(2.0)  # recent level 2 vs 1 a year before


def test_lags_closer_than_the_anchor_are_rejected():
    with pytest.raises(LeakageError):
        build_features(_panel(np.ones((1, 200))), np.array([100]), _cfg(lags=(7,)), ANCHOR, False)


def test_target_without_anchor_is_rejected():
    with pytest.raises(ValueError, match="anchor"):
        build_features(_panel(np.ones((1, 200))), np.array([10]), _cfg(), ANCHOR, False)


# ---------------------------------------------------------------- leakage


def test_no_feature_reads_anything_after_the_anchor_day():
    """Overwrite every day after the anchor with garbage: no feature may change."""
    rng = np.random.default_rng(0)
    y = rng.poisson(3, size=(4, 520)).astype("float64")
    y[1, :40] = np.nan  # a series that launched later
    price = rng.uniform(1, 5, size=y.shape)
    cfg = FeaturesConfig(lags=(28, 35, 364), rolling_windows=(7, 28, 56))
    for scaled in (False, True):
        for target in (60, 300, 515):
            anchor_col = target - ANCHOR
            clean = build_features(_panel(y, price, 400), np.array([target]), cfg, ANCHOR, scaled)
            y2, p2 = y.copy(), price.copy()
            y2[:, anchor_col + 1 :] = rng.uniform(1e3, 1e4, size=y2[:, anchor_col + 1 :].shape)
            p2[:, anchor_col + 1 :] = 999.0
            dirty = build_features(_panel(y2, p2, 400), np.array([target]), cfg, ANCHOR, scaled)
            pd.testing.assert_frame_equal(clean.frame, dirty.frame)
            if clean.level is not None:
                np.testing.assert_array_equal(clean.level, dirty.level)


def test_the_target_itself_is_never_a_feature():
    y = np.zeros((1, 200))
    y[0, 100] = 12345.0  # only the target day is non-zero
    fs = build_features(_panel(y), np.array([100]), _cfg(), ANCHOR, scaled=False)
    assert fs.target[0] == 12345.0
    assert not (fs.frame.select_dtypes("number") == 12345.0).any(axis=None)


def test_panel_rejects_history_after_the_origin():
    df = _long({"a": [1.0] * 10})
    with pytest.raises(LeakageError):
        Panel.from_long(df, 5, pd.Timestamp("2016-01-05"), with_price=False)


def test_panel_marks_forecast_days_and_prelaunch_days_as_missing():
    df = pd.concat([_long({"a": [1.0] * 6}), _long({"b": [2.0] * 2}, start="2016-01-05")])
    panel = Panel.from_long(df, 3, pd.Timestamp("2016-01-06"), with_price=False)
    assert panel.origin == 5 and panel.y.shape == (2, 9)
    assert np.isnan(panel.y[0, 6:]).all() and np.isnan(panel.y[1, :4]).all()
    assert panel.y[1, 4:6].tolist() == [2.0, 2.0]


# ---------------------------------------------------------------- level scaling


def test_scaled_mode_divides_target_and_features_by_the_level():
    y = np.full((2, 200), 10.0)
    y[1] = 1000.0
    cfg = _cfg(level_window=28)
    fs = build_features(_panel(y), np.array([100]), cfg, ANCHOR, scaled=True)
    assert fs.level.tolist() == [10.0, 1000.0]
    assert fs.frame["lag_28"].tolist() == [1.0, 1.0]  # both series look identical once scaled
    assert fs.target.tolist() == [1.0, 1.0]
    assert fs.frame["log_level"].tolist() == pytest.approx([np.log1p(10), np.log1p(1000)], abs=1e-5)


# ---------------------------------------------------------------- calendar and statics


def _calendar(n_days: int) -> pd.DataFrame:
    ds = pd.date_range(START, periods=n_days)
    return pd.DataFrame(
        {
            "ds": ds,
            "snap_CA": (np.arange(n_days) % 2).astype(int),
            "snap_TX": 0,
            "event_name_1": [None] * (n_days - 1) + ["Cinco"],
            "event_type_1": [None] * (n_days - 1) + ["Cultural"],
            "event_name_2": None,
            "event_type_2": None,
        }
    )


def test_calendar_inputs_use_the_own_state_snap():
    panel = _panel(np.ones((2, 40)), origin=11)
    cal = CalendarInputs.from_frame(_calendar(40), panel, np.array(["CA", "TX"]))
    assert cal.snap[0, :4].tolist() == [0, 1, 0, 1] and cal.snap[1, :4].tolist() == [0, 0, 0, 0]
    assert cal.event_categories == ("none", "Cultural")
    assert cal.has_event[-1] == 1 and cal.has_event[0] == 0 and cal.event_code[-1] == 1


def test_category_columns_keep_the_same_codes_for_every_row():
    series = pd.DataFrame({"unique_id": ["a", "b"], "store_id": ["CA_1", "TX_1"]})
    ids = np.array(["a", "b"], dtype=object)
    cats = category_frame(series, ids, ["store_id", "missing_col"])
    assert list(cats) == ["store_id"]
    fs = build_features(
        _panel(np.ones((2, 200))), np.array([100, 101]), _cfg(), ANCHOR, False, statics=cats
    )
    assert fs.frame["store_id"].tolist() == ["CA_1", "CA_1", "TX_1", "TX_1"]
    assert list(fs.frame["store_id"].cat.categories) == ["CA_1", "TX_1"]


# ---------------------------------------------------------------- one window end to end


def _window_inputs(n_days: int = 150):
    rng = np.random.default_rng(1)
    df = _long(
        {"a": rng.poisson(4, n_days).astype(float).tolist(), "b": rng.poisson(1, n_days).tolist()},
        sell_price=2.0,
    )
    df["y"] = df["y"].astype(float)
    series = pd.DataFrame({"unique_id": ["a", "b"], "state_id": ["CA", "TX"], "cat_id": ["F", "H"]})
    return df, series, df["ds"].max()


def test_window_data_shapes_and_dates():
    df, series, origin = _window_inputs()
    cfg = FeaturesConfig(lags=(28, 35), rolling_windows=(7, 28), train_days=60)
    wd = window_data(df, series, _calendar(200), origin, 28, cfg, scaled=False)
    assert len(wd.predict) == 2 * 28 and wd.predict_dates.min() == origin + pd.Timedelta(days=1)
    assert wd.predict_dates.max() == origin + pd.Timedelta(days=28)
    assert wd.n_train_rows == len(wd.train) == len(wd.train_target) == 2 * 60
    assert list(wd.predict.columns) == list(wd.train.columns)
    assert wd.predict["lag_28"].notna().all()  # forecast rows have usable lags


def test_window_data_gives_the_same_features_whatever_comes_after_the_origin():
    df, series, origin = _window_inputs()
    cfg = FeaturesConfig(lags=(28, 35), rolling_windows=(7, 28), train_days=60)
    a = window_data(df, series, _calendar(200), origin, 28, cfg, scaled=False)
    longer = pd.concat([df, _long({"a": [9e6] * 28, "b": [9e6] * 28}, start="2016-05-30")])
    with pytest.raises(LeakageError):  # the guard refuses history past the origin
        window_data(longer, series, _calendar(200), origin, 28, cfg, scaled=False)
    # The runner cuts history with ``split``, so the same call on the cut frame is unchanged.
    cut = longer.loc[longer["ds"] <= origin]
    b = window_data(cut, series, _calendar(200), origin, 28, cfg, scaled=False)
    pd.testing.assert_frame_equal(a.predict, b.predict)
    np.testing.assert_array_equal(a.train_target, b.train_target)


def test_window_data_drops_excluded_days_and_unlive_targets():
    df, series, origin = _window_inputs(n_days=400)
    df = df.loc[~((df["unique_id"] == "b") & (df["ds"] < "2016-02-15"))]  # b launches later
    cfg = FeaturesConfig(lags=(28, 35), rolling_windows=(7, 28), train_days=400)
    plain = window_data(df, series, None, origin, 28, cfg, scaled=False)
    excl = window_data(df, series, None, origin, 28, cfg, scaled=False, exclude_mmdd=("12-25",))
    assert plain.n_train_rows == excl.n_train_rows + 2  # 2016-12-25 for both series
    # b's pre-launch days are not training targets; a is live on every target day
    assert plain.n_train_rows < 2 * (400 - 28)


def test_features_config_file_is_valid_and_ablatable():
    cfg = load_features_config("configs/features.yaml")
    assert cfg.lags == (28, 35, 42, 49, 56, 364) and cfg.scaled("electricity")
    assert not cfg.scaled("m5")
    y = np.random.default_rng(0).poisson(2, (1, 400)).astype(float)
    off = cfg.model_copy(update={"use_calendar": False, "use_yoy": False})
    cols = build_features(_panel(y), np.array([380]), off, ANCHOR, False).frame.columns
    assert "dow" not in cols and "yoy_ratio" not in cols and "lag_364" in cols
