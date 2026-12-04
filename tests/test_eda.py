"""Phase 3 tests: each statistic on a tiny frame where the answer is known."""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.eda.m5 import (
    _table,
    autocorrelation,
    closure_days,
    daily_totals,
    demand_classes,
    event_effect,
    price_response,
    snap_effect,
    weekday_profile,
    yearly_level,
    zero_share,
)


def _sales(days: int = 14) -> pd.DataFrame:
    """Two FOODS series in CA over two weeks; Saturdays sell 3, other days 1."""
    ds = pd.date_range("2016-01-04", periods=days)  # a Monday
    rows = []
    for uid in ("A", "B"):
        for d in ds:
            rows.append(
                {
                    "unique_id": uid,
                    "cat_id": "FOODS",
                    "state_id": "CA",
                    "ds": d,
                    "y": 3.0 if d.day_of_week == 5 else 1.0,
                    "sell_price": 2.0,
                    "snap": int(d.day <= 7),
                }
            )
    return pd.DataFrame(rows)


def test_daily_totals_and_closures():
    sales = _sales()
    sales.loc[sales["ds"] == "2016-01-06", "y"] = 0.0  # store closed on Wednesday
    totals = daily_totals(sales)
    assert totals.loc["2016-01-04", "total"] == 2.0
    assert totals["live_series"].eq(2).all()
    assert closure_days(totals) == ["2016-01-06"]


def test_closures_use_units_per_live_series():
    # Few series on sale early on is not a closure.
    totals = pd.DataFrame(
        {"total": [1.0, 10.0, 10.0], "live_series": [1, 10, 10]},
        index=pd.date_range("2020-01-01", periods=3),
    )
    totals["per_series"] = totals["total"] / totals["live_series"]
    assert closure_days(totals) == []


def test_weekday_profile_is_an_index():
    profile = weekday_profile(_sales())
    assert list(profile.index[:2]) == ["Monday", "Tuesday"]
    assert profile["FOODS"].mean() == pytest.approx(1.0)
    assert profile.loc["Saturday", "FOODS"] == pytest.approx(3 / (9 / 7))


def test_yearly_level_separates_growth_from_more_series():
    totals = pd.DataFrame(
        {"total": [10.0, 40.0], "live_series": [10, 40]},
        index=pd.to_datetime(["2015-06-01", "2016-06-01"]),
    )
    totals["per_series"] = totals["total"] / totals["live_series"]
    out = yearly_level(totals)
    assert out["mean_daily_total"].tolist() == [10.0, 40.0]  # total quadruples...
    assert out["units_per_series"].tolist() == [1.0, 1.0]  # ...but demand per item is flat


def test_snap_effect_ratio():
    sales = _sales()
    sales.loc[sales["snap"] == 1, "y"] *= 2
    table = snap_effect(sales)
    assert table.loc[("CA", "FOODS"), "ratio"] == pytest.approx(
        table.loc[("CA", "FOODS"), "snap"] / table.loc[("CA", "FOODS"), "non_snap"]
    )
    # SNAP days (Jan 4-7, Mon-Thu) sell 2; other days average (8 x 1 + 2 Saturdays x 3) / 10
    assert table.loc[("CA", "FOODS"), "ratio"] == pytest.approx(2 / 1.4)


def test_event_effect_relative_to_no_event_days():
    sales = _sales()
    calendar = pd.DataFrame({"ds": sorted(sales["ds"].unique())})
    calendar["event_type_1"] = None
    calendar.loc[calendar["ds"] == "2016-01-09", "event_type_1"] = "Sporting"  # a Saturday
    out = event_effect(sales, calendar)
    assert out.loc["none", "ratio_to_no_event"] == pytest.approx(1.0)
    assert out.loc["Sporting", "days"] == 1
    assert out.loc["Sporting", "mean_units"] == 3.0


def test_price_response_bands():
    sales = _sales()
    discount = sales["ds"] >= "2016-01-14"  # last 4 days 25% cheaper, sales doubled
    sales.loc[discount, "sell_price"] = 1.5
    sales.loc[discount, "y"] *= 2
    table, summary = price_response(sales)
    assert summary["share_of_series_with_price_change"] == 1.0
    cheap = table.loc["<0.90", ("mean", "FOODS")]
    usual = table.loc["0.98-1.02", ("mean", "FOODS")]
    # median price stays 2.0; cheap days average 3 units (2, 2, 6, 2), usual days 1.2
    assert cheap / usual == pytest.approx(3 / 1.2)
    assert table.loc["0.90-0.98", ("rows", "FOODS")] == 0


def test_autocorrelation_weekly_pattern():
    values = pd.Series(np.tile([1, 1, 1, 1, 1, 5, 3], 10).astype(float))
    acf = autocorrelation(values, lags=(1, 7))
    assert acf[7] == pytest.approx(1.0)
    assert acf[1] < 0.5


def test_zero_share_and_demand_classes():
    sales = _sales().assign(y=lambda d: np.where(d["ds"].dt.day_of_week == 0, 0.0, d["y"]))
    assert zero_share(sales)["FOODS"] == pytest.approx(2 / 14)
    series = pd.DataFrame(
        {"cat_id": ["FOODS", "FOODS", "HOBBIES"], "demand_class": ["smooth", "lumpy", "lumpy"]}
    )
    classes = demand_classes(series)
    assert classes.loc["FOODS", "smooth"] == 0.5
    assert classes.loc["HOBBIES", "lumpy"] == 1.0


def test_table_keeps_integer_columns_as_integers():
    frame = pd.DataFrame({"days": [330, 366], "mean": [1.23456, 2.5]}, index=[2011, 2012])
    text = _table(frame)
    assert "| 2011 | 330 | 1.235 |" in text
