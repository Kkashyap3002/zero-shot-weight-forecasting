"""Phase 2 tests. Expected numbers are worked out by hand from the mini M5 in conftest.py.

Mini M5 (10 sales days, calendar week 11101 for every day):
  FOODS_1_001   CA_1  0 0 3 0 2 1 0 4 0 2   price every day      -> launch day 0
  FOODS_1_001   TX_1  1 1 1 1 1 1 1 1 1 1   price every day      -> launch day 0
  HOBBIES_1_001 CA_1  all zeros             no price in week 11101 -> never launched
  HOBBIES_1_001 TX_1  0 0 0 0 0 0 5 0 0 1   no price             -> launch day 6 (first sale)
"""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import DataConfig, IntermittencyConfig, SubsetConfig
from forecast_lab.data.checksums import write_manifest
from forecast_lab.data.prepare import (
    DataValidationError,
    attach_prices,
    electricity_to_daily,
    find_launch,
    intermittency,
    launch_stats,
    raw_dataset_version,
    select_series,
    validate_long,
    wide_to_long,
)

DAY_COLS = [f"d_{i}" for i in range(1, 11)]


def _load(folder):
    calendar = pd.read_csv(folder / "calendar.csv")
    sales = pd.read_csv(folder / "sales_train_evaluation.csv")
    for col in ("item_id", "dept_id", "cat_id", "store_id", "state_id"):
        sales[col] = sales[col].astype("category")
    prices = pd.read_csv(folder / "sell_prices.csv")
    return calendar, sales, prices


def _matrices(mini_m5):
    calendar, sales, prices = _load(mini_m5)
    long = attach_prices(wide_to_long(sales, calendar, DAY_COLS), prices)
    n = len(sales)
    y = long["y"].to_numpy().reshape(n, 10)
    price = long["sell_price"].to_numpy(dtype="float64").reshape(n, 10)
    return long, y, price


# ---------------------------------------------------------------- subset


def test_subset_tags():
    assert SubsetConfig(mode="full").tag == "full"
    assert SubsetConfig(mode="stores", stores=("CA_1", "TX_2")).tag == "stores-CA_1-TX_2"
    assert SubsetConfig(sample_frac=0.05, seed=42).tag == "sample5pct-seed42"


def test_select_series_modes(mini_m5):
    _, sales, _ = _load(mini_m5)
    assert len(select_series(sales, SubsetConfig(mode="full"))) == 4
    assert len(select_series(sales, SubsetConfig(mode="stores", stores=("CA_1",)))) == 2
    # Every store x category cell keeps at least one series, even at a tiny fraction.
    assert len(select_series(sales, SubsetConfig(mode="sample", sample_frac=0.01))) == 4


def test_select_series_is_reproducible_and_stratified():
    ids = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(200)],
            "store_id": ["A"] * 100 + ["B"] * 100,
            "cat_id": (["X"] * 50 + ["Y"] * 50) * 2,
        }
    )
    cfg = SubsetConfig(mode="sample", sample_frac=0.1, seed=7)
    first, second = select_series(ids, cfg), select_series(ids, cfg)
    assert list(first) == list(second)
    chosen = ids[ids["id"].isin(first)]
    assert chosen.groupby(["store_id", "cat_id"]).size().tolist() == [5, 5, 5, 5]
    other = select_series(ids, SubsetConfig(mode="sample", sample_frac=0.1, seed=8))
    assert list(first) != list(other)


def test_select_series_unknown_store(mini_m5):
    _, sales, _ = _load(mini_m5)
    with pytest.raises(ValueError, match="unknown stores"):
        select_series(sales, SubsetConfig(mode="stores", stores=("NOPE",)))


# ---------------------------------------------------------------- reshaping


def test_wide_to_long_shape_order_and_snap(mini_m5):
    long, y, _ = _matrices(mini_m5)
    assert len(long) == 40
    assert long["unique_id"].iloc[0] == "FOODS_1_001_CA_1"  # "_evaluation" removed
    assert long["ds"].iloc[0] == pd.Timestamp("2011-01-29")
    assert y[0].tolist() == [0, 0, 3, 0, 2, 1, 0, 4, 0, 2]
    ca = long[long["state_id"] == "CA"].iloc[:10]
    tx = long[long["state_id"] == "TX"].iloc[:10]
    assert ca["snap"].tolist() == [1, 0, 0, 0, 1, 0, 0, 0, 1, 0]  # snap_CA, not snap_TX
    assert tx["snap"].tolist() == [0, 1, 0, 0, 0, 1, 0, 0, 0, 1]


def test_wide_to_long_rejects_unknown_day(mini_m5):
    calendar, sales, _ = _load(mini_m5)
    sales["d_99"] = 0
    with pytest.raises(ValueError, match="missing from calendar"):
        wide_to_long(sales, calendar, [*DAY_COLS, "d_99"])


def test_attach_prices_matches_store_item_week(mini_m5):
    _, _, price = _matrices(mini_m5)
    assert np.all(price[0] == 2.0)  # FOODS CA_1, week 11101
    assert np.all(price[1] == 1.5)  # FOODS TX_1
    assert np.isnan(price[2]).all()  # HOBBIES has no week-11101 price
    assert np.isnan(price[3]).all()


# ---------------------------------------------------------------- launch


def test_find_launch_and_stats(mini_m5):
    _, y, price = _matrices(mini_m5)
    info = find_launch(y, price)
    assert info.launch_idx.tolist() == [0, 0, 10, 6]
    assert info.first_sale_idx.tolist() == [2, 0, 10, 6]
    stats = launch_stats(y, price, info)
    assert stats == {
        "series_in": 4,
        "series_dropped_never_launched": 1,
        "rows_in": 40,
        "rows_dropped_pre_launch": 16,  # 10 (never launched) + 6
        "zero_days_between_launch_and_first_sale": 2,  # FOODS CA_1: priced, unsold days 0-1
        "rows_after_launch_without_price": 4,  # HOBBIES TX_1 days 6-9
        "rows_with_sales_but_no_price": 2,  # HOBBIES TX_1 days 6 and 9
    }


def test_find_launch_without_prices():
    y = np.array([[0, 0, 1, 0], [0, 0, 0, 0]])
    info = find_launch(y)
    assert info.launch_idx.tolist() == [2, 4]
    assert info.keep.tolist() == [[False, False, True, True], [False] * 4]


# ---------------------------------------------------------------- intermittency


def test_intermittency_matches_hand_calculation(mini_m5):
    _, y, price = _matrices(mini_m5)
    info = find_launch(y, price)
    out = intermittency(y, info.launch_idx, stop=8, cfg=IntermittencyConfig())
    # FOODS CA_1 window days 0-7: sizes 3,2,1,4 -> ADI 8/4=2, CV2 = 1.25/2.5^2 = 0.2
    assert out.loc[0, "adi"] == pytest.approx(2.0)
    assert out.loc[0, "cv2"] == pytest.approx(0.2)
    assert out["demand_class"].tolist() == ["intermittent", "smooth", "too_short", "intermittent"]


def test_intermittency_classes():
    cfg = IntermittencyConfig()
    y = np.array(
        [
            [5, 5, 5, 5],  # every day, same size  -> smooth
            [1, 9, 1, 9],  # every day, varied     -> erratic
            [1, 0, 9, 0],  # every other day, varied -> lumpy
            [0, 0, 0, 0],  # nothing in the window -> no_demand
        ]
    )
    out = intermittency(y, np.zeros(4, dtype=int), stop=4, cfg=cfg)
    assert out["demand_class"].tolist() == ["smooth", "erratic", "lumpy", "no_demand"]


def test_intermittency_ignores_days_after_stop():
    y = np.array([[1, 1, 0, 0, 50, 50]])
    out = intermittency(y, np.array([0]), stop=4, cfg=IntermittencyConfig())
    assert out.loc[0, "adi"] == pytest.approx(2.0)
    assert out.loc[0, "cv2"] == pytest.approx(0.0)  # the 50s are in the held-out horizon


# ---------------------------------------------------------------- validation


def _ok_long():
    return pd.DataFrame(
        {
            "unique_id": ["a"] * 3 + ["b"] * 2,
            "ds": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-02", "2020-01-03"]
            ),
            "y": [0.0, 1.0, 2.0, 3.0, 0.0],
        }
    )


def test_validate_long_accepts_clean_data():
    assert validate_long(_ok_long()) == {"rows": 5, "series": 2}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.assign(y=d["y"].where(d.index != 1, -1.0)), "negative"),
        (lambda d: pd.concat([d, d.iloc[[0]]]), "duplicate"),
        (lambda d: d.drop(index=1), "gaps"),
        (lambda d: d.drop(index=4), "different dates"),
        (lambda d: d.assign(y=d["y"].where(d.index != 0, np.nan)), "missing values in y"),
    ],
)
def test_validate_long_rejects_bad_data(mutate, message):
    with pytest.raises(DataValidationError, match=message):
        validate_long(mutate(_ok_long()))


# ---------------------------------------------------------------- electricity


def test_electricity_to_daily_shifts_labels_and_converts_to_kwh():
    # Labels mark the END of each 15-min interval: day 1 runs 00:15 .. next 00:00.
    index = pd.date_range("2011-01-01 00:15", periods=96 * 2, freq="15min")
    frame = pd.DataFrame({"A": 4.0, "B": [0.0] * 96 + [2.0] * 96}, index=index)
    daily, stats = electricity_to_daily(frame)
    assert list(daily.index) == [pd.Timestamp("2011-01-01"), pd.Timestamp("2011-01-02")]
    assert daily["A"].tolist() == [96.0, 96.0]  # 4 kW for 24 h = 96 kWh
    assert daily["B"].tolist() == [0.0, 48.0]
    assert stats == {"readings_per_full_day": 96, "days_dropped_incomplete": 0}


def test_electricity_to_daily_drops_incomplete_days():
    index = pd.date_range("2011-01-01 00:15", periods=96 * 2 - 1, freq="15min")
    daily, stats = electricity_to_daily(pd.DataFrame({"A": 1.0}, index=index))
    assert len(daily) == 1
    assert stats["days_dropped_incomplete"] == 1


# ---------------------------------------------------------------- provenance


def test_raw_dataset_version(tmp_path):
    (tmp_path / "f.csv").write_text("x\n1\n")
    manifest = tmp_path / "m.json"
    with pytest.raises(RuntimeError, match="make data"):
        raw_dataset_version("m5", tmp_path, manifest)
    write_manifest(manifest, tmp_path, ("f.csv",))
    version = raw_dataset_version("m5", tmp_path, manifest)
    assert version.startswith("m5-raw-") and len(version) == len("m5-raw-") + 12
    (tmp_path / "f.csv").write_text("x\n2\n")
    with pytest.raises(RuntimeError, match="does not match"):
        raw_dataset_version("m5", tmp_path, manifest)


# ---------------------------------------------------------------- end to end


def test_prepare_m5_end_to_end(mini_m5, tmp_path):
    pytest.importorskip("pyarrow")
    from forecast_lab.data.prepare import prepare_m5

    cfg = DataConfig.model_validate({"task": {"horizon": 2}, "subset": {"mode": "full"}})
    result = prepare_m5(mini_m5, tmp_path / "processed", cfg)

    sales = pd.read_parquet(result.out_dir / "sales")
    series = pd.read_parquet(result.out_dir / "series.parquet")
    calendar = pd.read_parquet(result.out_dir / "calendar.parquet")
    assert len(sales) == 24 and sales["unique_id"].nunique() == 3
    assert {"unique_id", "ds", "y", "sell_price", "snap", "cat_id"} <= set(sales.columns)
    assert series.set_index("unique_id").loc["HOBBIES_1_001_TX_1", "launch_date"] == (
        pd.Timestamp("2011-02-04")
    )
    assert len(calendar) == 12  # keeps the future dates for known-in-advance features
    assert result.report["output"]["rows"] == 24
    assert result.report["demand_class_counts"] == {"intermittent": 2, "smooth": 1}
