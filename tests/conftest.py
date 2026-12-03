"""Shared fixtures: a tiny fake M5 in the real file layout.

Four series (2 items x 2 stores), 10 sales days, so every expected number in the
tests can be worked out by hand.
"""

from pathlib import Path

import pandas as pd
import pytest

# (item_id, dept_id, cat_id, store_id, state_id) -> daily units d_1..d_10
MINI_SALES = {
    ("FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA"): [0, 0, 3, 0, 2, 1, 0, 4, 0, 2],
    ("FOODS_1_001", "FOODS_1", "FOODS", "TX_1", "TX"): [1] * 10,
    ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "CA_1", "CA"): [0] * 10,
    ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "TX_1", "TX"): [0, 0, 0, 0, 0, 0, 5, 0, 0, 1],
}
N_SALES_DAYS = 10
N_CALENDAR_DAYS = 12  # calendar runs past the sales window, as in the real data


@pytest.fixture
def mini_m5(tmp_path: Path) -> Path:
    """Write calendar.csv, sales_train_evaluation.csv and sell_prices.csv; return the folder."""
    folder = tmp_path / "m5"
    folder.mkdir()

    rows = []
    for (item, dept, cat, store, state), units in MINI_SALES.items():
        row = {
            "id": f"{item}_{store}_evaluation",
            "item_id": item,
            "dept_id": dept,
            "cat_id": cat,
            "store_id": store,
            "state_id": state,
        }
        row.update({f"d_{i + 1}": u for i, u in enumerate(units)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / "sales_train_evaluation.csv", index=False)

    dates = pd.date_range("2011-01-29", periods=N_CALENDAR_DAYS, freq="D")
    calendar = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11101,
            "weekday": dates.day_name(),
            "wday": range(1, N_CALENDAR_DAYS + 1),
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in range(N_CALENDAR_DAYS)],
            "event_name_1": [None, "SuperBowl"] + [None] * 10,
            "event_type_1": [None, "Sporting"] + [None] * 10,
            "event_name_2": None,
            "event_type_2": None,
            "snap_CA": [1, 0, 0, 0] * 3,
            "snap_TX": [0, 1, 0, 0] * 3,
            "snap_WI": [0] * N_CALENDAR_DAYS,
        }
    )
    calendar.to_csv(folder / "calendar.csv", index=False)

    prices = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "TX_1", "TX_1", "CA_1", "TX_1"],
            "item_id": ["FOODS_1_001"] * 4 + ["HOBBIES_1_001"] * 2,
            "wm_yr_wk": [11101, 11102, 11101, 11102, 11102, 11102],
            "sell_price": [2.0, 2.5, 1.5, 1.5, 9.0, 8.5],
        }
    )
    prices.to_csv(folder / "sell_prices.csv", index=False)
    return folder
