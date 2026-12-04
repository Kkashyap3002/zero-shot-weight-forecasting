"""Rolling-origin backtest windows and leakage guards.

A *window* is one simulated forecast: pretend today is ``train_end``, forecast the next
``horizon`` days, then compare with what really happened. Several windows, 28 days
apart, show whether a model is good consistently or just lucky once.

The newest window is the **test** window. It is scored once, at the very end, after every
model choice is final. The older ones are **validation** windows, used for choosing and
tuning models. Keeping them apart stops tuning from quietly fitting the test period.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

ONE_DAY = pd.Timedelta(days=1)


class LeakageError(ValueError):
    """Raised when training data reaches past the forecast origin."""


@dataclass(frozen=True)
class Window:
    """One backtest window. All dates are inclusive."""

    name: str
    role: Literal["validation", "test"]
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_windows(
    last_date: pd.Timestamp | str, horizon: int, n_val_windows: int, step: int
) -> list[Window]:
    """Build validation windows plus the final test window, oldest first.

    Args:
        last_date: Last date with actual data.
        horizon: Days forecast from each origin.
        n_val_windows: Number of validation windows before the test window.
        step: Days between consecutive origins. ``step >= horizon`` means no two windows
            score the same day.

    Returns:
        ``val_<k>`` windows (``val_1`` is the one just before the test) then ``test``.
    """
    if horizon <= 0 or step <= 0 or n_val_windows < 0:
        raise ValueError("horizon and step must be positive, n_val_windows >= 0")
    last = pd.Timestamp(last_date)
    windows = []
    for k in range(n_val_windows, -1, -1):
        test_end = last - k * step * ONE_DAY
        test_start = test_end - (horizon - 1) * ONE_DAY
        windows.append(
            Window(
                name="test" if k == 0 else f"val_{k}",
                role="test" if k == 0 else "validation",
                train_end=test_start - ONE_DAY,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return windows


def split(df: pd.DataFrame, window: Window) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cut a long frame into history (up to the origin) and the actuals to forecast.

    Series with no history at the origin (launched inside the window) are left out of the
    actuals: no model could forecast them from data, so they are counted, not scored.
    Rows after ``test_end`` are dropped, so later data can never be used by mistake.

    Returns:
        ``(train, actual)``.
    """
    train = df.loc[df["ds"] <= window.train_end]
    in_window = df["ds"].between(window.test_start, window.test_end)
    known = df["unique_id"].isin(train["unique_id"].unique())
    actual = df.loc[in_window & known]
    assert_no_leakage(train, window)
    return train, actual


def assert_no_leakage(train: pd.DataFrame, window: Window) -> None:
    """Raise :class:`LeakageError` if any training row is dated after the origin."""
    latest = train["ds"].max()
    if pd.notna(latest) and latest > window.train_end:
        raise LeakageError(
            f"training data ends {latest.date()}, after the origin {window.train_end.date()}"
        )


def drop_excluded_days(df: pd.DataFrame, exclude_mmdd: tuple[str, ...]) -> pd.DataFrame:
    """Remove rows whose month-day is in ``exclude_mmdd`` (e.g. ``"12-25"``)."""
    if not exclude_mmdd:
        return df
    return df.loc[~df["ds"].dt.strftime("%m-%d").isin(exclude_mmdd)]


def check_forecast(forecast: pd.DataFrame, actual: pd.DataFrame, value_cols: list[str]) -> None:
    """Check a forecast covers every (series, day) to be scored, exactly once.

    A model that skipped hard series or days would otherwise look better than it is.

    Raises:
        ValueError: On missing, duplicate or extra rows, or missing/NaN forecast values.
    """
    keys = ["unique_id", "ds"]
    problems = []
    missing_cols = [c for c in value_cols if c not in forecast.columns]
    if missing_cols:
        raise ValueError(f"forecast is missing columns {missing_cols}")
    dupes = int(forecast.duplicated(keys).sum())
    if dupes:
        problems.append(f"{dupes:,} duplicate (unique_id, ds) rows")
    merged = actual[keys].merge(forecast[keys], on=keys, how="outer", indicator=True)
    missing = int((merged["_merge"] == "left_only").sum())
    extra = int((merged["_merge"] == "right_only").sum())
    if missing:
        problems.append(f"{missing:,} rows to score have no forecast")
    if extra:
        problems.append(f"{extra:,} forecast rows are outside the scored set")
    nans = int(forecast[value_cols].isna().sum().sum())
    if nans:
        problems.append(f"{nans:,} missing forecast values")
    if problems:
        raise ValueError("invalid forecast:\n  " + "\n  ".join(problems))
