"""Phase 8c: covariates for TimesFM 3.0, carrying the same information LightGBM gets.

TimesFM 3.0 takes, per series, numeric covariates with channels first and time last:

* **past and future** ``(k, context + horizon)``: known in advance for the forecast days.
  Here: the series' own-state SNAP flag and a flag for days with any event. Both are
  scheduled long before (D-054), as in the LightGBM features.
* **past only** ``(k, context)``: known up to the origin. Here: the item's price divided by
  its mean price over the context. LightGBM also uses past prices only (EDA finding 5), so the
  future price path, though published in M5, is not used.

Each context may be shorter than ``context_days`` (series launched later), so every covariate
row is cut to exactly the days of its own context.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forecast_lab.features.lags import CalendarInputs, Panel

PAST_FUTURE = ("snap", "has_event")
PAST_ONLY = ("price_rel",)


@dataclass(frozen=True)
class Covariates:
    """Per-series covariate arrays, parallel to the list of contexts."""

    past_only: list[np.ndarray]  # each (len(PAST_ONLY), context_len)
    past_future: list[np.ndarray]  # each (len(PAST_FUTURE), context_len + horizon)

    def __len__(self) -> int:
        """Number of series."""
        return len(self.past_future)

    def slice(self, start: int, stop: int) -> Covariates:
        """Covariates of series ``start .. stop - 1``."""
        return Covariates(self.past_only[start:stop], self.past_future[start:stop])


def relative_price(prices: np.ndarray) -> np.ndarray:
    """Prices divided by their mean; gaps filled forward, then backward, then with 1.

    Args:
        prices: ``(T,)`` prices up to the origin; NaN where the item had no price.
    """
    p = prices.astype("float64").copy()
    known = ~np.isnan(p)
    if not known.any():
        return np.ones_like(p, dtype="float32")
    idx = np.where(known, np.arange(len(p)), 0)
    np.maximum.accumulate(idx, out=idx)  # forward fill
    p = np.where(known[idx], p[idx], np.nan)
    first = int(np.flatnonzero(known)[0])
    p[:first] = p[first]  # backward fill the start
    return (p / p.mean()).astype("float32")


def build_covariates(
    panel: Panel,
    calendar: CalendarInputs,
    rows: np.ndarray,
    lengths: list[int],
    horizon: int,
) -> Covariates:
    """Covariates for the given panel rows, each matching its context length.

    Args:
        panel: History with prices (``with_price=True``); columns after ``origin`` are the
            horizon and hold no data.
        calendar: SNAP and event flags aligned to the panel's columns, horizon included.
        rows: Panel rows, in the order of the contexts.
        lengths: Length of each context (days up to and including the origin).
        horizon: Forecast days.

    Raises:
        ValueError: If the panel has no prices or the calendar no SNAP or event flags.
    """
    if panel.price is None or calendar.snap is None or calendar.has_event is None:
        raise ValueError("covariates need prices, SNAP flags and event flags")
    past_only, past_future = [], []
    end = panel.origin + 1
    for row, n in zip(rows, lengths, strict=True):
        first = end - n
        snap = np.nan_to_num(calendar.snap[row, first : end + horizon], nan=0.0)
        event = calendar.has_event[first : end + horizon]
        past_future.append(np.stack([snap, event]).astype("float32"))
        price = relative_price(panel.price[row, first:end])  # never past the origin
        past_only.append(price[None, :])
    return Covariates(past_only=past_only, past_future=past_future)
