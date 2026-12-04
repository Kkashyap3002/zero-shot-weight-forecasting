"""Phase 5: simple benchmark forecasts that every later model must beat.

All of them read only the history of the series itself and need no training beyond a few
running averages, so they are fast and impossible to over-tune. If LightGBM, DLinear or
TimesFM can't beat them on the validation windows, the extra complexity isn't paying off.

* ``naive``: tomorrow and every later day = the last value seen.
* ``seasonal_naive``: each day = the same weekday last week (EDA finding 2: weekly cycle).
* ``moving_average``: the mean of the last 28 days, flat over the horizon.
* ``seasonal_mean``: the mean of the same weekday over the last 4 weeks.
* ``ses``: simple exponential smoothing; a weighted average where recent days count more.
  The weight (alpha) is picked per series from a small grid by its own one-step errors.
* ``croston_sba``: for intermittent demand. Smooths the size of non-zero sales and the
  gap between them separately; forecast = size / gap, with the Syntetos-Boylan bias fix.
* ``tsb``: Teunter-Syntetos-Babai. Smooths the *chance* of a sale every day and the size
  when a sale happens; forecast = chance x size. Unlike Croston it decays for items that
  stop selling.
* ``empirical_quantiles``: the only probabilistic baseline. Every future day gets the
  spread of the last 56 days (the 9 M5 quantiles) and their mean as the point forecast.

Point baselines get prediction intervals in Phase 9 (conformal), the same way as every
other model, so the comparison of intervals is fair.

Everything works on a (series x day) matrix; days before a series launched are NaN.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast_lab.config import BaselinesConfig
from forecast_lab.evaluation.metrics import quantile_col


@dataclass(frozen=True)
class History:
    """Training history as a dense matrix: one row per series, one column per day."""

    ids: np.ndarray  # series ids (str), in row order
    matrix: np.ndarray  # (n_series, n_days) float64; NaN = no data that day
    last_date: pd.Timestamp  # the forecast origin (last day of history)

    @classmethod
    def from_long(cls, train: pd.DataFrame) -> History:
        """Pivot a long ``unique_id, ds, y`` frame into a matrix."""
        if train.empty:
            raise ValueError("training data is empty")
        codes, ids = pd.factorize(train["unique_id"].astype(str), sort=True)
        start, last = train["ds"].min(), train["ds"].max()
        days = (train["ds"] - start).dt.days.to_numpy()
        matrix = np.full((len(ids), (last - start).days + 1), np.nan)
        matrix[codes, days] = train["y"].to_numpy(dtype="float64")
        return cls(ids=np.asarray(ids, dtype=object), matrix=matrix, last_date=last)


@dataclass(frozen=True)
class Forecast:
    """Point forecasts (n_series x horizon) and, optionally, quantiles of the same shape."""

    point: np.ndarray
    quantiles: dict[float, np.ndarray] | None = None

    def to_frame(self, history: History) -> pd.DataFrame:
        """Long frame ``unique_id, ds, y_hat`` (+ ``q<level>`` columns) for the scorer."""
        n, horizon = self.point.shape
        dates = pd.date_range(history.last_date + pd.Timedelta(days=1), periods=horizon)
        out = {
            "unique_id": np.repeat(history.ids, horizon),
            "ds": np.tile(dates.to_numpy(), n),
            "y_hat": self.point.ravel(),
        }
        for q, grid in (self.quantiles or {}).items():
            out[quantile_col(q)] = grid.ravel()
        return pd.DataFrame(out)


# ---------------------------------------------------------------- helpers


def _nanmean(values: np.ndarray) -> np.ndarray:
    """Row means ignoring NaN; NaN (without a warning) for rows with no data."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(values, axis=1)


def _fill(primary: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Use ``fallback`` wherever ``primary`` is NaN (series with too little history)."""
    return np.where(np.isnan(primary), fallback, primary)


def _last_value(values: np.ndarray) -> np.ndarray:
    """Last non-NaN value of each row (0 if a row is all NaN)."""
    seen = ~np.isnan(values)
    last_idx = values.shape[1] - 1 - np.argmax(seen[:, ::-1], axis=1)
    last = values[np.arange(len(values)), last_idx]
    return np.where(seen.any(axis=1), last, 0.0)


def _flat(level: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat one value per series across the horizon."""
    return np.repeat(level[:, None], horizon, axis=1)


def _same_weekday_columns(n_days: int, horizon: int, season: int, weeks_back: int) -> np.ndarray:
    """Column index of the same season position ``weeks_back`` cycles before each future day.

    Future day h (0-based) falls on the same weekday as history column ``-season + h % season``
    (counting from the end), and ``season`` days earlier for each further cycle back.
    """
    h = np.arange(horizon)
    return n_days - season * weeks_back + (h % season)


# ---------------------------------------------------------------- point baselines


def naive(history: History, horizon: int, cfg: BaselinesConfig) -> Forecast:
    """Every future day = the last value seen."""
    return Forecast(_flat(_last_value(history.matrix), horizon))


def moving_average(history: History, horizon: int, cfg: BaselinesConfig) -> Forecast:
    """Mean of the last ``moving_average_window`` days, flat over the horizon."""
    recent = _nanmean(history.matrix[:, -cfg.moving_average_window :])
    level = _fill(recent, _fill(_nanmean(history.matrix), np.zeros(len(recent))))
    return Forecast(_flat(level, horizon))


def seasonal_naive(history: History, horizon: int, cfg: BaselinesConfig) -> Forecast:
    """Each future day = the same weekday in the last week (falls back to the last value)."""
    n_days = history.matrix.shape[1]
    cols = _same_weekday_columns(n_days, horizon, cfg.season_length, 1)
    point = np.full((len(history.ids), horizon), np.nan)
    ok = cols >= 0
    point[:, ok] = history.matrix[:, cols[ok]]
    return Forecast(_fill(point, naive(history, horizon, cfg).point))


def seasonal_mean(history: History, horizon: int, cfg: BaselinesConfig) -> Forecast:
    """Mean of the same weekday over the last ``seasonal_mean_weeks`` weeks."""
    n_days = history.matrix.shape[1]
    stacked = []
    for k in range(1, cfg.seasonal_mean_weeks + 1):
        cols = _same_weekday_columns(n_days, horizon, cfg.season_length, k)
        block = np.full((len(history.ids), horizon), np.nan)
        ok = cols >= 0
        block[:, ok] = history.matrix[:, cols[ok]]
        stacked.append(block)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        point = np.nanmean(np.stack(stacked), axis=0)
    return Forecast(_fill(point, moving_average(history, horizon, cfg).point))


def ses_levels(values: np.ndarray, alphas: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Run simple exponential smoothing for every alpha at once.

    The level starts at the first observed value. Each later day the one-step error
    (actual minus the level before that day) is added up and the level moves by
    ``alpha x error``. Days with no data leave the level unchanged.

    Returns:
        ``(levels, sse)``, both shaped (n_alphas, n_series).
    """
    a = np.asarray(alphas, dtype="float64")[:, None]
    level = np.full((len(a), values.shape[0]), np.nan)
    sse = np.zeros_like(level)
    for t in range(values.shape[1]):
        y = values[:, t]
        obs = ~np.isnan(y)
        has = ~np.isnan(level)
        update = has & obs
        err = np.where(update, y - level, 0.0)
        sse += err**2
        level = np.where(update, level + a * err, level)
        level = np.where(~has & obs, y, level)
    return level, sse


def ses(history: History, horizon: int, cfg: BaselinesConfig) -> Forecast:
    """Simple exponential smoothing; alpha chosen per series by lowest one-step squared error."""
    level, sse = ses_levels(history.matrix, cfg.ses_alphas)
    best = np.argmin(sse, axis=0)  # ties -> the first (smallest) alpha
    chosen = level[best, np.arange(level.shape[1])]
    return Forecast(_flat(np.nan_to_num(chosen, nan=0.0), horizon))


def croston_sba(history: History, horizon: int, cfg: BaselinesConfig) -> Forecast:
    """Croston's method with the Syntetos-Boylan Approximation (SBA) bias correction.

    ``z`` = smoothed size of non-zero sales, ``p`` = smoothed gap (days) between them.
    Both update only on days with a sale. Forecast = ``(1 - alpha/2) x z / p``. Series that
    never sold forecast 0.
    """
    a = cfg.croston_alpha
    n = history.matrix.shape[0]
    z = np.full(n, np.nan)
    p = np.full(n, np.nan)
    gap = np.zeros(n)  # observed days since the last sale, including today
    for t in range(history.matrix.shape[1]):
        y = history.matrix[:, t]
        obs = ~np.isnan(y)
        gap = np.where(obs, gap + 1, gap)
        sale = obs & (y > 0)
        first = sale & np.isnan(z)
        later = sale & ~np.isnan(z)
        z = np.where(first, y, np.where(later, z + a * (y - z), z))
        p = np.where(first, gap, np.where(later, p + a * (gap - p), p))
        gap = np.where(sale, 0.0, gap)
    level = np.where(np.isnan(z), 0.0, (1 - a / 2) * z / np.where(np.isnan(p), 1.0, p))
    return Forecast(_flat(level, horizon))


def tsb(history: History, horizon: int, cfg: BaselinesConfig) -> Forecast:
    """Teunter-Syntetos-Babai: smoothed chance of a sale x smoothed sale size.

    The chance ``d`` updates every day (``beta``), so it decays while an item doesn't sell.
    The size ``z`` updates only on days with a sale (``alpha``).
    """
    a, b = cfg.tsb_alpha, cfg.tsb_beta
    n = history.matrix.shape[0]
    d = np.full(n, np.nan)
    z = np.full(n, np.nan)
    for t in range(history.matrix.shape[1]):
        y = history.matrix[:, t]
        obs = ~np.isnan(y)
        sold = (y > 0) & obs
        hit = sold.astype("float64")
        d = np.where(obs & np.isnan(d), hit, np.where(obs, d + b * (hit - d), d))
        z = np.where(sold & np.isnan(z), y, np.where(sold, z + a * (y - z), z))
    level = np.nan_to_num(d, nan=0.0) * np.nan_to_num(z, nan=0.0)
    return Forecast(_flat(level, horizon))


# ---------------------------------------------------------------- probabilistic baseline


def empirical_quantiles(
    history: History, horizon: int, cfg: BaselinesConfig, quantiles: tuple[float, ...]
) -> Forecast:
    """Quantiles of the last ``empirical_window`` days, the same for every future day."""
    recent = history.matrix[:, -cfg.empirical_window :]
    # Series with no data in the window (a gap) use their whole history instead.
    empty = np.isnan(recent).all(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        qs = np.nanquantile(recent, quantiles, axis=1)  # (n_quantiles, n_series)
        if empty.any():
            qs[:, empty] = np.nanquantile(history.matrix[empty], quantiles, axis=1)
    qs = np.nan_to_num(qs, nan=0.0)
    point = moving_average(
        history, horizon, cfg.model_copy(update={"moving_average_window": cfg.empirical_window})
    ).point
    return Forecast(point, {q: _flat(qs[i], horizon) for i, q in enumerate(quantiles)})


# ---------------------------------------------------------------- registry

PointModel = Callable[[History, int, BaselinesConfig], Forecast]

POINT_BASELINES: dict[str, PointModel] = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "moving_average": moving_average,
    "seasonal_mean": seasonal_mean,
    "ses": ses,
    "croston_sba": croston_sba,
    "tsb": tsb,
}
ALL_BASELINES: tuple[str, ...] = (*POINT_BASELINES, "empirical_quantiles")


def forecast_baseline(
    name: str,
    history: History,
    horizon: int,
    cfg: BaselinesConfig,
    quantiles: tuple[float, ...],
) -> Forecast:
    """Run one baseline by name."""
    if name == "empirical_quantiles":
        return empirical_quantiles(history, horizon, cfg, quantiles)
    if name not in POINT_BASELINES:
        raise ValueError(f"unknown baseline {name!r}; choose from {', '.join(ALL_BASELINES)}")
    return POINT_BASELINES[name](history, horizon, cfg)
