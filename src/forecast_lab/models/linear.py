"""Phase 7a: a global linear model from the last ``L`` days to the next ``H`` days.

**Why this exists next to DLinear.** DLinear splits the input window into a trend (a moving
average) and a remainder, maps each with its own linear layer and adds the two outputs. The
moving average is itself a linear map ``M``, so the whole model is::

    y_hat = W_s (I - M) x + W_t M x + b  =  A x + b,   with  A = W_s (I - M) + W_t M

Every ``A`` can be written this way (take ``W_s = W_t = A``), so DLinear and a plain linear map
from ``L`` days to ``H`` days can represent exactly the same forecasts. With a squared-error loss
the best such map has a closed form: a ridge regression. This module fits it directly, which
gives step 7b a reference: if gradient-trained DLinear does worse than this, its training is
the problem, not its architecture.

**Scaling.** Each input window is divided by its own mean (``level``) and the forecast is
multiplied back. One set of weights then serves series selling 0.2 or 40 units a day. A window
whose mean is 0 is forecast as 0. Days before a series launched are filled with the mean of
its live days in the window, so they look "average" after scaling.

**Leakage.** :func:`normal_equations` reads the panel only up to the ``origin`` column: every
training sample is an (input, target) pair whose 28 target days end on or before the origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

TINY = 1e-9
Weighting = Literal["none", "level"]


# ---------------------------------------------------------------- DLinear, written as one matrix


def moving_average_matrix(length: int, kernel: int) -> np.ndarray:
    """Matrix ``M`` with ``M @ x`` = DLinear's trend of a window ``x`` of ``length`` days.

    DLinear pads both ends by repeating the first and last value ``(kernel - 1) // 2`` times
    and then takes a centred moving average, so the trend has the same length as the input.

    Raises:
        ValueError: If ``kernel`` is even (the reference implementation uses odd kernels).
    """
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError(f"kernel must be a positive odd number, got {kernel}")
    pad = (kernel - 1) // 2
    m = np.zeros((length, length))
    for t in range(length):
        for j in range(t - pad, t + pad + 1):
            m[t, min(max(j, 0), length - 1)] += 1.0 / kernel
    return m


def dlinear_as_linear(
    w_seasonal: np.ndarray,
    w_trend: np.ndarray,
    b_seasonal: np.ndarray,
    b_trend: np.ndarray,
    kernel: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse DLinear's two layers into one ``(coef, intercept)`` pair.

    Args:
        w_seasonal: ``(H, L)`` weight of the remainder layer (PyTorch ``nn.Linear`` layout).
        w_trend: ``(H, L)`` weight of the trend layer.
        b_seasonal: ``(H,)`` bias of the remainder layer.
        b_trend: ``(H,)`` bias of the trend layer.
        kernel: Moving-average kernel.

    Returns:
        ``coef`` of shape ``(L, H)`` and ``intercept`` of shape ``(H,)`` with
        ``x @ coef + intercept`` equal to DLinear's output for an input row ``x``.
    """
    length = w_seasonal.shape[1]
    m = moving_average_matrix(length, kernel)
    a = w_seasonal @ (np.eye(length) - m) + w_trend @ m
    return a.T, b_seasonal + b_trend


# ---------------------------------------------------------------- scaling


def scale_inputs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill missing days and divide each window by its mean.

    Args:
        x: ``(m, L)`` input windows; NaN marks days before the series was live.

    Returns:
        ``(scaled, level)``. ``level`` is the mean of the live days (NaN if none). Rows with a
        level of (almost) 0 or NaN are all zeros in ``scaled``.
    """
    live = ~np.isnan(x)
    n_live = live.sum(axis=1)
    total = np.where(live, x, 0.0).sum(axis=1)
    level = np.where(n_live > 0, total / np.maximum(n_live, 1), np.nan)
    filled = np.where(live, x, level[:, None])
    ok = np.isfinite(level) & (level > TINY)
    safe = np.where(ok, level, 1.0)
    scaled = np.where(ok[:, None], filled / safe[:, None], 0.0)
    return scaled, level


# ---------------------------------------------------------------- fitting


@dataclass
class NormalEquations:
    """Sufficient statistics of a weighted least-squares fit with an intercept column.

    ``xtx`` is ``(L + 1, L + 1)`` and ``xty`` is ``(L + 1, H)``; the last column is the
    intercept. Built once, they give the solution for any ridge strength.
    """

    xtx: np.ndarray
    xty: np.ndarray
    weight_sum: float
    n_samples: int
    yty: np.ndarray | None = None  # (H,) weighted sum of squared scaled targets

    def mean_loss(self, coef: np.ndarray, intercept: np.ndarray) -> float:
        """Weighted mean squared error on the scaled scale over all windows, for any weights.

        Uses ``sum w (t - x b)^2 = t't - 2 b'X't + b'X'X b`` per forecast day, so a model
        trained some other way (DLinear) can be compared with the closed-form optimum on
        exactly the same windows without passing over the data again.

        Raises:
            ValueError: If the equations were built without ``yty``.
        """
        if self.yty is None:
            raise ValueError("these normal equations have no yty; rebuild them")
        beta = np.vstack([coef, intercept[None, :]])
        sse = self.yty - 2 * np.einsum("ij,ij->j", beta, self.xty)
        sse = sse + np.einsum("ij,ik,kj->j", beta, self.xtx, beta)
        return float(sse.sum() / (self.weight_sum * coef.shape[1]))


@dataclass(frozen=True)
class LinearModel:
    """Fitted map from a scaled ``lookback``-day window to the scaled next ``horizon`` days."""

    coef: np.ndarray  # (L, H)
    intercept: np.ndarray  # (H,)

    @property
    def lookback(self) -> int:
        """Input days."""
        return self.coef.shape[0]

    @property
    def horizon(self) -> int:
        """Forecast days."""
        return self.coef.shape[1]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Forecast in units for raw input windows ``x`` of shape ``(m, L)``.

        Rows with no live day or a zero mean are forecast as 0. Negative forecasts are
        clipped to 0 (sales and energy use cannot be negative).
        """
        scaled, level = scale_inputs(x)
        out = (scaled @ self.coef + self.intercept) * np.nan_to_num(level, nan=0.0)[:, None]
        return np.maximum(out, 0.0)


def training_origins(origin: int, lookback: int, horizon: int, train_days: int) -> range:
    """Columns that may end an input window in training.

    An input window ending at ``o`` covers ``o - lookback + 1 .. o`` and its target covers
    ``o + 1 .. o + horizon``. Every target day must be on or before ``origin`` and inside the
    last ``train_days`` days; every input day must be inside the panel.

    Raises:
        ValueError: If no window fits.
    """
    first = max(lookback - 1, origin - train_days)
    last = origin - horizon
    if last < first:
        raise ValueError(
            f"not enough history: lookback {lookback} + horizon {horizon} needs more than "
            f"{origin + 1} days"
        )
    return range(first, last + 1)


def holdout_split(
    origin: int, lookback: int, horizon: int, train_days: int
) -> tuple[range, range, range]:
    """Origins for gradient training with early stopping (Phase 7b).

    Returns:
        ``(stage1, holdout, full)``. ``holdout`` is the one origin whose ``horizon`` target days
        are the last known days (``origin - horizon + 1 .. origin``). ``stage1`` holds every
        training origin whose targets end before those days, so the two never share a target
        day. ``full`` is :func:`training_origins` (targets up to the origin), used for the refit.

    Raises:
        ValueError: If no stage-1 origin is left.
    """
    full = training_origins(origin, lookback, horizon, train_days)
    stage1 = range(full.start, full.stop - horizon)
    if len(stage1) == 0:
        raise ValueError("not enough history for a holdout window before the origin")
    holdout = range(origin - horizon, origin - horizon + 1)
    return stage1, holdout, full


def normal_equations(
    y: np.ndarray,
    origin: int,
    lookback: int,
    horizon: int,
    train_days: int,
    min_live_days: int,
    weighting: Weighting = "none",
    chunk_rows: int = 20_000,
) -> NormalEquations:
    """Accumulate ``X'WX`` and ``X'WY`` over all training windows, chunk by chunk.

    Args:
        y: ``(n, days)`` panel; NaN = not live. Columns after ``origin`` are never read.
        origin: Column of the last known day.
        lookback: Input days ``L``.
        horizon: Forecast days ``H``.
        train_days: Target days used for training, counted back from the origin.
        min_live_days: A window needs at least this many live input days.
        weighting: ``"none"`` gives every window the same weight on the scaled scale;
            ``"level"`` weights each window by its mean, so bigger series count more.
        chunk_rows: Windows per chunk (bounds memory).

    Raises:
        ValueError: If no usable training window exists.
    """
    origins = training_origins(origin, lookback, horizon, train_days)
    known = y[:, : origin + 1]  # the only part of the panel this function may read
    windows = np.lib.stride_tricks.sliding_window_view(known, lookback + horizon, axis=1)
    first, last = origins.start - lookback + 1, origins.stop - 1 - lookback + 1
    windows = windows[:, first : last + 1]  # (n, n_origins, L + H)

    n_series, n_origins = windows.shape[:2]
    per_chunk = max(1, chunk_rows // n_origins)
    xtx = np.zeros((lookback + 1, lookback + 1))
    xty = np.zeros((lookback + 1, horizon))
    yty = np.zeros(horizon)
    weight_sum, n_samples = 0.0, 0

    for start in range(0, n_series, per_chunk):
        block = windows[start : start + per_chunk].reshape(-1, lookback + horizon)
        x, t = block[:, :lookback], block[:, lookback:]
        keep = np.isfinite(t).all(axis=1) & ((~np.isnan(x)).sum(axis=1) >= min_live_days)
        if not keep.any():
            continue
        scaled, level = scale_inputs(x[keep])
        usable = np.isfinite(level) & (level > TINY)
        if not usable.any():
            continue
        scaled, level, target = scaled[usable], level[usable], t[keep][usable]
        design = np.hstack([scaled, np.ones((len(scaled), 1))])
        w = level if weighting == "level" else np.ones(len(scaled))
        weighted = design * w[:, None]
        scaled_target = target / level[:, None]
        xtx += weighted.T @ design
        xty += weighted.T @ scaled_target
        yty += (w[:, None] * scaled_target**2).sum(axis=0)
        weight_sum += float(w.sum())
        n_samples += len(scaled)

    if n_samples == 0:
        raise ValueError("no training window has enough live days and a non-zero level")
    return NormalEquations(xtx=xtx, xty=xty, weight_sum=weight_sum, n_samples=n_samples, yty=yty)


def solve(eq: NormalEquations, alpha: float) -> LinearModel:
    """Ridge solution for strength ``alpha`` (the intercept is not penalised).

    The equations are divided by the total weight first, so ``alpha`` means the same for
    datasets with different numbers of windows.

    Raises:
        ValueError: If ``alpha`` is not positive.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive (the inputs are highly collinear)")
    lookback = eq.xtx.shape[0] - 1
    a = eq.xtx / eq.weight_sum
    a[np.arange(lookback), np.arange(lookback)] += alpha
    beta = np.linalg.solve(a, eq.xty / eq.weight_sum)
    return LinearModel(coef=beta[:lookback], intercept=beta[lookback])


def input_windows(y: np.ndarray, origin: int, lookback: int) -> np.ndarray:
    """The last ``lookback`` days up to and including ``origin`` for every series.

    Days before the panel starts are NaN (treated as not live).
    """
    first = origin - lookback + 1
    if first >= 0:
        return y[:, first : origin + 1].copy()
    pad = np.full((y.shape[0], -first), np.nan)
    return np.hstack([pad, y[:, : origin + 1]])


def fill_excluded_days(
    y: np.ndarray, dates: pd.DatetimeIndex, exclude_mmdd: tuple[str, ...]
) -> np.ndarray:
    """Replace excluded month-days (M5: Christmas, stores closed) with the value 7 days earlier.

    The day is still not scored (D-026). Filling it keeps a one-day closure from pulling the
    mean of an input window down or teaching the model a zero that is not demand.

    Args:
        y: ``(n, days)`` panel.
        dates: ``(days,)`` dates of the columns.
        exclude_mmdd: Month-days such as ``("12-25",)``.

    Returns:
        A copy of ``y`` with those columns filled where a column 7 days earlier exists.
    """
    out = y.copy()
    if not exclude_mmdd:
        return out
    mmdd = np.asarray(dates.strftime("%m-%d"))
    for col in np.flatnonzero(np.isin(mmdd, list(exclude_mmdd))):
        if col >= 7:
            out[:, col] = out[:, col - 7]
    return out


# ---------------------------------------------------------------- windows for gradient training


def sample_index(
    y: np.ndarray,
    origins: range,
    lookback: int,
    horizon: int,
    min_live_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Every usable (series, origin) pair, with the same rules as :func:`normal_equations`.

    A pair is usable when all ``horizon`` target days are live, at least ``min_live_days``
    input days are live, and the input mean is above 0. Only columns up to
    ``origins.stop - 1 + horizon`` are read.

    Returns:
        ``(series, origin)`` arrays of equal length, series-major.
    """
    if len(origins) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    last = origins.stop - 1 + horizon
    known = y[:, : last + 1]
    live = ~np.isnan(known)
    filled = np.where(live, known, 0.0)
    zero = np.zeros((len(y), 1))
    c_live = np.hstack([zero, np.cumsum(live, axis=1)])
    c_sum = np.hstack([zero, np.cumsum(filled, axis=1)])
    o = np.asarray(origins)
    n_live = c_live[:, o + 1] - c_live[:, o - lookback + 1]
    total = c_sum[:, o + 1] - c_sum[:, o - lookback + 1]
    target_live = c_live[:, o + 1 + horizon] - c_live[:, o + 1]
    level = np.where(n_live > 0, total / np.maximum(n_live, 1), 0.0)
    ok = (target_live == horizon) & (n_live >= min_live_days) & (level > TINY)
    series, k = np.nonzero(ok)
    return series.astype(np.int64), o[k].astype(np.int64)


def gather_windows(
    y: np.ndarray, series: np.ndarray, origins: np.ndarray, lookback: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Inputs ``(m, L)`` and targets ``(m, H)`` for the given (series, origin) pairs."""
    cols = origins[:, None] + np.arange(-lookback + 1, horizon + 1)[None, :]
    block = y[series[:, None], cols]
    return block[:, :lookback], block[:, lookback:]
