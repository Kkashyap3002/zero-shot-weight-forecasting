"""Split conformal quantiles for any point or quantile forecast (Phase 9).

The idea: don't model the error distribution, measure it. A model's residuals on earlier
windows, whose actuals were known before the forecast origin, say how far off it tends to
be; adding their empirical quantiles to a new forecast gives quantiles that are calibrated
if future errors behave like past ones.

Three refinements make this work on M5 (D-058):

* **Scale.** Residuals are divided by a per-series scale computed from history before each
  window's origin, pooled, and multiplied back. Without it a big seller and a slow mover
  would share one error distribution.
* **Groups.** Quantiles are taken separately per forecast week (or day), because errors grow
  with the horizon.
* **Signed, per quantile.** Each target quantile ``q`` gets its own offset, the ``q``-th
  order statistic of the signed residuals, so intervals can be asymmetric (demand spikes up,
  but cannot fall below zero). Results are clipped at 0 and sorted, so quantiles never cross.

Two ways to choose the base each offset is added to:

* ``"point"``: every quantile starts from the point forecast ``y_hat`` (split conformal).
* ``"cqr"``: each quantile starts from the model's own quantile at that level, interpolated
  between its native quantile columns and held flat beyond them (conformalized quantile
  regression). Only for models that output quantiles (TimesFM's deciles).

With ``"point"`` and no scaling this is the textbook split conformal method; everything else
is a refinement chosen on validation windows and checked once on the test window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from forecast_lab.evaluation.metrics import quantile_col

Scale = Literal["none", "sqrt_mean", "mean"]
Grouping = Literal["none", "week", "day"]
Base = Literal["point", "cqr"]

SCALES: tuple[str, ...] = ("none", "sqrt_mean", "mean")
GROUPINGS: tuple[str, ...] = ("none", "week", "day")
BASES: tuple[str, ...] = ("point", "cqr")
WEEK_DAYS = 7


@dataclass(frozen=True)
class ConformalSpec:
    """How residuals are scaled and grouped, and what the offsets are added to."""

    scale: Scale = "mean"
    grouping: Grouping = "week"
    base: Base = "point"

    def __post_init__(self) -> None:
        """Reject unknown options early (a typo would otherwise fail deep in a run)."""
        for value, allowed in (
            (self.scale, SCALES),
            (self.grouping, GROUPINGS),
            (self.base, BASES),
        ):
            if value not in allowed:
                raise ValueError(f"{value!r} is not one of {allowed}")

    @property
    def label(self) -> str:
        """Short name for tables, e.g. ``"point/mean/week"``."""
        return f"{self.base}/{self.scale}/{self.grouping}"


# ---------------------------------------------------------------- inputs known at the origin


def series_scale(
    train: pd.DataFrame, horizon: int, how: Scale, floor: float | None = None
) -> pd.Series:
    """Per-series scale from the last ``horizon`` days before the origin.

    ``"mean"`` is mean daily demand, ``"sqrt_mean"`` its square root (Poisson-like errors grow
    with the square root of the level), ``"none"`` is 1 for every series. The floor (default
    ``1 / horizon``, one unit per window) keeps series with no recent sales from dividing by
    zero; ``"sqrt_mean"`` floors the mean before taking the root.

    Args:
        train: History up to the origin (``unique_id``, ``ds``, ``y``); never later days.
        horizon: Days of recent history used.
        how: Scale type.
        floor: Smallest mean allowed.

    Returns:
        Scale indexed by ``unique_id`` (as ``str``).
    """
    ids = train["unique_id"].astype(str)
    if how == "none":
        return pd.Series(1.0, index=pd.Index(ids.unique(), name="unique_id"), name="scale")
    floor = 1.0 / horizon if floor is None else floor
    if floor <= 0:
        raise ValueError("floor must be positive")
    recent = train["ds"] > train["ds"].max() - pd.Timedelta(days=horizon)
    mean = train.loc[recent, "y"].groupby(ids[recent], observed=True).mean()
    mean = mean.reindex(ids.unique()).fillna(0.0).clip(lower=floor)
    out = np.sqrt(mean) if how == "sqrt_mean" else mean
    out.index.name = "unique_id"
    return out.astype("float64").rename("scale")


def horizon_group(ds: pd.Series, test_start: pd.Timestamp, grouping: Grouping) -> np.ndarray:
    """Group id of each forecast day: 0 for all (``"none"``), the week or the day index."""
    day = (pd.to_datetime(ds) - test_start).dt.days.to_numpy()
    if (day < 0).any():
        raise ValueError("forecast days before the window start")
    if grouping == "none":
        return np.zeros(len(day), dtype=int)
    return day // WEEK_DAYS if grouping == "week" else day


def native_levels(forecast: pd.DataFrame) -> list[float]:
    """Quantile levels the forecast already has (``q0.1`` ... columns), sorted."""
    levels = []
    for col in forecast.columns:
        if col.startswith("q"):
            try:
                levels.append(float(col[1:]))
            except ValueError:
                continue
    return sorted(levels)


def base_values(
    forecast: pd.DataFrame, quantiles: tuple[float, ...], base: Base
) -> dict[float, np.ndarray]:
    """What each target quantile's offset is added to.

    ``"point"``: ``y_hat`` for every quantile. ``"cqr"``: the model's own quantile at that
    level, linearly interpolated between its native levels and held flat outside them.

    Raises:
        ValueError: For ``"cqr"`` when the forecast has no quantile columns.
    """
    if base == "point":
        point = forecast["y_hat"].to_numpy(dtype="float64")
        return {q: point for q in quantiles}
    levels = native_levels(forecast)
    if not levels:
        raise ValueError("'cqr' needs a forecast with quantile columns")
    grid = np.column_stack([forecast[quantile_col(q)].to_numpy(dtype="float64") for q in levels])
    grid = np.sort(grid, axis=1)  # tolerate crossing native quantiles
    out = {}
    for q in quantiles:
        hi = int(np.searchsorted(levels, q))
        if hi == 0:
            out[q] = grid[:, 0]
        elif hi == len(levels):
            out[q] = grid[:, -1]
        else:
            lo_q, hi_q = levels[hi - 1], levels[hi]
            t = (q - lo_q) / (hi_q - lo_q)
            out[q] = (1 - t) * grid[:, hi - 1] + t * grid[:, hi]
    return out


# ---------------------------------------------------------------- calibration


def scaled_residuals(
    forecast: pd.DataFrame,
    actual: pd.DataFrame,
    scale: pd.Series,
    test_start: pd.Timestamp,
    quantiles: tuple[float, ...],
    spec: ConformalSpec,
) -> pd.DataFrame:
    """Residuals of one calibration window: ``group`` and one column per target quantile.

    Each column holds ``(y - base_q) / scale`` for the rows that are scored (``actual``
    already has excluded days removed), so it uses only that window's actuals.
    """
    keys = ["unique_id", "ds"]
    value_cols = ["y_hat", *(quantile_col(q) for q in native_levels(forecast))]
    fc = forecast[[*keys, *value_cols]].astype({"unique_id": str})
    merged = (
        actual[[*keys, "y"]]
        .astype({"unique_id": str})
        .merge(fc, on=keys, how="inner", validate="one_to_one")
    )
    if len(merged) != len(actual):
        raise ValueError(f"forecast covers {len(merged):,} of {len(actual):,} scored rows")
    s = scale.reindex(merged["unique_id"]).to_numpy(dtype="float64")
    if np.isnan(s).any():
        raise ValueError("some scored series have no scale")
    y = merged["y"].to_numpy(dtype="float64")
    bases = base_values(merged, quantiles, spec.base)
    out = pd.DataFrame({"group": horizon_group(merged["ds"], test_start, spec.grouping)})
    for q in quantiles:
        out[quantile_col(q)] = (y - bases[q]) / s
    return out


def conformal_quantile(residuals: np.ndarray, q: float) -> float:
    """Finite-sample conformal order statistic of ``residuals`` for level ``q``.

    Upper levels (``q >= 0.5``) take the ``ceil((n + 1) q)``-th smallest value, lower levels
    the ``floor((n + 1) q)``-th, so ``P(y <= upper) >= q`` and ``P(y < lower) <= q`` hold for
    exchangeable errors. Indices past either end take the most extreme residual.
    """
    r = np.sort(np.asarray(residuals, dtype="float64"))
    n = len(r)
    if n == 0:
        raise ValueError("no residuals")
    k = math.ceil((n + 1) * q) if q >= 0.5 else math.floor((n + 1) * q)
    return float(r[min(max(k, 1), n) - 1])


@dataclass
class Calibration:
    """Offsets per (group, quantile), learned from earlier windows' residuals."""

    spec: ConformalSpec
    quantiles: tuple[float, ...]
    offsets: pd.DataFrame  # index group, one column per quantile
    pooled: pd.Series  # all groups together: used for a group calibration never saw
    n_residuals: int

    @classmethod
    def fit(
        cls, residuals: list[pd.DataFrame], quantiles: tuple[float, ...], spec: ConformalSpec
    ) -> Calibration:
        """Pool residual frames (from :func:`scaled_residuals`) and take the order statistics.

        Raises:
            ValueError: With no residuals.
        """
        frame = pd.concat(residuals, ignore_index=True) if residuals else pd.DataFrame()
        if frame.empty:
            raise ValueError("calibration needs at least one residual")
        pairs = [(quantile_col(q), q) for q in quantiles]
        offsets = pd.DataFrame(
            {
                c: frame.groupby("group")[c].agg(lambda r, q=q: conformal_quantile(r.to_numpy(), q))
                for c, q in pairs
            }
        )
        pooled = pd.Series({c: conformal_quantile(frame[c].to_numpy(), q) for c, q in pairs})
        return cls(spec, quantiles, offsets, pooled, len(frame))

    def apply(
        self, forecast: pd.DataFrame, scale: pd.Series, test_start: pd.Timestamp
    ) -> pd.DataFrame:
        """Quantile forecast: ``base_q + scale * offset_q``, clipped at 0, sorted per row.

        The point forecast ``y_hat`` is kept; native quantile columns are replaced by the
        target quantiles. ``scale`` must come from history before ``test_start``.
        """
        out = forecast.astype({"unique_id": str}).reset_index(drop=True)
        s = scale.reindex(out["unique_id"]).to_numpy(dtype="float64")
        if np.isnan(s).any():
            raise ValueError("some forecast series have no scale")
        bases = base_values(out, self.quantiles, self.spec.base)
        groups = horizon_group(out["ds"], test_start, self.spec.grouping)
        cols = [quantile_col(q) for q in self.quantiles]
        table = self.offsets.reindex(np.unique(groups))
        table = table.fillna(self.pooled)  # groups the calibration windows never had
        offsets = table.loc[groups, cols].to_numpy()
        values = np.column_stack([bases[q] for q in self.quantiles]) + s[:, None] * offsets
        values = np.sort(np.clip(values, 0.0, None), axis=1)
        out = out.drop(columns=[quantile_col(q) for q in native_levels(out)])
        return out.assign(**{c: values[:, i] for i, c in enumerate(cols)})


def quantile_hits(scored: pd.DataFrame, quantiles: tuple[float, ...]) -> dict[float, float]:
    """Share of actuals at or below each quantile forecast (ideal: the level itself)."""
    y = scored["y"].to_numpy(dtype="float64")
    return {
        q: float(np.mean(y <= scored[quantile_col(q)].to_numpy(dtype="float64"))) for q in quantiles
    }
