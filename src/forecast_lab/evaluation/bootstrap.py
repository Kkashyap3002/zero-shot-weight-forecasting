"""Paired bootstrap over series for WRMSSE, WSPL and item x store RMSSE (Phase 10, D-063).

A resample draws the item x store series with replacement. Every aggregation level is then
rebuilt from the resampled series (a series drawn twice counts twice in its store, state and the
total), with scales and weights recomputed exactly as :class:`WindowScorer` does, and every model
is scored on the same resample, so differences between models are paired.

Rebuilding the levels does not need the long data frame: a resample only changes how many times
each series counts, so each aggregate is a count-weighted sum of per-series panels. That makes a
resample take a fraction of a second. With every count equal to 1 the result equals
:class:`WindowScorer` exactly (tested).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast_lab.evaluation.metrics import KEYS, quantile_col, recent_value


def _panel(frame: pd.DataFrame, ids: pd.Index, days: pd.DatetimeIndex, col: str) -> tuple:
    """``(values, present)`` arrays of shape ``(len(ids), len(days))``; absent cells are 0."""
    rows = ids.get_indexer(frame["unique_id"].astype(str))
    cols = days.get_indexer(frame["ds"])
    if (rows < 0).any() or (cols < 0).any():
        raise ValueError("rows outside the panel's series or days")
    values = np.zeros((len(ids), len(days)))
    present = np.zeros((len(ids), len(days)), dtype=bool)
    values[rows, cols] = frame[col].to_numpy(dtype="float64")
    present[rows, cols] = True
    return values, present


@dataclass
class _Level:
    order: np.ndarray  # series sorted by group
    starts: np.ndarray  # first position of each group in ``order``


def _sum_groups(level: _Level, matrix: np.ndarray) -> np.ndarray:
    return np.add.reduceat(matrix[level.order], level.starts, axis=0)


def _naive_scale(values: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Mean squared change between consecutive present days, per row (NaN if < 2 days)."""
    days = np.arange(values.shape[1])
    last = np.maximum.accumulate(np.where(present, days, -1), axis=1)
    prev = np.concatenate([np.full((values.shape[0], 1), -1), last[:, :-1]], axis=1)
    valid = present & (prev >= 0)
    change = values - np.take_along_axis(values, np.clip(prev, 0, None), axis=1)
    count = valid.sum(axis=1)
    total = np.where(valid, change**2, 0.0).sum(axis=1)
    return np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)


def _weighted(values: np.ndarray, weights: np.ndarray, ok: np.ndarray) -> float:
    """The scorer's weighted mean: normalise weights over usable rows; equal if they sum to 0."""
    w = weights[ok]
    total = w.sum()
    if not ok.any():
        return float("nan")
    share = w / total if total > 0 else np.full(len(w), 1 / len(w))
    return float((share * values[ok]).sum())


class HierarchyBootstrap:
    """Precomputed panels of one window; scores many resamples of many models quickly."""

    def __init__(
        self,
        train: pd.DataFrame,
        actual: pd.DataFrame,
        levels: tuple[tuple[str, ...], ...],
        horizon: int,
    ) -> None:
        """Build the panels.

        Args:
            train: History up to the origin (as given to :class:`WindowScorer`).
            actual: Scored rows (excluded days already removed), e.g. ``scorer.actual``.
            levels: Aggregation levels, as for the scorer.
            horizon: Days of recent history behind the weights.
        """
        train = train.assign(unique_id=train["unique_id"].astype(str))
        self.ids = pd.Index(sorted(train["unique_id"].unique()))
        days = pd.DatetimeIndex(sorted(train["ds"].unique()))
        self.y, self.present = _panel(train, self.ids, days, "y")
        base = recent_value(train, horizon)
        value = base.groupby("unique_id")["_value"].sum()
        self.value = value.reindex(self.ids).fillna(0.0).to_numpy()
        self.actual = actual.assign(unique_id=actual["unique_id"].astype(str))
        self.test_days = pd.DatetimeIndex(sorted(self.actual["ds"].unique()))
        _, self.test_present = _panel(self.actual, self.ids, self.test_days, "y")
        keys = sorted({k for lv in levels for k in lv if k != "unique_id"})
        attrs = train.groupby("unique_id")[keys].first().reindex(self.ids) if keys else None
        self.levels: dict[tuple[str, ...], _Level] = {}
        for lv in levels:
            if not lv:
                codes = np.zeros(len(self.ids), dtype=int)
            elif lv == ("unique_id",):
                codes = np.arange(len(self.ids))
            else:
                codes = pd.MultiIndex.from_frame(attrs[list(lv)].astype(str)).factorize()[0]
            order = np.argsort(codes, kind="stable")
            sorted_codes = codes[order]
            starts = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
            self.levels[lv] = _Level(order, starts)

    @property
    def n_series(self) -> int:
        """Number of item x store series that are resampled."""
        return len(self.ids)

    def errors(self, forecast: pd.DataFrame) -> np.ndarray:
        """``y - y_hat`` on the scored cells as a ``(series, test days)`` panel.

        Raises:
            ValueError: If the forecast does not cover every scored row.
        """
        fc = forecast[[*KEYS, "y_hat"]].astype({"unique_id": str})
        merged = self.actual[[*KEYS, "y"]].merge(fc, on=KEYS, how="left", validate="one_to_one")
        if merged["y_hat"].isna().any():
            raise ValueError("forecast misses scored rows")
        err, _ = _panel(
            merged.assign(e=merged["y"] - merged["y_hat"]), self.ids, self.test_days, "e"
        )
        return err

    def wrmsse(
        self, counts: np.ndarray, errors: dict[str, np.ndarray]
    ) -> dict[str, tuple[float, dict[tuple[str, ...], float]]]:
        """WRMSSE of every model when series ``i`` counts ``counts[i]`` times.

        Returns:
            ``{model: (wrmsse, {level: score})}``.
        """
        c = np.asarray(counts, dtype="float64")
        used = c > 0
        out: dict[str, dict[tuple[str, ...], float]] = {m: {} for m in errors}
        for lv, level in self.levels.items():
            agg_y = _sum_groups(level, c[:, None] * self.y)
            agg_present = _sum_groups(level, (used[:, None] & self.present).astype(np.int32)) > 0
            scale = _naive_scale(agg_y, agg_present)
            weight = _sum_groups(level, (c * self.value)[:, None])[:, 0]
            test_present = (
                _sum_groups(level, (used[:, None] & self.test_present).astype(np.int32)) > 0
            )
            n_test = test_present.sum(axis=1)
            ok = np.isfinite(scale) & (scale > 0) & (n_test > 0)
            for model, err in errors.items():
                agg_e = _sum_groups(level, c[:, None] * err)
                sq = np.where(test_present, agg_e**2, 0.0).sum(axis=1)
                mse = np.divide(sq, n_test, out=np.full(len(sq), np.nan), where=n_test > 0)
                rmsse = np.sqrt(np.divide(mse, scale, out=np.full(len(sq), np.nan), where=ok))
                out[model][lv] = _weighted(rmsse, weight, ok)
        return {m: (float(np.mean(list(v.values()))), v) for m, v in out.items()}


def per_series_terms(
    scored: pd.DataFrame, ids: pd.Index, quantiles: tuple[float, ...], scale_abs: pd.Series
) -> np.ndarray:
    """Scaled pinball loss per series (the terms WSPL averages), aligned to ``ids``.

    Args:
        scored: Scored rows with ``y`` and the quantile columns.
        ids: Series order (e.g. :attr:`HierarchyBootstrap.ids`).
        quantiles: Quantile levels.
        scale_abs: Mean absolute day-to-day change per series (``stats.bottom_abs["scale"]``).
    """
    from forecast_lab.evaluation.metrics import pinball

    y = scored["y"].to_numpy(dtype="float64")
    loss = np.mean(
        [pinball(y, scored[quantile_col(q)].to_numpy(dtype="float64"), q) for q in quantiles],
        axis=0,
    )
    per = pd.Series(loss).groupby(scored["unique_id"].astype(str).to_numpy()).mean()
    scale = scale_abs.where(scale_abs > 0)
    return (per / scale.reindex(per.index)).reindex(ids).to_numpy(dtype="float64")


def weighted_mean(values: np.ndarray, weights: np.ndarray, counts: np.ndarray) -> float:
    """Weighted mean over series counted ``counts`` times, skipping NaN values."""
    c = np.asarray(counts, dtype="float64")
    ok = np.isfinite(values) & (c > 0)
    return _weighted(values, c * weights, ok)


def resample_counts(rng: np.random.Generator, n: int) -> np.ndarray:
    """How often each of ``n`` series is drawn in one resample with replacement."""
    return np.bincount(rng.integers(0, n, size=n), minlength=n)


def interval(diffs: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap differences."""
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(diffs, [tail, 100 - tail])
    return float(lo), float(hi)
