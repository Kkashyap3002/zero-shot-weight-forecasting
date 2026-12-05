"""Forecast metrics, fixed before any model exists (Phase 4).

Why these metrics (see ``docs/eda_findings.md``, finding 8): 92% of M5 series are
intermittent or lumpy, so many actual values are zero. Percentage errors such as MAPE
divide by the actual value and break on zeros. Every metric here is *scaled* instead:
the error is divided by how much the series moves from one day to the next in its own
history. A score of 1.0 means "as wrong as a naive day-to-day guess would typically be",
so series of very different sizes can be averaged fairly.

* **WRMSSE** (point forecasts, the M5 accuracy metric): RMSSE per series at each
  aggregation level, weighted by recent dollar sales, then averaged over levels. Big
  sellers and the store/state totals a planner looks at count the most.
* **WSPL** (quantile forecasts, the M5 uncertainty metric): pinball loss per quantile,
  scaled by the mean absolute day-to-day change, weighted the same way. Scored on
  item x store series only: unlike point forecasts, quantiles can't simply be summed up
  the hierarchy.
* **Interval coverage and width**: how often actuals land inside each central interval,
  compared with the promised level. A 95% interval that holds 80% of actuals is broken,
  however good it looks otherwise.

Scales and weights use the training part of each window only, never the days being scored.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from forecast_lab.config import BacktestConfig
from forecast_lab.evaluation.splits import check_forecast, drop_excluded_days

KEYS = ["unique_id", "ds"]


def quantile_col(q: float) -> str:
    """Column name for a quantile forecast, e.g. ``0.025 -> "q0.025"``."""
    return f"q{q:g}"


def level_name(keys: tuple[str, ...]) -> str:
    """``() -> "total"``, ``("state_id", "cat_id") -> "state_id+cat_id"``."""
    return "+".join(keys) if keys else "total"


def level_metric(name: str) -> str:
    """MLflow-safe metric key for a level: ``"state_id+cat_id" -> "rmsse_state_id__cat_id"``.

    MLflow allows only letters, digits and ``_ - . : /`` and spaces in metric names.
    """
    return "rmsse_" + name.replace("+", "__")


# ---------------------------------------------------------------- building blocks


def naive_scale(train: pd.DataFrame, how: Literal["squared", "absolute"]) -> pd.Series:
    """Mean squared (or absolute) day-to-day change of ``y`` per series, over its history.

    History starts at launch (Phase 2 dropped earlier rows), close to M5's rule of
    starting at the first non-zero sale.
    """
    ordered = train.sort_values(["unique_id", "ds"])
    change = ordered.groupby("unique_id", observed=True)["y"].diff()
    change = change**2 if how == "squared" else change.abs()
    return change.groupby(ordered["unique_id"], observed=True).mean()


def aggregate(df: pd.DataFrame, keys: tuple[str, ...], cols: list[str]) -> pd.DataFrame:
    """Sum ``cols`` per (group, day); the group label goes in ``unique_id``."""
    if not keys:
        out = df.groupby("ds", observed=True)[cols].sum().reset_index()
        out.insert(0, "unique_id", "total")
        return out
    if keys == ("unique_id",):
        return df[["unique_id", "ds", *cols]].assign(unique_id=lambda d: d["unique_id"].astype(str))
    out = df.groupby([*keys, "ds"], observed=True)[cols].sum().reset_index()
    label = out[keys[0]].astype(str)
    for key in keys[1:]:
        label = label + "/" + out[key].astype(str)
    return out.drop(columns=list(keys)).assign(unique_id=label)[["unique_id", "ds", *cols]]


def recent_value(train: pd.DataFrame, horizon: int) -> pd.Series:
    """Per-row weight base over the last ``horizon`` training days.

    Dollar sales (``y x sell_price``) when prices exist, as in M5; otherwise units.
    """
    recent = train.loc[train["ds"] > train["ds"].max() - pd.Timedelta(days=horizon)]
    if "sell_price" in recent.columns:
        value = recent["y"] * recent["sell_price"].fillna(0.0)
    else:
        value = recent["y"]
    return recent.assign(_value=value.astype("float64"))


def pinball(y: np.ndarray, pred: np.ndarray, q: float) -> np.ndarray:
    """Pinball (quantile) loss per point: under-forecasts cost ``q``, over-forecasts ``1-q``."""
    diff = y - pred
    return np.maximum(q * diff, (q - 1) * diff)


# ---------------------------------------------------------------- per-window constants


@dataclass
class WindowStats:
    """Everything about a window that does not depend on the model: scales and weights.

    Computed once per window from the training history, then reused for every model, so
    scoring a forecast only touches the (small) scored period.
    """

    levels: dict[tuple[str, ...], pd.DataFrame]  # per level: index unique_id, scale, weight
    bottom_abs: pd.DataFrame  # index unique_id: absolute scale and weight (for WSPL)

    @classmethod
    def from_train(
        cls, train: pd.DataFrame, levels: tuple[tuple[str, ...], ...], horizon: int
    ) -> WindowStats:
        """Compute scales (from all history) and weights (from the last ``horizon`` days)."""
        needed = {key for keys in levels for key in keys}
        missing = sorted(needed - set(train.columns))
        if missing:
            raise ValueError(f"levels need columns {missing}, which the data does not have")
        base = recent_value(train, horizon)
        per_level = {}
        for keys in levels:
            scale = naive_scale(aggregate(train, keys, ["y"]), "squared").rename("scale")
            weight = aggregate(base, keys, ["_value"]).groupby("unique_id")["_value"].sum()
            table = pd.DataFrame(scale).join(weight.rename("weight"))
            table.index = table.index.astype(str)
            per_level[keys] = table.assign(weight=table["weight"].fillna(0.0))
        bottom = pd.DataFrame(naive_scale(train, "absolute").rename("scale"))
        bottom.index = bottom.index.astype(str)
        bottom_w = base.groupby(base["unique_id"].astype(str), observed=True)["_value"].sum()
        bottom = bottom.join(bottom_w.rename("weight"))
        return cls(levels=per_level, bottom_abs=bottom.assign(weight=bottom["weight"].fillna(0.0)))


def _weighted(values: pd.Series, table: pd.DataFrame) -> tuple[float, int]:
    """Weighted mean of per-series values over series with a usable (non-zero) scale."""
    joined = table.join(values.rename("value"), how="inner")
    ok = joined["scale"].gt(0) & joined["scale"].notna()
    w = joined.loc[ok, "weight"]
    w = w / w.sum() if w.sum() > 0 else pd.Series(1 / max(len(w), 1), index=w.index)
    return float((w * joined.loc[ok, "value"]).sum()), int((~ok).sum())


# ---------------------------------------------------------------- point accuracy


@dataclass
class LevelScores:
    """WRMSSE result: the headline score, one score per level, and bottom-level detail."""

    wrmsse: float
    by_level: dict[str, float]
    bottom: pd.DataFrame  # unique_id, rmsse, weight
    unscorable_series: int  # series with a zero scale (constant history) at any level


def wrmsse_from_stats(scored: pd.DataFrame, stats: WindowStats) -> LevelScores:
    """WRMSSE of ``scored`` (``y`` and ``y_hat``) using precomputed window stats."""
    by_level: dict[str, float] = {}
    bottom = pd.DataFrame(columns=["unique_id", "rmsse", "weight"])
    unscorable = 0
    for keys, table in stats.levels.items():
        ev = aggregate(scored, keys, ["y", "y_hat"])
        mse = ((ev["y"] - ev["y_hat"]) ** 2).groupby(ev["unique_id"].astype(str)).mean()
        rmsse = np.sqrt(mse / table["scale"].where(table["scale"] > 0).reindex(mse.index))
        by_level[level_name(keys)], bad = _weighted(rmsse, table)
        unscorable += bad
        if keys == ("unique_id",):
            bottom = table.join(rmsse.rename("rmsse"), how="inner").reset_index(names="unique_id")[
                ["unique_id", "rmsse", "weight"]
            ]
    return LevelScores(
        wrmsse=float(np.mean(list(by_level.values()))),
        by_level=by_level,
        bottom=bottom,
        unscorable_series=unscorable,
    )


def wrmsse(
    train: pd.DataFrame,
    scored: pd.DataFrame,
    levels: tuple[tuple[str, ...], ...],
    horizon: int,
) -> LevelScores:
    """Weighted RMSSE averaged over aggregation levels (the M5 accuracy metric).

    Args:
        train: History up to the origin, with ``y`` and any hierarchy columns used in
            ``levels`` (and ``sell_price`` for dollar weights).
        scored: Days being scored: actual ``y`` plus forecast ``y_hat``, same columns.
        levels: Aggregation levels; ``()`` is the grand total.
        horizon: Days of recent history used for weights.
    """
    return wrmsse_from_stats(scored, WindowStats.from_train(train, levels, horizon))


# ---------------------------------------------------------------- uncertainty


def wspl_from_stats(
    scored: pd.DataFrame, quantiles: tuple[float, ...], stats: WindowStats
) -> float:
    """Weighted scaled pinball loss over item x store series, from precomputed stats."""
    y = scored["y"].to_numpy(dtype="float64")
    loss = np.mean(
        [pinball(y, scored[quantile_col(q)].to_numpy(dtype="float64"), q) for q in quantiles],
        axis=0,
    )
    per_series = pd.Series(loss).groupby(scored["unique_id"].astype(str).to_numpy()).mean()
    scale = stats.bottom_abs["scale"].where(stats.bottom_abs["scale"] > 0)
    return _weighted(per_series / scale.reindex(per_series.index), stats.bottom_abs)[0]


def wspl(
    train: pd.DataFrame, scored: pd.DataFrame, quantiles: tuple[float, ...], horizon: int
) -> float:
    """Weighted scaled pinball loss over item x store series (M5 uncertainty, bottom level)."""
    return wspl_from_stats(scored, quantiles, WindowStats.from_train(train, (), horizon))


def interval_report(scored: pd.DataFrame, quantiles: tuple[float, ...]) -> pd.DataFrame:
    """Coverage and width of every central interval the quantiles form (e.g. 0.025/0.975).

    Returns:
        One row per interval: ``nominal`` level, empirical ``coverage``, ``mean_width``.
    """
    qs = sorted(quantiles)
    y = scored["y"].to_numpy(dtype="float64")
    rows = []
    for lo in qs:
        hi = round(1 - lo, 10)
        if lo >= 0.5 or hi not in qs:
            continue
        low = scored[quantile_col(lo)].to_numpy(dtype="float64")
        high = scored[quantile_col(hi)].to_numpy(dtype="float64")
        rows.append(
            {
                "nominal": round(hi - lo, 10),
                "coverage": float(np.mean((y >= low) & (y <= high))),
                "mean_width": float(np.mean(high - low)),
            }
        )
    return pd.DataFrame(rows, columns=["nominal", "coverage", "mean_width"]).sort_values(
        "nominal", ignore_index=True
    )


# ---------------------------------------------------------------- one window, all metrics


class WindowScorer:
    """Scores any number of models on one backtest window. Every model uses this.

    Build it once per window (it precomputes scales and weights from the training part),
    then call :meth:`score` for each model's forecast.
    """

    def __init__(
        self, train: pd.DataFrame, actual: pd.DataFrame, cfg: BacktestConfig, dataset: str
    ) -> None:
        """Prepare the scorer.

        Args:
            train: History up to the origin (from :func:`splits.split`).
            actual: Actuals for the window (from :func:`splits.split`).
            cfg: Backtest settings.
            dataset: ``"m5"`` or ``"electricity"`` (picks the aggregation levels).

        Raises:
            ValueError: For M5 without ``sell_price``: the weights would silently fall back
                to units and the score would not be comparable with other models (D-057).
        """
        if dataset == "m5" and "sell_price" not in train.columns:
            raise ValueError(
                "M5 is weighted by dollar sales: load 'sell_price' with the sales (D-057)"
            )
        self.cfg = cfg
        self.exclude = cfg.exclude_for(dataset)
        self.actual = drop_excluded_days(actual, self.exclude).assign(
            unique_id=lambda d: d["unique_id"].astype(str)
        )
        self.stats = WindowStats.from_train(train, cfg.levels_for(dataset), cfg.horizon)

    def restricted(self, days: pd.DatetimeIndex) -> WindowScorer:
        """A scorer for some of the window's days only, e.g. the first forecast week.

        Scales and weights are shared with this scorer (they come from the training part), so
        scores of different day subsets are directly comparable.
        """
        clone = copy.copy(self)
        clone.actual = self.actual.loc[self.actual["ds"].isin(days)]
        return clone

    def score(self, forecast: pd.DataFrame) -> dict[str, float]:
        """Score one forecast.

        Args:
            forecast: ``unique_id``, ``ds``, ``y_hat`` and, optionally, one column per
                configured quantile (``q0.025`` ...). Must cover every scored row once.

        Returns:
            Flat metric dict, ready for ``mlflow.log_metrics``.
        """
        return self.score_detail(forecast)[0]

    def score_detail(self, forecast: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
        """Like :meth:`score`, plus RMSSE per item x store series (``unique_id, rmsse, weight``).

        The per-series table lets reports break results down, e.g. by demand class.
        """
        cfg = self.cfg
        forecast = drop_excluded_days(forecast, self.exclude)
        q_cols = [quantile_col(q) for q in cfg.quantiles]
        has_q = all(c in forecast.columns for c in q_cols)
        value_cols = ["y_hat", *(q_cols if has_q else [])]
        check_forecast(forecast.astype({"unique_id": str}), self.actual, value_cols)

        fc = forecast[[*KEYS, *value_cols]].astype({"unique_id": str})
        scored = self.actual.merge(fc, on=KEYS, how="left", validate="one_to_one")
        point = wrmsse_from_stats(scored, self.stats)
        err = scored["y"] - scored["y_hat"]
        metrics = {
            "wrmsse": point.wrmsse,
            **{level_metric(name): v for name, v in point.by_level.items()},
            "mae": float(err.abs().mean()),
            "rmse": float(np.sqrt((err**2).mean())),
            "bias": float(-err.mean()),  # > 0: forecasts too high on average
            "unscorable_series": float(point.unscorable_series),
            "scored_rows": float(len(scored)),
        }
        if has_q:
            metrics["wspl"] = wspl_from_stats(scored, cfg.quantiles, self.stats)
            for row in interval_report(scored, cfg.quantiles).itertuples():
                pct = f"{row.nominal * 100:g}"
                metrics[f"coverage_{pct}"] = row.coverage
                metrics[f"width_{pct}"] = row.mean_width
        return metrics, point.bottom


def score_window(
    train: pd.DataFrame,
    actual: pd.DataFrame,
    forecast: pd.DataFrame,
    cfg: BacktestConfig,
    dataset: str,
) -> dict[str, float]:
    """Score one forecast on one window (shortcut for a single :class:`WindowScorer` call)."""
    return WindowScorer(train, actual, cfg, dataset).score(forecast)
