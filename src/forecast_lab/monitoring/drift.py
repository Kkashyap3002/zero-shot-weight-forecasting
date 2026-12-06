"""Input drift: does recent data look like the data the model learned from? (Phase 11b).

For a block of ``horizon`` days ending at an origin, three statistics are computed per series:

* ``mean_demand``: mean daily units;
* ``zero_share``: share of days with no sales (intermittency);
* ``price_change``: mean price relative to the block before, minus 1.

The reference is the same statistics over the ``reference_blocks`` blocks before it (a year, by
default), pooled over series. Comparing 28-day blocks with 28-day blocks keeps like with like: a
28-day mean always varies more than a one-year mean, so comparing with a one-year mean would raise
alarms on ordinary noise.

The **PSI** (population stability index) compares the two distributions: bin the reference at its
deciles, then sum ``(cur - ref) * ln(cur / ref)`` over the bins' shares. It is a rule-of-thumb
measure (below 0.1 stable, 0.1-0.25 moderate, above 0.25 large), not a statistical test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STATS: tuple[str, ...] = ("mean_demand", "zero_share", "price_change")
EPS = 1e-4  # floor for empty bins, so the log stays finite


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index of ``current`` against ``reference`` (NaN values dropped).

    Bin edges are the reference's quantiles; repeated edges (many equal values, e.g. series that
    never sell) are merged, so heavily tied statistics get fewer, wider bins.

    Returns:
        PSI, or NaN if either side has no values or the reference is constant.
    """
    ref = np.asarray(reference, dtype="float64")
    cur = np.asarray(current, dtype="float64")
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    if len(inner) == 0 or ref.min() == ref.max():
        return float("nan")
    p = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=len(inner) + 1) / len(ref)
    q = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=len(inner) + 1) / len(cur)
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def block_stats(
    sales: pd.DataFrame, end: pd.Timestamp, horizon: int, blocks: int
) -> dict[int, pd.DataFrame]:
    """Per-series statistics for block ``0`` (ending at ``end``) and ``blocks`` blocks before it.

    Block ``k`` covers ``end - (k + 1) * horizon + 1 .. end - k * horizon``. Only days up to
    ``end`` are read. ``price_change`` needs the block before, so one extra block is read.

    Returns:
        ``{k: frame indexed by unique_id with one column per statistic}``; a series with no rows
        in a block is absent from that block.
    """
    first = end - pd.Timedelta(days=(blocks + 2) * horizon - 1)
    part = sales.loc[(sales["ds"] >= first) & (sales["ds"] <= end)]
    k = ((end - part["ds"]).dt.days // horizon).to_numpy()
    frame = part.assign(block=k, unique_id=part["unique_id"].astype(str), zero=part["y"] == 0)
    agg = {"mean_demand": ("y", "mean"), "zero_share": ("zero", "mean")}
    if "sell_price" in frame:
        agg["price"] = ("sell_price", "mean")
    table = frame.groupby(["block", "unique_id"]).agg(**agg)
    out = {}
    for b in range(blocks + 1):
        cur = table.loc[b] if b in table.index.get_level_values(0) else pd.DataFrame()
        if cur.empty:
            continue
        cur = cur.copy()
        if "price" in cur and (b + 1) in table.index.get_level_values(0):
            prev = table.loc[b + 1, "price"].reindex(cur.index)
            cur["price_change"] = cur["price"] / prev.where(prev > 0) - 1
        else:
            cur["price_change"] = np.nan
        out[b] = cur[[c for c in STATS if c in cur]]
    return out


def input_drift(
    sales: pd.DataFrame, end: pd.Timestamp, horizon: int, blocks: int, bins: int = 10
) -> dict[str, float]:
    """PSI of each statistic: the block ending at ``end`` against the ``blocks`` blocks before.

    Also counts series that sold before but not at all in the latest block (possibly delisted),
    and series whose first row falls inside the latest block (new).
    """
    stats = block_stats(sales, end, horizon, blocks)
    if 0 not in stats:
        raise ValueError(f"no data in the {horizon} days ending {end.date()}")
    reference = pd.concat([stats[b] for b in range(1, blocks + 1) if b in stats])
    current = stats[0]
    out = {f"psi_{s}": psi(reference[s].to_numpy(), current[s].to_numpy(), bins) for s in STATS}
    sold_before = reference.loc[reference["mean_demand"] > 0].index.unique()
    silent = current.index[current["mean_demand"] == 0]
    first_day = sales.groupby(sales["unique_id"].astype(str))["ds"].min()
    new = first_day.loc[first_day > end - pd.Timedelta(days=horizon)]
    out["silent_series"] = float(len(silent.intersection(sold_before)))
    out["new_series"] = float(len(new))
    out["series"] = float(len(current))
    return out


def psi_status(value: float, warn: float, alert: float) -> str:
    """``ok``, ``warn``, ``alert``, or ``n/a`` for a missing value."""
    if not np.isfinite(value):
        return "n/a"
    return "alert" if value >= alert else "warn" if value >= warn else "ok"
