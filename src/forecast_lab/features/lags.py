"""Leakage-safe features for one global, direct 28-day model (Phase 6).

**The rule.** For a target day ``t`` every feature is computed from days up to
``e = t - anchor`` (the *anchor day*), where ``anchor`` equals the forecast horizon (28).
Standing on the last known day ``T``, the target days ``T+1 .. T+28`` have anchors
``T-27 .. T``, which are all known. So one model forecasts any day of the horizon and never
needs its own earlier predictions. The price we pay is that the newest information a forecast
of day ``T+1`` sees is 28 days old; the rolling features summarise the days up to the anchor.

**How leakage is kept out by construction.** Every series lives in a dense matrix
(series x day). The forecast days are NaN columns. All rolling quantities are computed with
cumulative sums along the day axis, so the value at column ``e`` depends only on columns
``<= e``. ``tests/test_features.py`` also overwrites everything after the anchor with random
numbers and checks that no feature changes.

**Known-in-advance inputs.** Weekday, month, SNAP days and events of the *target* day are
calendar facts and may be used. Prices are used only as they stood on the anchor day (EDA
finding 5: past prices only).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast_lab.config import FeaturesConfig
from forecast_lab.evaluation.splits import LeakageError

TINY = 1e-9


# ---------------------------------------------------------------- the panel


@dataclass(frozen=True)
class Panel:
    """Dense history: one row per series, one column per day, forecast days included as NaN."""

    ids: np.ndarray  # (n,) series ids as str, sorted
    y: np.ndarray  # (n, L) float64; NaN = series not live yet, or a day not known yet
    price: np.ndarray | None  # (n, L) float64 or None
    start: pd.Timestamp  # date of column 0
    origin: int  # column of the last known day T; columns after it are the horizon

    @property
    def n_days(self) -> int:
        """Number of columns, forecast days included."""
        return self.y.shape[1]

    @property
    def dates(self) -> pd.DatetimeIndex:
        """Date of every column."""
        return pd.date_range(self.start, periods=self.n_days)

    @classmethod
    def from_long(
        cls,
        train: pd.DataFrame,
        horizon: int,
        origin: pd.Timestamp,
        with_price: bool,
    ) -> Panel:
        """Pivot the training history into a matrix and append ``horizon`` empty days.

        Raises:
            LeakageError: If the history contains a day after ``origin``.
        """
        if train.empty:
            raise ValueError("training data is empty")
        last = train["ds"].max()
        if last > origin:
            raise LeakageError(f"history ends {last.date()}, after the origin {origin.date()}")
        codes, ids = pd.factorize(train["unique_id"].astype(str), sort=True)
        start = train["ds"].min()
        day = (train["ds"] - start).dt.days.to_numpy()
        n_known = (origin - start).days + 1
        shape = (len(ids), n_known + horizon)

        def pivot(values: pd.Series) -> np.ndarray:
            out = np.full(shape, np.nan)
            out[codes, day] = values.to_numpy(dtype="float64")
            return out

        price = pivot(train["sell_price"]) if with_price and "sell_price" in train else None
        return cls(
            ids=np.asarray(ids, dtype=object),
            y=pivot(train["y"]),
            price=price,
            start=start,
            origin=n_known - 1,
        )


# ---------------------------------------------------------------- trailing statistics


@dataclass(frozen=True)
class Trailing:
    """Statistics over the window of ``w`` days ending at each column (inclusive)."""

    mean: np.ndarray
    std: np.ndarray
    zero_share: np.ndarray
    n_live: np.ndarray  # live (non-NaN) days inside the window


def _window_sum(a: np.ndarray, w: int) -> np.ndarray:
    """Sum over the ``w`` columns ending at each column. Uses only columns <= the column."""
    c = np.cumsum(a, axis=1)
    out = c.copy()
    if a.shape[1] > w:
        out[:, w:] = c[:, w:] - c[:, :-w]
    return out


def trailing(x: np.ndarray, w: int) -> Trailing:
    """Trailing mean, std and zero share of ``x``, ignoring NaN (days with no data)."""
    live = ~np.isnan(x)
    filled = np.where(live, x, 0.0)
    n = _window_sum(live.astype("float64"), w)
    s = _window_sum(filled, w)
    s2 = _window_sum(filled**2, w)
    zeros = _window_sum((live & (x == 0)).astype("float64"), w)
    has = n > 0
    safe_n = np.where(has, n, 1.0)
    mean = np.where(has, s / safe_n, np.nan)
    var = np.where(has, s2 / safe_n - (s / safe_n) ** 2, np.nan)
    return Trailing(
        mean=mean,
        std=np.sqrt(np.maximum(var, 0.0)),
        zero_share=np.where(has, zeros / safe_n, np.nan),
        n_live=n,
    )


def days_since_sale(y: np.ndarray) -> np.ndarray:
    """Days since the last day with ``y > 0`` as of each column (NaN if none yet)."""
    idx = np.arange(y.shape[1])[None, :]
    last = np.maximum.accumulate(np.where(y > 0, idx, -1), axis=1)
    return np.where(last >= 0, idx - last, np.nan)


def live_days(y: np.ndarray) -> np.ndarray:
    """Number of live days up to and including each column (the series' age)."""
    return np.cumsum(~np.isnan(y), axis=1).astype("float64")


# ---------------------------------------------------------------- known-in-advance inputs


@dataclass(frozen=True)
class CalendarInputs:
    """Calendar facts for every column of a panel, plus fixed category lists."""

    snap: np.ndarray | None  # (n, L) float32 own-state SNAP flag, NaN where unknown
    event_code: np.ndarray | None  # (L,) int codes into ``event_categories``
    has_event: np.ndarray | None  # (L,) float32
    event_categories: tuple[str, ...]

    @classmethod
    def from_frame(cls, calendar: pd.DataFrame, panel: Panel, states: np.ndarray) -> CalendarInputs:
        """Align a prepared M5 calendar to the panel's columns.

        Args:
            calendar: ``ds`` plus ``snap_<STATE>``, ``event_name_1/2`` and ``event_type_1``.
            panel: Gives the column layout.
            states: ``(n,)`` state of every panel series.
        """
        pos = (pd.to_datetime(calendar["ds"]) - panel.start).dt.days.to_numpy()
        inside = (pos >= 0) & (pos < panel.n_days)
        pos = pos[inside]
        cal = calendar.loc[inside]

        snap = np.full((len(states), panel.n_days), np.nan, dtype="float32")
        for state in np.unique(states):
            col = f"snap_{state}"
            if col not in cal:
                continue
            row = np.full(panel.n_days, np.nan, dtype="float32")
            row[pos] = cal[col].to_numpy(dtype="float32")
            snap[states == state] = row

        kind = cal["event_type_1"].fillna("none").astype(str)
        categories = ("none", *sorted(set(kind) - {"none"}))
        lookup = {c: i for i, c in enumerate(categories)}
        code = np.zeros(panel.n_days, dtype="int64")
        code[pos] = kind.map(lookup).to_numpy()
        flag = np.zeros(panel.n_days, dtype="float32")
        flag[pos] = (cal["event_name_1"].notna() | cal["event_name_2"].notna()).to_numpy("float32")
        return cls(snap=snap, event_code=code, has_event=flag, event_categories=categories)


def category_frame(
    series: pd.DataFrame, ids: np.ndarray, columns: list[str]
) -> dict[str, pd.Categorical]:
    """Static category columns aligned to the panel's series, with fixed category lists.

    The categories come from the whole series table, so the training rows and the forecast rows
    always use the same codes.
    """
    table = series.assign(unique_id=series["unique_id"].astype(str)).set_index("unique_id")
    out = {}
    for col in columns:
        if col not in table:
            continue
        values = table[col].astype(str)
        cats = sorted(values.unique())
        out[col] = pd.Categorical(values.reindex(ids), categories=cats)
    return out


# ---------------------------------------------------------------- the feature matrix


@dataclass
class FeatureSet:
    """Rows are (series, target day), series-major. ``level`` is set in scaled mode only."""

    frame: pd.DataFrame
    series_idx: np.ndarray  # panel row of every feature row
    target_idx: np.ndarray  # panel column (target day) of every feature row
    level: np.ndarray | None  # level used to divide the target and features, per row
    target: np.ndarray  # what the model learns: y, or y / level in scaled mode
    actual: np.ndarray  # raw y per row (NaN for days not known yet)


def _take(a: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """``a[:, cols]`` where columns outside the matrix give NaN."""
    ok = (cols >= 0) & (cols < a.shape[1])
    out = np.full((a.shape[0], len(cols)), np.nan)
    out[:, ok] = a[:, cols[ok]]
    return out


def build_features(
    panel: Panel,
    targets: np.ndarray,
    cfg: FeaturesConfig,
    anchor: int,
    scaled: bool,
    statics: dict[str, pd.Categorical] | None = None,
    calendar: CalendarInputs | None = None,
) -> FeatureSet:
    """Build the feature rows for the given target columns.

    Args:
        panel: History matrix (forecast days are NaN).
        targets: Target day columns. Each must satisfy ``target - anchor >= 0``.
        cfg: Which features to build.
        anchor: Days between the anchor day and the target day (the horizon).
        scaled: Divide the target and level-dependent features by the series' recent level.
        statics: Fixed-category columns per series (store, category, ...).
        calendar: Calendar inputs for SNAP and events, or ``None`` (electricity).

    Returns:
        The feature rows. No feature reads a column after ``target - anchor``.
    """
    if min(cfg.lags) < anchor:
        raise LeakageError(f"lags {cfg.lags} reach closer than the anchor ({anchor} days)")
    targets = np.asarray(targets, dtype="int64")
    if (targets < anchor).any():
        raise ValueError("every target day needs an anchor day inside the panel")
    n, n_t = len(panel.ids), len(targets)
    anchor_col = targets - anchor  # e
    y = panel.y

    # --- series level (scaled mode): trailing mean over the level window at the anchor day
    level = None
    if scaled:
        lvl = trailing(y, cfg.level_window).mean
        level = _take(lvl, anchor_col)
    divide = np.where(level > TINY, level, np.nan) if level is not None else None

    def rel(values: np.ndarray) -> np.ndarray:
        return values / divide if divide is not None else values

    cols: dict[str, np.ndarray] = {}

    # --- lags: same weekday earlier
    for k in cfg.lags:
        cols[f"lag_{k}"] = rel(_take(y, targets - k))
    four = [_take(y, targets - k) for k in (28, 35, 42, 49) if k >= anchor]
    if len(four) == 4:
        stack = np.stack(four)
        count = (~np.isnan(stack)).sum(axis=0)
        total = np.nansum(stack, axis=0)
        wd = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        cols["wd_mean_4w"] = rel(wd)  # what the best baseline (seasonal_mean) uses

    # --- trailing windows ending on the anchor day
    stats = {w: trailing(y, w) for w in cfg.rolling_windows}
    for w, st in stats.items():
        cols[f"roll_mean_{w}"] = rel(_take(st.mean, anchor_col))
        cols[f"roll_std_{w}"] = rel(_take(st.std, anchor_col))
        cols[f"roll_zero_{w}"] = _take(st.zero_share, anchor_col)
    cols["days_since_sale"] = _take(days_since_sale(y), anchor_col)
    cols["age_days"] = _take(live_days(y), anchor_col)
    if scaled and level is not None:
        cols["log_level"] = np.log1p(np.where(np.isnan(level), 0.0, level))

    # --- recent level versus the same period a year earlier (full 28-day windows only)
    if cfg.use_yoy:
        base = stats[28] if 28 in stats else trailing(y, 28)
        now, then = _take(base.mean, anchor_col), _take(base.mean, anchor_col - 364)
        full = (_take(base.n_live, anchor_col) >= 28) & (_take(base.n_live, anchor_col - 364) >= 28)
        with np.errstate(all="ignore"):
            cols["yoy_ratio"] = np.where(full & (then > TINY), now / then, np.nan)

    # --- calendar of the target day (known in advance)
    dates = panel.dates[targets]
    if cfg.use_calendar:
        for name, values in (
            ("dow", dates.day_of_week),
            ("dom", dates.day),
            ("month", dates.month),
            ("doy", dates.day_of_year),
        ):
            cols[name] = np.broadcast_to(np.asarray(values, dtype="float64"), (n, n_t))
    if calendar is not None and cfg.use_snap and calendar.snap is not None:
        cols["snap"] = _take(calendar.snap.astype("float64"), targets)
    if calendar is not None and cfg.use_events and calendar.has_event is not None:
        cols["has_event"] = np.broadcast_to(calendar.has_event[targets].astype("float64"), (n, n_t))

    # --- price as it stood on the anchor day
    if cfg.use_price and panel.price is not None:
        pt = trailing(panel.price, cfg.level_window)
        now = _take(panel.price, anchor_col)
        with np.errstate(all="ignore"):
            cols["price"] = now
            cols["price_rel"] = now / _take(pt.mean, anchor_col)

    frame = pd.DataFrame({k: np.asarray(v, dtype="float32").ravel() for k, v in cols.items()})

    # --- category columns
    for name, cat in (statics or {}).items():
        frame[name] = pd.Categorical.from_codes(
            np.repeat(cat.codes, n_t), categories=cat.categories
        )
    if calendar is not None and cfg.use_events and calendar.event_code is not None:
        frame["event_type"] = pd.Categorical.from_codes(
            np.tile(calendar.event_code[targets], n), categories=list(calendar.event_categories)
        )

    target = _take(y, targets).ravel()
    if level is not None:
        with np.errstate(all="ignore"):
            target_for_model = target / level.ravel()
    else:
        target_for_model = target
    return FeatureSet(
        frame=frame,
        series_idx=np.repeat(np.arange(n), n_t),
        target_idx=np.tile(targets, n),
        level=None if level is None else level.ravel(),
        target=target_for_model,
        actual=target,
    )


# ---------------------------------------------------------------- one backtest window


@dataclass
class WindowData:
    """Training rows and the 28 forecast days for one backtest window."""

    train: pd.DataFrame
    train_target: np.ndarray
    predict: pd.DataFrame
    predict_level: np.ndarray | None
    predict_ids: np.ndarray  # (rows,) series id of every forecast row
    predict_dates: pd.DatetimeIndex  # (rows,) forecast date of every row
    n_train_rows: int


def window_data(
    train_long: pd.DataFrame,
    series: pd.DataFrame,
    calendar: pd.DataFrame | None,
    origin: pd.Timestamp,
    horizon: int,
    cfg: FeaturesConfig,
    scaled: bool,
    exclude_mmdd: tuple[str, ...] = (),
) -> WindowData:
    """Build the training rows and forecast rows for one origin.

    Training rows are target days ``origin - train_days + 1 .. origin``; their features look
    back from ``target - horizon``, so no feature touches a day after the origin. Forecast rows
    are the ``horizon`` days after the origin.

    Args:
        train_long: History up to ``origin`` (``unique_id, ds, y`` and optionally prices).
        series: One row per series with the static columns.
        calendar: Prepared M5 calendar or ``None``.
        origin: Last known day.
        horizon: Days to forecast, also the anchor distance.
        cfg: Feature settings.
        scaled: Level scaling on or off.
        exclude_mmdd: Month-days dropped from the training targets (Christmas for M5).
    """
    panel = Panel.from_long(train_long, horizon, origin, with_price=cfg.use_price)
    statics = category_frame(series, panel.ids, ["cat_id", "dept_id", "store_id", "state_id"])
    cal = None
    if calendar is not None and "state_id" in series:
        state_of = series.assign(unique_id=series["unique_id"].astype(str)).set_index("unique_id")[
            "state_id"
        ]
        states = state_of.reindex(panel.ids).astype(str).to_numpy()
        cal = CalendarInputs.from_frame(calendar, panel, states)

    first = max(horizon, panel.origin - cfg.train_days + 1)
    train_targets = np.arange(first, panel.origin + 1)
    pred_targets = np.arange(panel.origin + 1, panel.origin + 1 + horizon)

    tr = build_features(panel, train_targets, cfg, horizon, scaled, statics, cal)
    keep = ~np.isnan(tr.actual)  # the target day must be a live day
    if exclude_mmdd:
        mmdd = panel.dates[tr.target_idx].strftime("%m-%d")
        keep &= ~np.isin(mmdd, list(exclude_mmdd))
    if tr.level is not None:
        keep &= np.isfinite(tr.level) & (tr.level > TINY)
    pr = build_features(panel, pred_targets, cfg, horizon, scaled, statics, cal)

    return WindowData(
        train=tr.frame.loc[keep].reset_index(drop=True),
        train_target=tr.target[keep],
        predict=pr.frame,
        predict_level=pr.level,
        predict_ids=panel.ids[pr.series_idx],
        predict_dates=panel.dates[pr.target_idx],
        n_train_rows=int(keep.sum()),
    )
