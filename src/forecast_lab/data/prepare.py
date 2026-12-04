"""Phase 2: turn raw files into validated, model-ready Parquet tables.

Run with ``make prepare`` (M5, default subset) or ``make prepare DATASET=electricity``.

Output layout (everything under ``data/processed``, which git ignores)::

    m5/<subset-tag>/sales/<store>.parquet   one row per series per day (long format)
    m5/<subset-tag>/series.parquet          one row per series: launch date, demand class
    m5/<subset-tag>/calendar.parquet        one row per date, including the 28 future days
    electricity/daily/sales.parquet         same long format, daily kWh per client
    electricity/daily/series.parquet

Core columns follow the ``unique_id`` / ``ds`` / ``y`` convention used by the
forecasting libraries in later phases (statsforecast, neuralforecast, TimesFM wrappers).

Two rules shape every table:

1. **Pre-launch rows are dropped.** A series starts on its *launch date*: the first day
   it has a price or a sale, whichever comes first. Zeros before that mean "not on sale
   yet", not "nobody wanted it" (the Phase 1 data card found ~21% of M5 cells are like
   this). Zeros after launch are kept: they are real zero-demand days.
2. **Validation runs before anything is written.** Hard rules (unique keys, no gaps,
   no negative sales) stop the pipeline. Soft findings (for example sales on a day with
   no price) are counted in the report so they can be looked at, not silently fixed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import (
    DataConfig,
    IntermittencyConfig,
    SubsetConfig,
    deep_merge,
    load_data_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.card import M5_ID_COLS, render_markdown
from forecast_lab.data.checksums import verify_manifest

HIERARCHY_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
CALENDAR_KEEP = [
    "ds",
    "d",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
]


class DataValidationError(ValueError):
    """Raised when a hard data rule fails. The message lists every failed rule."""


# ---------------------------------------------------------------- subset


def select_series(ids: pd.DataFrame, subset: SubsetConfig) -> pd.Index:
    """Pick which M5 series to prepare.

    Args:
        ids: One row per series with at least ``id``, ``store_id`` and ``cat_id``.
        subset: Subset settings.

    Returns:
        The selected ``id`` values, in their original order.

    Raises:
        ValueError: If ``stores`` mode names a store that does not exist, or the
            selection is empty.
    """
    if subset.mode == "full":
        chosen = ids["id"]
    elif subset.mode == "stores":
        known = set(map(str, ids["store_id"].unique()))
        missing = sorted(set(subset.stores) - known)
        if missing:
            raise ValueError(f"unknown stores {missing}; available: {sorted(known)}")
        chosen = ids.loc[ids["store_id"].astype(str).isin(subset.stores), "id"]
    else:
        # Same fraction from every store x category cell, at least one series each,
        # so the subset keeps the real mix of stores, states and categories.
        rng = np.random.default_rng(subset.seed)
        picked: list[pd.Series] = []
        for _, group in ids.groupby(["store_id", "cat_id"], observed=True, sort=True):
            n = max(1, round(len(group) * subset.sample_frac))
            rows = np.sort(rng.choice(len(group), size=n, replace=False))
            picked.append(group["id"].iloc[rows])
        chosen = pd.concat(picked)
        chosen = ids.loc[ids["id"].isin(chosen), "id"]  # restore original order
    if chosen.empty:
        raise ValueError("subset selected no series")
    return pd.Index(chosen.astype(str))


# ---------------------------------------------------------------- reshaping


def _repeat_categorical(col: pd.Series, times: int) -> pd.Categorical:
    """Repeat each value of a column ``times`` times, cheaply (via category codes)."""
    cat = col.astype("category")
    codes = np.repeat(cat.cat.codes.to_numpy(), times)
    return pd.Categorical.from_codes(codes, categories=cat.cat.categories)


def series_ids(ids: pd.Series) -> pd.Series:
    """M5 ``id`` -> our ``unique_id`` (drops the ``_evaluation`` suffix)."""
    return ids.astype(str).str.removesuffix("_evaluation")


def wide_to_long(
    block: pd.DataFrame,
    calendar: pd.DataFrame,
    day_cols: list[str],
    id_categories: pd.Index | None = None,
) -> pd.DataFrame:
    """Turn M5's one-column-per-day table into one row per series per day.

    Rows come out series by series, each in date order. Later steps rely on that order
    to reshape columns back to ``(n_series, n_days)`` matrices.

    Args:
        block: Wide sales rows (id columns + ``d_1..d_n``).
        calendar: Raw calendar with ``d``, ``date``, ``wm_yr_wk`` and ``snap_<state>``.
        day_cols: The day columns to use, in order.
        id_categories: Every ``unique_id`` in the run. Passing the same list for every
            store keeps the Parquet files' category encoding identical, so they can be
            read back as one table. Defaults to the ids in ``block``.

    Returns:
        Long frame with ``unique_id``, hierarchy columns, ``ds``, ``y``, ``wm_yr_wk``
        and ``snap`` (the SNAP flag of the row's own state).

    Raises:
        ValueError: If a day column or a state's SNAP column is missing from the calendar.
    """
    cal = calendar.set_index("d").reindex(day_cols)
    if cal["date"].isna().any():
        raise ValueError("some sales day columns are missing from calendar.csv")
    n, t = len(block), len(day_cols)

    states = [str(s) for s in block["state_id"].astype(str).unique()]
    missing = [s for s in states if f"snap_{s}" not in cal.columns]
    if missing:
        raise ValueError(f"calendar has no SNAP column for states {missing}")
    state_pos = {s: i for i, s in enumerate(states)}
    snap_by_state = np.stack([cal[f"snap_{s}"].to_numpy(dtype="int8") for s in states])
    row_state = block["state_id"].astype(str).map(state_pos).to_numpy()

    long = pd.DataFrame(
        {
            "unique_id": _repeat_categorical(
                series_ids(block["id"]).astype(pd.CategoricalDtype(id_categories)), t
            ),
            **{c: _repeat_categorical(block[c], t) for c in HIERARCHY_COLS},
            "ds": np.tile(pd.to_datetime(cal["date"]).to_numpy(), n),
            "y": block[day_cols].to_numpy(dtype="float32").ravel(),
            "wm_yr_wk": np.tile(cal["wm_yr_wk"].to_numpy(dtype="int32"), n),
            "snap": snap_by_state[row_state].ravel(),
        }
    )
    return long


def attach_prices(long: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Add ``sell_price`` (weekly, per store and item); NaN where no price row exists.

    Row order is preserved, which the launch-date step depends on.
    """
    keys = ["store_id", "item_id", "wm_yr_wk"]
    right = prices[[*keys, "sell_price"]].copy()
    for col in ("store_id", "item_id"):
        right[col] = pd.Categorical(right[col].astype(str), categories=long[col].cat.categories)
    right["wm_yr_wk"] = right["wm_yr_wk"].astype("int32")
    right["sell_price"] = right["sell_price"].astype("float32")
    merged = long.merge(right, on=keys, how="left", validate="many_to_one", sort=False)
    if len(merged) != len(long):
        raise ValueError("price join changed the number of rows")
    return merged


# ---------------------------------------------------------------- launch dates


@dataclass(frozen=True)
class LaunchInfo:
    """Per-series positions (column indices into the day axis) found by ``find_launch``."""

    launch_idx: np.ndarray  # first day with a price or a sale; == n_days if neither
    first_sale_idx: np.ndarray  # first day with a sale; == n_days if never sold
    keep: np.ndarray  # (n_series, n_days) bool: day is on or after launch


def find_launch(y: np.ndarray, price: np.ndarray | None = None) -> LaunchInfo:
    """Find each series' launch day.

    Args:
        y: Sales matrix, shape ``(n_series, n_days)``.
        price: Price matrix of the same shape (NaN = no price), or None if the dataset
            has no prices (then launch = first non-zero value).
    """
    n, t = y.shape
    sold = y > 0
    signal = sold if price is None else sold | ~np.isnan(price)
    launch = np.where(signal.any(axis=1), signal.argmax(axis=1), t)
    first_sale = np.where(sold.any(axis=1), sold.argmax(axis=1), t)
    keep = np.arange(t)[None, :] >= launch[:, None]
    return LaunchInfo(launch_idx=launch, first_sale_idx=first_sale, keep=keep)


def launch_stats(y: np.ndarray, price: np.ndarray | None, info: LaunchInfo) -> dict[str, int]:
    """Count what launch trimming removed and what it left behind (for the report)."""
    t = y.shape[1]
    sold_ever = info.first_sale_idx < t
    stats = {
        "series_in": int(y.shape[0]),
        "series_dropped_never_launched": int((info.launch_idx >= t).sum()),
        "rows_in": int(y.size),
        "rows_dropped_pre_launch": int(np.minimum(info.launch_idx, t).sum()),
        "zero_days_between_launch_and_first_sale": int(
            np.clip(info.first_sale_idx - info.launch_idx, 0, None)[sold_ever].sum()
        ),
    }
    if price is not None:
        no_price = np.isnan(price)
        stats["rows_after_launch_without_price"] = int((no_price & info.keep).sum())
        stats["rows_with_sales_but_no_price"] = int((no_price & (y > 0)).sum())
    return stats


# ---------------------------------------------------------------- intermittency


def intermittency(
    y: np.ndarray, start_idx: np.ndarray, stop: int, cfg: IntermittencyConfig
) -> pd.DataFrame:
    """Syntetos-Boylan demand classification on each series' history ``[start, stop)``.

    ``stop`` should exclude the final forecast horizon, so the statistics never look at
    the days we will later forecast.

    * ADI = days in the window / days with non-zero demand
    * CV2 = (std / mean)^2 of the non-zero demand sizes (population std)

    Classes: smooth (low ADI, low CV2), intermittent (high ADI, low CV2),
    erratic (low ADI, high CV2), lumpy (both high), plus ``no_demand`` (no sale in
    the window) and ``too_short`` (launched after ``stop``).

    Returns:
        One row per series with ``n_days``, ``n_nonzero``, ``adi``, ``cv2``, ``demand_class``.
    """
    n, t = y.shape
    cols = np.arange(t)[None, :]
    window = (cols >= start_idx[:, None]) & (cols < stop)
    nonzero = window & (y > 0)
    n_days = window.sum(axis=1)
    n_nz = nonzero.sum(axis=1)

    yf = y.astype("float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        adi = np.where(n_nz > 0, n_days / n_nz, np.nan)
        mean = np.where(nonzero, yf, 0.0).sum(axis=1) / n_nz
        mean_sq = np.where(nonzero, yf**2, 0.0).sum(axis=1) / n_nz
        cv2 = np.where(n_nz > 0, np.maximum(mean_sq - mean**2, 0.0) / mean**2, np.nan)

    high_adi = adi >= cfg.adi_cutoff
    high_cv2 = cv2 >= cfg.cv2_cutoff
    demand_class = np.select(
        [n_days == 0, n_nz == 0, high_adi & high_cv2, high_adi, high_cv2],
        ["too_short", "no_demand", "lumpy", "intermittent", "erratic"],
        default="smooth",
    )
    return pd.DataFrame(
        {"n_days": n_days, "n_nonzero": n_nz, "adi": adi, "cv2": cv2, "demand_class": demand_class}
    )


# ---------------------------------------------------------------- validation


def validate_long(df: pd.DataFrame) -> dict[str, int]:
    """Check the hard rules every long table must meet before it is written.

    Rules: no missing ids/dates/targets, one row per (unique_id, ds), non-negative
    target, no gaps in any series' daily dates, and every series ends on the same date.

    Returns:
        Row and series counts.

    Raises:
        DataValidationError: Listing every rule that failed.
    """
    problems: list[str] = []
    for col in ("unique_id", "ds", "y"):
        nulls = int(df[col].isna().sum())
        if nulls:
            problems.append(f"{nulls:,} missing values in {col}")
    dupes = int(df.duplicated(["unique_id", "ds"]).sum())
    if dupes:
        problems.append(f"{dupes:,} duplicate (unique_id, ds) rows")
    negative = int((df["y"] < 0).sum())
    if negative:
        problems.append(f"{negative:,} negative values in y")

    ordered = df.sort_values(["unique_id", "ds"], kind="stable")
    step = ordered.groupby("unique_id", observed=True)["ds"].diff()
    gaps = int((step.notna() & (step != pd.Timedelta(days=1))).sum())
    if gaps:
        problems.append(f"{gaps:,} date gaps or repeats inside series")
    ends = df.groupby("unique_id", observed=True)["ds"].max()
    n_ends = len(ends.unique())
    if n_ends > 1:
        problems.append(f"series end on {n_ends} different dates")

    if problems:
        raise DataValidationError("data validation failed:\n  " + "\n  ".join(problems))
    return {"rows": len(df), "series": int(df["unique_id"].nunique())}


# ---------------------------------------------------------------- M5 pipeline


@dataclass
class PrepareResult:
    """What a prepare run produced: where the files are and the numbers for the report."""

    out_dir: Path
    report: dict[str, Any] = field(default_factory=dict)


def _sum_dicts(parts: list[dict[str, int]]) -> dict[str, int]:
    total: dict[str, int] = {}
    for part in parts:
        for key, value in part.items():
            total[key] = total.get(key, 0) + value
    return total


def prepare_m5(raw_dir: Path, out_root: Path, cfg: DataConfig) -> PrepareResult:
    """Wide -> long, add calendar + prices, trim pre-launch rows, validate, write Parquet.

    Processes one store at a time so the full dataset fits in memory.

    Args:
        raw_dir: Folder with the three raw M5 CSV files.
        out_root: ``data/processed``.
        cfg: Data config (subset, horizon, intermittency cut-offs).
    """
    m5 = cfg.m5
    calendar = pd.read_csv(raw_dir / m5.calendar_file)
    header = pd.read_csv(raw_dir / m5.sales_file, nrows=0).columns
    day_cols = [c for c in header if c.startswith("d_")]
    dtypes: dict[str, str] = {c: "int16" for c in day_cols}
    dtypes.update({c: "category" for c in M5_ID_COLS[1:]})
    sales = pd.read_csv(raw_dir / m5.sales_file, dtype=dtypes)
    sales = sales[sales["id"].isin(select_series(sales[M5_ID_COLS], cfg.subset))]
    prices = pd.read_csv(raw_dir / m5.prices_file)

    out_dir = out_root / "m5" / cfg.subset.tag
    if out_dir.exists():
        shutil.rmtree(out_dir)  # never mix files from an older run
    (out_dir / "sales").mkdir(parents=True)

    all_ids = pd.Index(series_ids(sales["id"]))
    stop = len(day_cols) - cfg.task.horizon
    dates = pd.to_datetime(calendar.set_index("d").reindex(day_cols)["date"]).to_numpy()
    stats_parts: list[dict[str, int]] = []
    series_parts: list[pd.DataFrame] = []
    for store, block in sales.groupby("store_id", observed=True, sort=True):
        long = attach_prices(wide_to_long(block, calendar, day_cols, all_ids), prices)
        n, t = len(block), len(day_cols)
        y = long["y"].to_numpy().reshape(n, t)
        price = long["sell_price"].to_numpy(dtype="float64").reshape(n, t)
        info = find_launch(y, price)
        stats_parts.append(launch_stats(y, price, info))

        long = long.loc[info.keep.ravel()].reset_index(drop=True)
        validate_long(long)
        long.to_parquet(out_dir / "sales" / f"{store}.parquet", index=False)

        meta = block[["id", *HIERARCHY_COLS]].reset_index(drop=True)
        meta.insert(0, "unique_id", series_ids(meta.pop("id")))
        launched = info.launch_idx < t
        meta["launch_date"] = np.where(launched, dates[np.minimum(info.launch_idx, t - 1)], None)
        sold = info.first_sale_idx < t
        meta["first_sale_date"] = np.where(
            sold, dates[np.minimum(info.first_sale_idx, t - 1)], None
        )
        meta = pd.concat([meta, intermittency(y, info.launch_idx, stop, cfg.intermittency)], axis=1)
        series_parts.append(meta.loc[launched])

    series = pd.concat(series_parts, ignore_index=True)
    for col in ("launch_date", "first_sale_date"):
        series[col] = pd.to_datetime(series[col])
    series.to_parquet(out_dir / "series.parquet", index=False)

    cal = calendar.rename(columns={"date": "ds"})
    cal["ds"] = pd.to_datetime(cal["ds"])
    snap_cols = [c for c in cal.columns if c.startswith("snap_")]
    cal[[*CALENDAR_KEEP, *snap_cols]].to_parquet(out_dir / "calendar.parquet", index=False)

    launch = _sum_dicts(stats_parts)
    report = {
        "dataset": "m5",
        "subset": {
            "tag": cfg.subset.tag,
            **cfg.subset.model_dump(
                mode="json", exclude={"stores"} if cfg.subset.mode != "stores" else None
            ),
        },
        "output": {
            "series": len(series),
            "rows": launch["rows_in"] - launch["rows_dropped_pre_launch"],
            "stores": int(series["store_id"].nunique()),
            "first_date": str(pd.Timestamp(dates[0]).date()),
            "last_date": str(pd.Timestamp(dates[-1]).date()),
            "calendar_last_date": str(cal["ds"].max().date()),
        },
        "launch_trimming": launch,
        "intermittency_window": {
            "excludes_last_days": cfg.task.horizon,
            "window_end": str(pd.Timestamp(dates[stop - 1]).date()),
            **cfg.intermittency.model_dump(mode="json"),
        },
        "demand_class_counts": _class_counts(series),
        "demand_class_by_category": _class_by(series, "cat_id"),
    }
    return PrepareResult(out_dir=out_dir, report=report)


def _class_counts(series: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in series["demand_class"].value_counts().sort_index().items()}


def _class_by(series: pd.DataFrame, col: str) -> dict[str, str]:
    table = pd.crosstab(series[col].astype(str), series["demand_class"], normalize="index")
    return {
        str(idx): ", ".join(f"{c}: {v:.1%}" for c, v in row.items() if v > 0)
        for idx, row in table.iterrows()
    }


# ---------------------------------------------------------------- electricity pipeline


def electricity_to_daily(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """15-minute kW readings -> daily kWh, one column per client.

    UCI time labels mark the *end* of each 15-minute interval (the file starts at
    00:15 and the last label is 00:00 of the next year), so each label is shifted back
    by one step before taking the date. kW over 15 minutes / 4 = kWh. Days that do not
    have the expected number of readings are dropped and counted.
    """
    step = pd.Series(frame.index).diff().mode().iloc[0]
    per_day = pd.Timedelta(days=1) // step
    day = (frame.index - step).floor("D")
    counts = pd.Series(1, index=day).groupby(level=0).sum()
    complete = counts.index[counts == per_day]
    daily = frame.groupby(day).sum() / 4.0
    daily = daily.loc[daily.index.isin(complete)]
    daily.index.name = "ds"
    return daily, {
        "readings_per_full_day": int(per_day),
        "days_dropped_incomplete": int((counts != per_day).sum()),
    }


def prepare_electricity(raw_dir: Path, out_root: Path, cfg: DataConfig) -> PrepareResult:
    """Daily kWh per client in the same long format as M5 (no prices, no hierarchy)."""
    frame = pd.read_csv(
        raw_dir / cfg.electricity.data_file, sep=";", decimal=",", index_col=0, parse_dates=True
    ).astype("float32")
    daily, day_stats = electricity_to_daily(frame)

    y = daily.to_numpy(dtype="float32").T  # (n_series, n_days)
    info = find_launch(y)
    ids = pd.Index(daily.columns.astype(str))
    n, t = y.shape
    long = pd.DataFrame(
        {
            "unique_id": pd.Categorical(np.repeat(ids.to_numpy(), t), categories=ids),
            "ds": np.tile(daily.index.to_numpy(), n),
            "y": y.ravel(),
        }
    )
    long = long.loc[info.keep.ravel()].reset_index(drop=True)
    validate_long(long)

    out_dir = out_root / "electricity" / "daily"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    long.to_parquet(out_dir / "sales.parquet", index=False)

    launched = info.launch_idx < t
    dates = daily.index.to_numpy()
    series = pd.DataFrame({"unique_id": ids})
    series["launch_date"] = pd.to_datetime(
        np.where(launched, dates[np.minimum(info.launch_idx, t - 1)], None)
    )
    stop = t - cfg.task.horizon
    series = pd.concat([series, intermittency(y, info.launch_idx, stop, cfg.intermittency)], axis=1)
    series = series.loc[launched].reset_index(drop=True)
    series.to_parquet(out_dir / "series.parquet", index=False)

    report = {
        "dataset": "electricity",
        "output": {
            "series": len(series),
            "rows": len(long),
            "first_date": str(daily.index.min().date()),
            "last_date": str(daily.index.max().date()),
            "unit": "kWh per day",
        },
        "daily_aggregation": day_stats,
        "launch_trimming": launch_stats(y, None, info),
        "demand_class_counts": _class_counts(series),
    }
    return PrepareResult(out_dir=out_dir, report=report)


# ---------------------------------------------------------------- provenance + CLI


def raw_dataset_version(name: str, raw_dir: Path, manifest_path: Path) -> str:
    """Verify raw files against their manifest and return a short version id.

    The id is a hash of the manifest, so it changes only if the raw files change.

    Raises:
        RuntimeError: If the manifest is missing or a file does not match it.
    """
    if not manifest_path.is_file():
        raise RuntimeError(f"{manifest_path} not found: run `make data` first")
    problems = verify_manifest(manifest_path, raw_dir)
    if problems:
        raise RuntimeError("raw data does not match its manifest:\n  " + "\n  ".join(problems))
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:12]
    return f"{name}-raw-{digest}"


def write_report(result: PrepareResult, reports: Path, dataset_version: str) -> Path:
    """Save the run report next to the outputs and as Markdown/JSON in ``reports/``."""
    report = {**result.report, "dataset_version": dataset_version}
    text = json.dumps(report, indent=2, sort_keys=True, default=str) + "\n"
    (result.out_dir / "prepare_report.json").write_text(text, encoding="utf-8")
    suffix = report.get("subset", {}).get("tag", "daily")
    stem = reports / f"prepare_{report['dataset']}_{suffix}"
    reports.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(text, encoding="utf-8")
    md = render_markdown(report, None, title="Prepared data")
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    return stem.with_suffix(".md")


def _log_to_mlflow(
    report_md: Path, result: PrepareResult, raw_cfg: dict[str, Any], version: str, base: Path
) -> None:
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(base)
    name = f"prepare-{result.report['dataset']}"
    with tracked_run(name, project.tracking, raw_cfg, version, {"stage": "prepare"}):
        for key, value in result.report["output"].items():
            if isinstance(value, int):
                mlflow.log_metric(f"output_{key}", value)
        for key, value in result.report["launch_trimming"].items():
            mlflow.log_metric(key, value)
        for key, value in result.report["demand_class_counts"].items():
            mlflow.log_metric(f"class_{key}", value)
        mlflow.log_artifact(str(report_md))


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make prepare``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="m5")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    raw_cfg = deep_merge(load_yaml(args.base_config), load_yaml(args.config))
    cfg = load_data_config(args.config)
    if args.subset:
        cfg = cfg.model_copy(update={"subset": cfg.subset.model_copy(update={"mode": args.subset})})
        raw_cfg = deep_merge(raw_cfg, {"data": {"subset": {"mode": args.subset}}})

    raw, out, reports = Path(args.raw_dir), Path(args.out_dir), Path(args.reports_dir)
    jobs = {
        "m5": (prepare_m5, raw / cfg.m5.raw_subdir),
        "electricity": (prepare_electricity, raw / cfg.electricity.raw_subdir),
    }
    for name, (fn, raw_dir) in jobs.items():
        if args.dataset not in (name, "all"):
            continue
        version = raw_dataset_version(name, raw_dir, Path(args.manifest_dir) / f"{name}.json")
        print(f"[{name}] raw files match manifest ({version}); preparing ...", flush=True)
        result = fn(raw_dir, out, cfg)
        md = write_report(result, reports, version)
        print(f"[{name}] wrote {result.out_dir} and {md}")
        if not args.no_track:
            _log_to_mlflow(md, result, raw_cfg, version, Path(args.base_config))


if __name__ == "__main__":
    main()
