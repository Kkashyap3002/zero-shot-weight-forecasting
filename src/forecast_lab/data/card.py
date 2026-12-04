"""Data cards: facts about a raw dataset, computed from the files themselves.

Nothing here is hard-coded from memory or papers. Every number comes from reading the
raw files, so the card can be quoted in the README. Run: ``make data-card``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import ElectricityConfig, M5Config, load_data_config

M5_ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

# The 12 M5 aggregation levels: which id columns define a "series" at each level.
M5_LEVELS: dict[int, list[str]] = {
    1: [],
    2: ["state_id"],
    3: ["store_id"],
    4: ["cat_id"],
    5: ["dept_id"],
    6: ["state_id", "cat_id"],
    7: ["state_id", "dept_id"],
    8: ["store_id", "cat_id"],
    9: ["store_id", "dept_id"],
    10: ["item_id"],
    11: ["item_id", "state_id"],
    12: ["item_id", "store_id"],
}


def leading_zero_stats(values: np.ndarray) -> dict[str, float]:
    """Summarise zeros that occur *before* a series' first non-zero value.

    For retail data these usually mean "not on sale yet", not "nobody wanted it", so
    they must not be treated as real demand (Phase 2).

    Args:
        values: Array of shape (n_series, n_steps).
    """
    n_series, n_steps = values.shape
    nonzero = values > 0
    has_sale = nonzero.any(axis=1)
    leading = np.where(has_sale, nonzero.argmax(axis=1), n_steps)
    zeros = (values == 0).sum(axis=1)
    live_len = n_steps - leading
    live_zero_frac = np.divide(
        zeros - leading, live_len, out=np.full(n_series, np.nan), where=live_len > 0
    )
    return {
        "series_never_sold": int((~has_sale).sum()),
        "series_with_leading_zeros": int((leading > 0).sum()),
        "leading_zero_cells_share": float(leading.sum() / values.size),
        "zero_share_all_cells": float((values == 0).mean()),
        "zero_share_after_first_sale": float((zeros - leading).sum() / max(int(live_len.sum()), 1)),
        "median_series_zero_share_after_first_sale": float(np.nanmedian(live_zero_frac)),
        "series_over_half_zeros_after_first_sale": int(np.nansum(live_zero_frac > 0.5)),
    }


def m5_card(raw_dir: Path, cfg: M5Config) -> dict[str, Any]:
    """Compute the M5 data card from the three raw files."""
    calendar = pd.read_csv(raw_dir / cfg.calendar_file, parse_dates=["date"])
    header = pd.read_csv(raw_dir / cfg.sales_file, nrows=0).columns
    day_cols = [c for c in header if c.startswith("d_")]
    dtypes: dict[str, str] = {c: "int32" for c in day_cols}
    dtypes.update({c: "category" for c in M5_ID_COLS[1:]})
    sales = pd.read_csv(raw_dir / cfg.sales_file, dtype=dtypes)

    dates = calendar.set_index("d")["date"].reindex(day_cols)
    if dates.isna().any():
        raise ValueError("sales day columns missing from calendar.csv")
    values = sales[day_cols].to_numpy()

    levels = {
        level: 1 if not cols else int(len(sales[cols].drop_duplicates()))
        for level, cols in M5_LEVELS.items()
    }

    prices = pd.read_csv(
        raw_dir / cfg.prices_file,
        dtype={"store_id": "category", "item_id": "category"},
    )
    snap_cols = [c for c in calendar.columns if c.startswith("snap_")]

    return {
        "dataset": "m5",
        "sales_file": cfg.sales_file,
        "sales": {
            "bottom_level_series": len(sales),
            "day_columns": len(day_cols),
            "series_day_cells": int(values.size),
            "first_date": str(dates.iloc[0].date()),
            "last_date": str(dates.iloc[-1].date()),
            "max_daily_units": int(values.max()),
            "negative_values": int((values < 0).sum()),
            **leading_zero_stats(values),
        },
        "hierarchy_series_per_level": levels,
        "hierarchy_total_series": int(sum(levels.values())),
        "categories": sorted(map(str, sales["cat_id"].unique())),
        "states": sorted(map(str, sales["state_id"].unique())),
        "calendar": {
            "rows": len(calendar),
            "first_date": str(calendar["date"].min().date()),
            "last_date": str(calendar["date"].max().date()),
            "days_with_event": int(calendar["event_name_1"].notna().sum()),
            "snap_day_share": {c: float(calendar[c].mean()) for c in snap_cols},
        },
        "prices": {
            "rows": len(prices),
            "items": int(prices["item_id"].nunique()),
            "stores": int(prices["store_id"].nunique()),
            "first_wm_yr_wk": int(prices["wm_yr_wk"].min()),
            "last_wm_yr_wk": int(prices["wm_yr_wk"].max()),
            "null_prices": int(prices["sell_price"].isna().sum()),
            "min_price": float(prices["sell_price"].min()),
            "max_price": float(prices["sell_price"].max()),
        },
    }


def electricity_card(raw_dir: Path, cfg: ElectricityConfig) -> dict[str, Any]:
    """Compute the UCI electricity data card (semicolon CSV, decimal comma)."""
    frame = pd.read_csv(
        raw_dir / cfg.data_file, sep=";", decimal=",", index_col=0, parse_dates=True
    )
    step = pd.Series(frame.index).diff().mode().iloc[0]
    values = frame.to_numpy(dtype="float64")
    return {
        "dataset": "electricity",
        "rows": len(frame),
        "series": frame.shape[1],
        "first_timestamp": str(frame.index.min()),
        "last_timestamp": str(frame.index.max()),
        "most_common_step": str(step),
        "nan_cells": int(np.isnan(values).sum()),
        "negative_values": int((values < 0).sum()),
        **leading_zero_stats(np.nan_to_num(values.T)),
    }


def render_markdown(
    card: dict[str, Any], manifest: dict[str, Any] | None, title: str = "Data card"
) -> str:
    """Render a card dict as readable Markdown (flat sections, one table each)."""
    lines = [f"# {title}: {card['dataset']}", ""]
    if manifest:
        lines += ["## Files (from manifest)", "", "| file | bytes | sha256 |", "|---|---|---|"]
        for name, info in manifest["files"].items():
            lines.append(f"| {name} | {info['bytes']:,} | `{info['sha256'][:16]}...` |")
        lines.append("")
    for key, value in card.items():
        if key == "dataset":
            continue
        lines.append(f"## {key.replace('_', ' ')}")
        lines.append("")
        if isinstance(value, dict):
            lines += ["| field | value |", "|---|---|"]
            lines += [f"| {k} | {_fmt(v)} |" for k, v in value.items()]
        else:
            lines.append(_fmt(value))
        lines.append("")
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_fmt(v)}" for k, v in value.items())
    return str(value)


def write_card(card: dict[str, Any], reports: Path, manifest_path: Path) -> Path:
    """Save the card as ``.json`` and ``.md`` in ``reports/``; return the Markdown path."""
    reports.mkdir(parents=True, exist_ok=True)
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    )
    stem = reports / f"data_card_{card['dataset']}"
    stem.with_suffix(".json").write_text(
        json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md_path = stem.with_suffix(".md")
    md_path.write_text(render_markdown(card, manifest), encoding="utf-8")
    return md_path


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="all")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args(argv)

    cfg = load_data_config(args.config)
    raw, manifests, reports = Path(args.raw_dir), Path(args.manifest_dir), Path(args.reports_dir)
    if args.dataset in ("m5", "all"):
        card = m5_card(raw / cfg.m5.raw_subdir, cfg.m5)
        print(f"wrote {write_card(card, reports, manifests / 'm5.json')}")
    if args.dataset in ("electricity", "all"):
        card = electricity_card(raw / cfg.electricity.raw_subdir, cfg.electricity)
        print(f"wrote {write_card(card, reports, manifests / 'electricity.json')}")


if __name__ == "__main__":
    main()
