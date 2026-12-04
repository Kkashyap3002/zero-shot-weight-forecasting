"""Phase 3: exploratory analysis of the prepared M5 tables (``make eda``).

Reads the Phase 2 output for one subset, computes a fixed set of statistics, draws a few
figures and writes ``reports/eda_m5_<subset>.md``. The report states numbers only. What
they mean for modelling is written up separately (``docs/eda_findings.md``) after the
numbers have been looked at, so no conclusion is baked into code before the data is seen.

Each statistic answers a question a later phase depends on:

* closure days     -> do some dates need special handling (store closed)?
* weekday profile  -> how strong is the weekly cycle (baselines, season length)?
* yearly level     -> is growth real demand or just more items on sale?
* SNAP effect      -> is SNAP worth a feature, and for which category?
* event effect     -> are holiday/event flags worth features?
* price response   -> do sales move with price (price features, elasticity)?
* autocorrelation  -> which lags carry signal (lag features, seasonal naive)?
* demand classes   -> how many series are intermittent (metrics, loss choice)?

All statistics are descriptive. They show association, not cause: SNAP days, for
example, fall on fixed days of the month, so their effect is mixed with pay-day timing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import deep_merge, load_data_config, load_project_config, load_yaml

ACF_LAGS = (1, 7, 14, 28, 364)
PRICE_BINS = (0.0, 0.9, 0.98, 1.02, 1.1, np.inf)
PRICE_LABELS = ("<0.90", "0.90-0.98", "0.98-1.02", "1.02-1.10", ">1.10")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


# ---------------------------------------------------------------- loading


def load_prepared(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read ``sales/``, ``series.parquet`` and ``calendar.parquet`` from a Phase 2 folder."""
    sales = pd.read_parquet(folder / "sales")
    series = pd.read_parquet(folder / "series.parquet")
    calendar = pd.read_parquet(folder / "calendar.parquet")
    return sales, series, calendar


# ---------------------------------------------------------------- statistics


def daily_totals(sales: pd.DataFrame) -> pd.DataFrame:
    """Total units per day, how many series were on sale, and units per live series."""
    out = sales.groupby("ds").agg(total=("y", "sum"), live_series=("y", "size"))
    out["per_series"] = out["total"] / out["live_series"]
    return out


def closure_days(totals: pd.DataFrame, share: float = 0.1) -> list[str]:
    """Dates whose units per live series fall below ``share`` x the median (likely closed).

    Uses units *per series on sale*, not the raw total, so the early years (when few
    series had launched) are not mistaken for closures.
    """
    low = totals["per_series"] < share * totals["per_series"].median()
    return [str(d.date()) for d in totals.index[low]]


def weekday_profile(sales: pd.DataFrame) -> pd.DataFrame:
    """Mean units per series-day by weekday, per category, as an index (overall mean = 1)."""
    frame = sales.assign(weekday=sales["ds"].dt.day_name(), cat=sales["cat_id"].astype(str))
    means = frame.pivot_table(index="weekday", columns="cat", values="y", aggfunc="mean")
    means = means.reindex(list(WEEKDAYS))
    return means / means.mean()


def yearly_level(totals: pd.DataFrame) -> pd.DataFrame:
    """Per calendar year: days covered, mean daily total, mean live series, units per series."""
    by_year = totals.groupby(totals.index.year)
    out = pd.DataFrame(
        {
            "days": by_year.size(),
            "mean_daily_total": by_year["total"].mean(),
            "mean_live_series": by_year["live_series"].mean(),
            "units_per_series": by_year["per_series"].mean(),
        }
    )
    out.index.name = "year"
    return out


def snap_effect(sales: pd.DataFrame) -> pd.DataFrame:
    """Mean units per series-day on SNAP vs non-SNAP days, per state and category."""
    frame = sales.assign(state=sales["state_id"].astype(str), cat=sales["cat_id"].astype(str))
    table = frame.pivot_table(index=["state", "cat"], columns="snap", values="y", aggfunc="mean")
    table = table.rename(columns={0: "non_snap", 1: "snap"})
    table["ratio"] = table["snap"] / table["non_snap"]
    return table


def event_effect(sales: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Mean units per series-day by event type, relative to days without any event."""
    events = calendar.set_index("ds")["event_type_1"].astype("string").fillna("none")
    frame = sales[["ds", "y"]].assign(event=sales["ds"].map(events))
    out = frame.groupby("event").agg(days=("ds", "nunique"), mean_units=("y", "mean"))
    out["ratio_to_no_event"] = out["mean_units"] / out.loc["none", "mean_units"]
    return out


def price_response(sales: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """How sales vary when a series' price is above or below its own usual (median) price.

    Each row's price is divided by that series' median price, and its sales by that
    series' mean sales, so big and small items can be pooled. Rows are then grouped into
    relative-price bands.

    Returns:
        A table (band x category) of mean relative sales and row counts, plus summary
        numbers: share of series whose price ever changes.
    """
    priced = sales.loc[sales["sell_price"].notna(), ["unique_id", "cat_id", "y", "sell_price"]]
    grouped = priced.groupby("unique_id", observed=True)
    median_price = grouped["sell_price"].transform("median")
    mean_y = grouped["y"].transform("mean")
    usable = mean_y > 0
    rel = pd.DataFrame(
        {
            "cat": priced["cat_id"].astype(str)[usable],
            "band": pd.cut(
                (priced["sell_price"] / median_price)[usable],
                bins=PRICE_BINS,
                labels=PRICE_LABELS,
                right=False,
            ),
            "rel_sales": (priced["y"] / mean_y)[usable],
        }
    )
    mean = rel.pivot_table(
        index="band", columns="cat", values="rel_sales", aggfunc="mean", observed=False
    )
    rows = rel.pivot_table(
        index="band", columns="cat", values="rel_sales", aggfunc="size", observed=False
    )
    table = pd.concat({"mean": mean, "rows": rows.fillna(0).astype("int64")}, axis=1).reindex(
        list(PRICE_LABELS)
    )
    changes = grouped["sell_price"].nunique()
    summary = {"share_of_series_with_price_change": float((changes > 1).mean())}
    return table, summary


def autocorrelation(values: pd.Series, lags: tuple[int, ...] = ACF_LAGS) -> dict[int, float]:
    """Autocorrelation of a daily series at the given lags (pairs with gaps are skipped)."""
    return {lag: float(values.autocorr(lag)) for lag in lags if lag < len(values)}


def category_acf(sales: pd.DataFrame, closed: list[str]) -> pd.DataFrame:
    """Autocorrelation of each category's daily total, with closure days removed."""
    totals = sales.pivot_table(
        index="ds", columns=sales["cat_id"].astype(str), values="y", aggfunc="sum"
    )
    totals.loc[totals.index.isin(pd.to_datetime(closed))] = np.nan
    return pd.DataFrame({cat: autocorrelation(totals[cat]) for cat in totals.columns})


def zero_share(sales: pd.DataFrame) -> pd.Series:
    """Share of series-days with zero sales (after launch), per category."""
    return (sales["y"] == 0).groupby(sales["cat_id"].astype(str)).mean()


def demand_classes(series: pd.DataFrame) -> pd.DataFrame:
    """Share of each Syntetos-Boylan class within each category."""
    return pd.crosstab(series["cat_id"].astype(str), series["demand_class"], normalize="index")


# ---------------------------------------------------------------- figures

# Categorical slots 1-3 of the reference palette (validated for <=3 series on light).
CAT_COLORS = {"FOODS": "#257de0", "HOBBIES": "#f47230", "HOUSEHOLD": "#00b894"}
INK, INK_SOFT, GRID = "#191919", "#666666", "#e5e5e5"


def _style(ax: Any, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=INK_SOFT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT)


def make_figures(
    sales: pd.DataFrame,
    series: pd.DataFrame,
    totals: pd.DataFrame,
    closed: list[str],
    weekday: pd.DataFrame,
    out_dir: Path,
    cutoffs: tuple[float, float] = (1.32, 0.49),
) -> list[Path]:
    """Draw the EDA figures as PNGs; returns their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # 1. Units per day and series on sale: two panels, one axis each (never dual-axis).
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=(2, 1))
    top.plot(totals.index, totals["total"], color="#c8d9f0", linewidth=0.8, label="daily")
    top.plot(
        totals.index,
        totals["total"].rolling(28, center=True).mean(),
        color=CAT_COLORS["FOODS"],
        linewidth=2,
        label="28-day mean",
    )
    closed_ts = pd.to_datetime(closed)
    top.scatter(
        closed_ts, totals.loc[closed_ts, "total"], s=36, color=INK, zorder=3, label="closure days"
    )
    top.legend(frameon=False, loc="upper left")
    _style(top, "Units sold per day (all series in subset)", "units")
    bottom.plot(totals.index, totals["live_series"], color=INK_SOFT, linewidth=2)
    _style(bottom, "Series on sale", "series")
    fig.tight_layout()
    paths.append(_save(fig, out_dir / "daily_total.png", plt))

    # 2. Category trends, each category's 28-day mean indexed to its first full year.
    fig, ax = plt.subplots(figsize=(10, 4))
    by_cat = sales.pivot_table(
        index="ds", columns=sales["cat_id"].astype(str), values="y", aggfunc="sum"
    )
    smooth = by_cat.rolling(28, center=True).mean()
    for cat in smooth.columns:
        ax.plot(smooth.index, smooth[cat], color=CAT_COLORS.get(cat, INK), linewidth=2, label=cat)
    ax.legend(frameon=False, loc="upper left")
    _style(ax, "Units per day by category (28-day mean)", "units")
    fig.tight_layout()
    paths.append(_save(fig, out_dir / "category_trend.png", plt))

    # 3. Weekday profile.
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(weekday.index))
    for cat in weekday.columns:
        ax.plot(
            x,
            weekday[cat],
            color=CAT_COLORS.get(cat, INK),
            linewidth=2,
            marker="o",
            markersize=6,
            label=cat,
        )
    ax.axhline(1.0, color=INK_SOFT, linewidth=0.8, linestyle=":")
    ax.set_xticks(x, [d[:3] for d in weekday.index])
    ax.legend(frameon=False)
    _style(ax, "Weekday profile (1.0 = category's average day)", "index")
    fig.tight_layout()
    paths.append(_save(fig, out_dir / "weekday_profile.png", plt))

    # 4. ADI vs CV2: one colour; the classes are the four quadrants of the cut-off lines.
    fig, ax = plt.subplots(figsize=(7, 5))
    pts = series.dropna(subset=["adi", "cv2"])
    ax.scatter(
        pts["adi"],
        pts["cv2"].clip(lower=1e-3),
        s=8,
        alpha=0.35,
        color=CAT_COLORS["FOODS"],
        linewidths=0,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(cutoffs[0], color=INK, linewidth=1)
    ax.axhline(cutoffs[1], color=INK, linewidth=1)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    for text, xy in (
        ("smooth", (0.02, 0.02)),
        ("intermittent", (0.98, 0.02)),
        ("erratic", (0.02, 0.97)),
        ("lumpy", (0.98, 0.97)),
    ):
        ax.annotate(
            text,
            xy,
            xycoords="axes fraction",
            color=INK,
            fontsize=9,
            ha="left" if xy[0] < 0.5 else "right",
            va="bottom" if xy[1] < 0.5 else "top",
        )
    ax.set_xlabel("ADI (days per non-zero day, log)", color=INK_SOFT)
    _style(ax, "Demand classes (Syntetos-Boylan)", "CV² of non-zero sizes (log)")
    fig.tight_layout()
    paths.append(_save(fig, out_dir / "demand_classes.png", plt))
    return paths


def _save(fig: Any, path: Path, plt: Any) -> Path:
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- report


def _table(frame: pd.DataFrame | pd.Series, digits: int = 3) -> str:
    """Small Markdown table without the optional ``tabulate`` dependency."""
    frame = frame.to_frame() if isinstance(frame, pd.Series) else frame
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy()
        frame.columns = [" ".join(map(str, c)) for c in frame.columns]
    index_name = frame.index.name or ""
    if isinstance(frame.index, pd.MultiIndex):
        index_name = " / ".join(map(str, frame.index.names))
    header = [index_name, *map(str, frame.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    columns = [frame[c].tolist() for c in frame.columns]  # column-wise keeps int dtypes
    for i, idx in enumerate(frame.index):
        label = " / ".join(map(str, idx)) if isinstance(idx, tuple) else str(idx)
        cells = [_cell(col[i], digits) for col in columns]
        lines.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(lines)


def _cell(value: Any, digits: int) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "-"
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.{digits}f}"
    return str(value)


def run_eda(
    folder: Path, reports: Path, tag: str, cutoffs: tuple[float, float] = (1.32, 0.49)
) -> tuple[Path, dict[str, float], list[Path]]:
    """Compute everything, draw figures, write the report.

    Returns:
        Report path, headline metrics (for MLflow), figure paths.
    """
    sales, series, calendar = load_prepared(folder)
    totals = daily_totals(sales)
    closed = closure_days(totals)
    weekday = weekday_profile(sales)
    yearly = yearly_level(totals)
    snap = snap_effect(sales)
    events = event_effect(sales, calendar)
    price_table, price_summary = price_response(sales)
    total_open = totals["total"].where(~totals.index.isin(pd.to_datetime(closed)))
    acf_total = autocorrelation(total_open)
    acf_cat = category_acf(sales, closed)
    zeros = zero_share(sales)
    classes = demand_classes(series)

    fig_dir = reports / "figures" / f"eda_m5_{tag}"
    figures = make_figures(sales, series, totals, closed, weekday, fig_dir, cutoffs)

    headline = {
        "series": float(sales["unique_id"].nunique()),
        "closure_days": float(len(closed)),
        **{
            f"weekday_max_over_min_{c}": float(weekday[c].max() / weekday[c].min())
            for c in weekday.columns
        },
        **{f"acf_total_lag{lag}": v for lag, v in acf_total.items()},
        **{f"snap_ratio_{s}_{c}": float(r) for (s, c), r in snap["ratio"].items()},
        **{f"zero_share_{c}": float(v) for c, v in zeros.items()},
        **price_summary,
    }

    rel = lambda p: p.relative_to(reports).as_posix()  # noqa: E731
    sections = [
        f"# EDA: m5 ({tag})",
        "",
        "Numbers only. Interpretation and modelling decisions: `docs/eda_findings.md`.",
        f"Data: `{folder.as_posix()}`. All statistics are descriptive (association, not cause).",
        "",
        "## Overview",
        "",
        f"- Series: {sales['unique_id'].nunique():,}; series-days: {len(sales):,}",
        f"- Dates: {totals.index.min().date()} to {totals.index.max().date()}",
        f"- Closure days (units per series on sale < 10% of median): {', '.join(closed) or 'none'}",
        "",
        f"![daily total]({rel(figures[0])})",
        "",
        "## Yearly level (is growth more demand, or more series on sale?)",
        "",
        _table(yearly),
        "",
        f"![category trend]({rel(figures[1])})",
        "",
        "## Weekday profile (index, 1.0 = category's average day)",
        "",
        _table(weekday),
        "",
        f"![weekday profile]({rel(figures[2])})",
        "",
        "## Autocorrelation of daily totals (closure days removed)",
        "",
        _table(pd.DataFrame({"all": acf_total}).join(acf_cat).rename_axis("lag")),
        "",
        "## SNAP: mean units per series-day",
        "",
        _table(snap),
        "",
        "## Events: mean units per series-day by event type",
        "",
        _table(events),
        "",
        "## Price relative to the series' median price -> sales relative to its mean",
        "",
        f"- Share of series whose price changes at least once: "
        f"{price_summary['share_of_series_with_price_change']:.1%}",
        "",
        _table(price_table),
        "",
        "## Zero days after launch, by category",
        "",
        _table(zeros.rename("zero_share")),
        "",
        "## Demand classes by category (share of series)",
        "",
        _table(classes),
        "",
        f"![demand classes]({rel(figures[3])})",
        "",
    ]
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / f"eda_m5_{tag}.md"
    path.write_text("\n".join(sections), encoding="utf-8")
    path.with_suffix(".json").write_text(
        json.dumps(headline, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path, headline, figures


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make eda``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    cfg = load_data_config(args.config)
    raw_cfg = deep_merge(load_yaml(args.base_config), load_yaml(args.config))
    if args.subset:
        cfg = cfg.model_copy(update={"subset": cfg.subset.model_copy(update={"mode": args.subset})})
        raw_cfg = deep_merge(raw_cfg, {"data": {"subset": {"mode": args.subset}}})
    tag = cfg.subset.tag
    folder = Path(args.processed_dir) / "m5" / tag
    if not (folder / "series.parquet").is_file():
        raise SystemExit(f"{folder} not found: run `make prepare` first (same subset)")

    cutoffs = (cfg.intermittency.adi_cutoff, cfg.intermittency.cv2_cutoff)
    report, headline, figures = run_eda(folder, Path(args.reports_dir), tag, cutoffs)
    print(f"wrote {report} and {len(figures)} figures")
    if args.no_track:
        return

    import mlflow

    from forecast_lab.tracking import tracked_run

    prep = json.loads((folder / "prepare_report.json").read_text(encoding="utf-8"))
    project = load_project_config(args.base_config)
    tags = {"stage": "eda", "subset": tag}
    with tracked_run("eda-m5", project.tracking, raw_cfg, prep["dataset_version"], tags):
        mlflow.log_metrics({k: v for k, v in headline.items() if np.isfinite(v)})
        mlflow.log_artifact(str(report))
        for fig in figures:
            mlflow.log_artifact(str(fig), artifact_path="figures")


if __name__ == "__main__":
    main()
