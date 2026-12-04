"""Phase 4: write the backtest plan for a prepared dataset (``make backtest-plan``).

No model is involved. The plan shows, for every window, exactly which dates are used for
training and which are scored, so the evaluation set-up can be checked on the real data
before any model sees it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from forecast_lab.config import BacktestConfig, load_backtest_config, load_data_config
from forecast_lab.evaluation.splits import Window, drop_excluded_days, make_windows, split


def plan_table(sales: pd.DataFrame, windows: list[Window], cfg: BacktestConfig) -> pd.DataFrame:
    """One row per window: dates, rows and series used, and what is left out."""
    rows = []
    for w in windows:
        train, actual = split(sales, w)
        in_window = sales["ds"].between(w.test_start, w.test_end)
        launched_inside = (
            sales.loc[in_window, "unique_id"].nunique() - actual["unique_id"].nunique()
        )
        scored = drop_excluded_days(actual, cfg.exclude_mmdd)
        rows.append(
            {
                "window": w.name,
                "role": w.role,
                "train_end": str(w.train_end.date()),
                "test_start": str(w.test_start.date()),
                "test_end": str(w.test_end.date()),
                "train_rows": len(train),
                "scored_series": actual["unique_id"].nunique(),
                "scored_rows": len(scored),
                "excluded_rows": len(actual) - len(scored),
                "series_launched_in_window": launched_inside,
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=["m5", "electricity"], default="m5")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--config", default="configs/backtest.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args(argv)

    cfg = load_backtest_config(args.config)
    data_cfg = load_data_config(args.data_config)
    if args.subset:
        subset = data_cfg.subset.model_copy(update={"mode": args.subset})
        data_cfg = data_cfg.model_copy(update={"subset": subset})
    tag = data_cfg.subset.tag if args.dataset == "m5" else "daily"
    folder = Path(args.processed_dir) / args.dataset / tag
    if not folder.is_dir():
        raise SystemExit(f"{folder} not found: run `make prepare` first")
    source = folder / "sales" if (folder / "sales").is_dir() else folder / "sales.parquet"
    sales = pd.read_parquet(source, columns=["unique_id", "ds", "y"])

    windows = make_windows(sales["ds"].max(), cfg.horizon, cfg.n_val_windows, cfg.step)
    table = plan_table(sales, windows, cfg)
    levels = ", ".join("+".join(k) if k else "total" for k in cfg.levels_for(args.dataset))
    lines = [
        f"# Backtest plan: {args.dataset} ({tag})",
        "",
        f"- Horizon {cfg.horizon} days; {cfg.n_val_windows} validation windows, "
        f"{cfg.step} days apart, then the locked test window.",
        f"- Never scored (month-day): {', '.join(cfg.exclude_mmdd) or 'none'}",
        f"- Point metric: WRMSSE over levels: {levels}",
        f"- Quantiles: {', '.join(f'{q:g}' for q in cfg.quantiles)}",
        "",
        "| " + " | ".join(table.columns) + " |",
        "|" + "---|" * len(table.columns),
        *(
            "| " + " | ".join(f"{v:,}" if isinstance(v, int) else str(v) for v in row) + " |"
            for row in table.itertuples(index=False, name=None)
        ),
        "",
    ]
    out = Path(args.reports_dir) / f"backtest_plan_{args.dataset}_{tag}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
