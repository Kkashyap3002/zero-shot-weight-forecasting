"""Phase 10b-2: the final comparison on the test window (``make final``).

Reads the saved test forecasts written by ``make final-run`` and the saved validation forecasts;
trains nothing. Following ``docs/test_plan.md`` (FROZEN) and D-063 it reports:

1. Test WRMSSE, RMSSE per level, bias, and error by forecast week, for every model.
2. WRMSSE in each of the 4 windows (val_3, val_2, val_1, test) and window wins.
3. Conformal quantiles on the test window: each entry's Phase 9 combination, calibrated on the
   validation residuals (``all``: val_3 + val_2 + val_1; ``last``: val_1), scored with WSPL and
   interval coverage and width.
4. The paired bootstrap over series (seed 42): WRMSSE 500 resamples with every level rebuilt;
   WSPL and item x store RMSSE 2,000 resamples.
5. The plan's rule for the primary comparison, ``timesfm_3p0`` against ``lightgbm_tuned``:
   better only if the 95% bootstrap interval of the difference excludes 0 *and* it wins at
   least 3 of the windows.
6. The business translation: upper conformal quantiles as order-up-to levels.

It refuses to run unless the plan is FROZEN; the test forecasts it reads were produced under the
guards of ``make final-run``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_lab.config import (
    BacktestConfig,
    ConformalConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_models_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepared import dataset_version, load_sales, prepared_dir
from forecast_lab.evaluation.bootstrap import (
    HierarchyBootstrap,
    interval,
    per_series_terms,
    resample_counts,
    weighted_mean,
)
from forecast_lab.evaluation.metrics import KEYS, WindowScorer, quantile_col
from forecast_lab.evaluation.splits import Window, split
from forecast_lab.pipeline.backtest import (
    _md_table,
    locked_window,
    sales_columns,
    validation_windows,
)
from forecast_lab.pipeline.conformal_backtest import prepare_windows, uncertainty_scores
from forecast_lab.pipeline.final_run import PLAN_PATH, TEST_FORECASTS, check_plan
from forecast_lab.pipeline.horizon import load_forecasts, week_days
from forecast_lab.uncertainty.conformal import Calibration, ConformalSpec, scaled_residuals

# The frozen test set (docs/test_plan.md, section 2), point forecasts only.
MODELS: tuple[str, ...] = (
    "lightgbm_tuned",
    "lightgbm",
    "linear_ridge",
    "dlinear",
    "timesfm_3p0",
    "timesfm_2p5",
    "seasonal_mean",
    "seasonal_naive",
    "moving_average",
    "ses",
    "croston_sba",
    "tsb",
    "empirical_quantiles",
    "naive",
    "timesfm_3p0_median",
    "timesfm_2p5_median",
)
PRIMARY = ("timesfm_3p0", "lightgbm_tuned")  # (challenger, reference)
NO_CLAIMS = ("timesfm_2p5", "timesfm_2p5_median")  # likely saw M5 in pretraining (D-060)
MIN_WINS = 3
SEED = 42
N_WRMSSE = 500
N_SERIES = 2000
ORDER_UP_TO = (0.835, 0.975, 0.995)


# ---------------------------------------------------------------- point accuracy


def point_scores(
    scorer: WindowScorer, forecasts: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Every metric per model on the test window, plus per-series RMSSE tables."""
    rows, bottoms = {}, {}
    for model, fc in forecasts.items():
        metrics, bottom = scorer.score_detail(fc[[*KEYS, "y_hat"]])
        rows[model] = metrics
        bottoms[model] = bottom
    table = pd.DataFrame(rows).T.sort_values("wrmsse")
    return table, bottoms


def week_scores(
    scorer: WindowScorer, forecasts: dict[str, pd.DataFrame], window: Window, horizon: int
) -> pd.DataFrame:
    """WRMSSE per forecast week (scales and weights of the full window)."""
    out = {}
    for week, days in week_days(window, horizon).items():
        part = scorer.restricted(days)
        out[f"week {week}"] = {
            m: part.score(fc.loc[fc["ds"].isin(days), [*KEYS, "y_hat"]])["wrmsse"]
            for m, fc in forecasts.items()
        }
    return pd.DataFrame(out).sort_values("week 1")


def window_table(
    sales: pd.DataFrame,
    val_forecasts: dict[str, dict[str, pd.DataFrame]],
    test: pd.Series,
    cfg: BacktestConfig,
    dataset: str,
) -> pd.DataFrame:
    """WRMSSE per window (val_3, val_2, val_1, test) for every model with all four."""
    cols: dict[str, dict[str, float]] = {}
    for window in validation_windows(sales, cfg):
        train, actual = split(sales, window)
        scorer = WindowScorer(train, actual, cfg, dataset)
        cols[window.name] = {
            m: scorer.score(by_w[window.name][[*KEYS, "y_hat"]])["wrmsse"]
            for m, by_w in val_forecasts.items()
        }
    table = pd.DataFrame(cols)
    table["test"] = test
    return table.dropna().sort_values("test")


def wins(table: pd.DataFrame, a: str, b: str) -> tuple[int, int, int]:
    """Windows where ``a`` is lower, where ``b`` is lower, and the number of windows."""
    return (
        int((table.loc[a] < table.loc[b]).sum()),
        int((table.loc[b] < table.loc[a]).sum()),
        len(table.columns),
    )


# ---------------------------------------------------------------- conformal on test


def best_entries(choice: dict) -> dict[str, dict]:
    """Per model, the method with the lowest validation WSPL (Phase 9 JSON ``chosen``)."""
    best: dict[str, dict] = {}
    for entry in choice.values():
        model = entry["model"]
        if model not in best or entry["wspl"] < best[model]["wspl"]:
            best[model] = entry
    return best


def conformal_test(
    sales: pd.DataFrame,
    val_forecasts: dict[str, dict[str, pd.DataFrame]],
    test_forecasts: dict[str, pd.DataFrame],
    choice: dict,
    cfg: BacktestConfig,
    conf: ConformalConfig,
    dataset: str,
    window: Window,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Apply each chosen Phase 9 combination to the test forecasts and score it.

    Returns:
        Quantile forecasts per entry (``model / method``) and one row of metrics per entry.
    """
    quantiles = cfg.quantiles
    val = prepare_windows(sales, cfg, conf, dataset)  # oldest first; val_1 is last
    train, actual = split(sales, window)
    scorer = WindowScorer(train, actual, cfg, dataset)
    from forecast_lab.uncertainty.conformal import series_scale

    out, rows = {}, {}
    for key, entry in choice.items():
        model, method = entry["model"], entry["method"]
        if model not in test_forecasts or model not in val_forecasts:
            continue
        fc = test_forecasts[model]
        if method == "native":
            quantile_fc = fc
        else:
            spec = ConformalSpec(scale=entry["scale"], grouping=entry["grouping"], base=method)
            used = val if entry["calibration"] == "all" else val[-1:]
            residuals = [
                scaled_residuals(
                    val_forecasts[model][pw.window.name],
                    pw.scorer.actual,
                    pw.scales[spec.scale],
                    pw.window.test_start,
                    quantiles,
                    spec,
                )
                for pw in used
            ]
            cal = Calibration.fit(residuals, quantiles, spec)
            scale = series_scale(train, cfg.horizon, spec.scale, conf.scale_floor)
            quantile_fc = cal.apply(fc, scale, window.test_start)
        out[key] = quantile_fc
        rows[key] = {
            "scale": entry.get("scale", "-"),
            "grouping": entry.get("grouping", "-"),
            "calibration": entry.get("calibration", "-"),
            "val_wspl": entry["wspl"],
        } | uncertainty_scores(scorer, quantile_fc, quantiles)
    return out, pd.DataFrame(rows).T.sort_values("wspl")


# ---------------------------------------------------------------- bootstrap


def bootstrap(
    train: pd.DataFrame,
    scorer: WindowScorer,
    point_fc: dict[str, pd.DataFrame],
    quantile_fc: dict[str, pd.DataFrame],
    bottoms: dict[str, pd.DataFrame],
    cfg: BacktestConfig,
    dataset: str,
    n_wrmsse: int = N_WRMSSE,
    n_series: int = N_SERIES,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Bootstrap draws: one row per resample, one column per model (or entry).

    Returns:
        ``{"wrmsse": ..., "rmsse_unique_id": ..., "wspl": ...}``.
    """
    boot = HierarchyBootstrap(train, scorer.actual, cfg.levels_for(dataset), cfg.horizon)
    errors = {m: boot.errors(fc) for m, fc in point_fc.items()}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_wrmsse):
        res = boot.wrmsse(resample_counts(rng, boot.n_series), errors)
        draws.append({m: v[0] for m, v in res.items()})
    item_weights = {
        m: b.set_index("unique_id")["weight"].reindex(boot.ids) for m, b in bottoms.items()
    }
    rmsse = {
        m: b.set_index("unique_id")["rmsse"].reindex(boot.ids).to_numpy()
        for m, b in bottoms.items()
    }
    abs_stats = scorer.stats.bottom_abs
    wspl_terms = {}
    for key, fc in quantile_fc.items():
        cols = [quantile_col(q) for q in cfg.quantiles]
        scored = scorer.actual.merge(
            fc[[*KEYS, *cols]].astype({"unique_id": str}), on=KEYS, how="left"
        )
        wspl_terms[key] = per_series_terms(scored, boot.ids, cfg.quantiles, abs_stats["scale"])
    abs_w = abs_stats["weight"].reindex(boot.ids).fillna(0.0).to_numpy()
    rng = np.random.default_rng(seed)
    item_rows, wspl_rows = [], []
    for _ in range(n_series):
        c = resample_counts(rng, boot.n_series)
        item_rows.append(
            {m: weighted_mean(rmsse[m], item_weights[m].fillna(0.0).to_numpy(), c) for m in rmsse}
        )
        wspl_rows.append({k: weighted_mean(t, abs_w, c) for k, t in wspl_terms.items()})
    return {
        "wrmsse": pd.DataFrame(draws),
        "rmsse_unique_id": pd.DataFrame(item_rows),
        "wspl": pd.DataFrame(wspl_rows),
    }


def paired(draws: pd.DataFrame, full: pd.Series, a: str, b: str) -> dict[str, float]:
    """Difference ``a - b`` on the full sample and its 95% bootstrap interval."""
    diff = (draws[a] - draws[b]).to_numpy()
    lo, hi = interval(diff)
    return {
        "a": full[a],
        "b": full[b],
        "diff": float(full[a] - full[b]),
        "ci_low": lo,
        "ci_high": hi,
        "share_a_lower": float((diff < 0).mean()),
    }


def verdict(stat: dict[str, float], wins_a: int, wins_b: int, a: str, b: str) -> str:
    """The plan's rule: interval excludes 0 *and* at least ``MIN_WINS`` window wins."""
    if stat["ci_high"] < 0 and wins_a >= MIN_WINS:
        return f"{a} better"
    if stat["ci_low"] > 0 and wins_b >= MIN_WINS:
        return f"{b} better"
    return "no clear difference"


# ---------------------------------------------------------------- business translation


def business_table(
    actual: pd.DataFrame,
    prices: pd.DataFrame,
    point_fc: dict[str, pd.DataFrame],
    quantile_fc: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stock levels at the upper quantiles, and point errors in units and dollars.

    Returns:
        ``(inventory, point)``. Inventory: per entry and quantile, the share of item-days with
        demand above the level (stockout rate), mean units short and in excess per item-day, and
        total dollars short and in excess over the window. Point: MAE in units and total absolute
        error in dollars.
    """
    base = actual[[*KEYS, "y"]].merge(
        prices.astype({"unique_id": str}), on=KEYS, how="left", validate="one_to_one"
    )
    price = base["sell_price"].fillna(0.0).to_numpy()
    y = base["y"].to_numpy(dtype="float64")
    inv = []
    for key, fc in quantile_fc.items():
        merged = base[KEYS].merge(fc.astype({"unique_id": str}), on=KEYS, how="left")
        for q in ORDER_UP_TO:
            level = merged[quantile_col(q)].to_numpy(dtype="float64")
            short, excess = np.maximum(y - level, 0), np.maximum(level - y, 0)
            inv.append(
                {
                    "entry": key,
                    "quantile": q,
                    "stockout_rate": float((y > level).mean()),
                    "units_short": float(short.mean()),
                    "units_excess": float(excess.mean()),
                    "dollars_short": float((short * price).sum()),
                    "dollars_excess": float((excess * price).sum()),
                }
            )
    points = {}
    for model, fc in point_fc.items():
        merged = base[KEYS].merge(fc[[*KEYS, "y_hat"]].astype({"unique_id": str}), on=KEYS)
        err = np.abs(y - merged["y_hat"].to_numpy(dtype="float64"))
        points[model] = {
            "mae_units": float(err.mean()),
            "abs_error_dollars": float((err * price).sum()),
        }
    return pd.DataFrame(inv), pd.DataFrame(points).T.sort_values("abs_error_dollars")


# ---------------------------------------------------------------- report


def write_report(result: dict, dataset: str, tag: str, reports_dir: Path) -> Path:
    """Write ``reports/final_<dataset>_<tag>.md|json`` and the bootstrap draws as CSV."""
    point = result["point"]
    level_cols = [c for c in point.columns if c.startswith("rmsse_")]
    levels = point[level_cols].rename(columns=lambda c: c.removeprefix("rmsse_").replace("__", "+"))
    marked = point.index.map(lambda m: f"{m} (no claims)" if m in NO_CLAIMS else m)
    head = point[["wrmsse", "bias", "mae"]].set_axis(marked)
    a, b = PRIMARY
    lines = [
        f"# Final comparison on the test window: {dataset} ({tag})",
        "",
        f"Test window {result['window'][0]} to {result['window'][1]}, scored once "
        "(`make final-run`, D-062), following `docs/test_plan.md` (FROZEN) and D-063. "
        "Models marked *no claims* likely saw M5 during pretraining (D-060).",
        "",
        *(f"- {k}: `{v}`" for k, v in result["provenance"].items()),
        "",
        "## Primary comparison (plan, section 4)",
        "",
        f"`{a}` against `{b}`; difference = {a} minus {b} (negative: {a} better). Better only if "
        f"the 95% interval excludes 0 and it wins at least {MIN_WINS} windows.",
        "",
        *_md_table(result["primary"], "metric"),
        "",
        "## Test WRMSSE",
        "",
        *_md_table(head, "model"),
        "",
        "## WRMSSE in each window",
        "",
        *_md_table(result["windows"], "model"),
        "",
        "## RMSSE by aggregation level (test)",
        "",
        *_md_table(levels, "model"),
        "",
        "## WRMSSE by forecast week (test)",
        "",
        *_md_table(result["weeks"], "model"),
        "",
        "## Conformal quantiles on the test window",
        "",
        "Each entry uses its Phase 9 combination; `val_wspl` is its validation WSPL.",
        "",
        *_md_table(result["conformal"], "entry"),
        "",
        "## Every model against `lightgbm_tuned` (bootstrap, no claims)",
        "",
        *_md_table(result["pairs"], "model"),
        "",
        "## Business translation: upper quantiles as stock levels (test)",
        "",
        "Per item-day: stockout rate and mean units short or in excess; dollars are totals over "
        "the 28 days and the 1,520 sampled series, at each item's sell price.",
        "",
        *_md_table(
            result["inventory"].set_index(["entry", "quantile"]).reset_index(level=1), "entry"
        ),
        "",
        "## Point forecast errors in units and dollars (test)",
        "",
        *_md_table(result["point_business"], "model", digits=2),
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"final_{dataset}_{tag}"
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "provenance": result["provenance"],
        "window": result["window"],
        "primary": result["primary"].to_dict(orient="index"),
        "test": point[["wrmsse", "bias", "mae", *level_cols]].to_dict(orient="index"),
        "windows": result["windows"].to_dict(orient="index"),
        "conformal": result["conformal"].to_dict(orient="index"),
        "pairs": result["pairs"].to_dict(orient="index"),
    }
    stem.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8"
    )
    for name, frame in result["draws"].items():
        frame.to_csv(reports_dir / f"final_{dataset}_{tag}_bootstrap_{name}.csv", index=False)
    return stem.with_suffix(".md")


def run_final_report(
    sales: pd.DataFrame,
    val_forecasts: dict[str, dict[str, pd.DataFrame]],
    test_forecasts: dict[str, pd.DataFrame],
    choice: dict,
    cfg: BacktestConfig,
    conf: ConformalConfig,
    dataset: str,
    n_wrmsse: int = N_WRMSSE,
    n_series: int = N_SERIES,
    log: bool = True,
    val_wspl: dict[str, dict[str, float]] | None = None,
) -> dict:
    """Every table of the final report (see the module docstring).

    ``val_wspl`` holds each chosen entry's validation WSPL per window (from
    :func:`load_validation_wspl`), for the WSPL window wins.
    """
    say = (lambda msg: print(f"[{dataset}] {msg}", flush=True)) if log else (lambda msg: None)
    window = locked_window(sales, cfg)
    train, actual = split(sales, window)
    scorer = WindowScorer(train, actual, cfg, dataset)
    point, bottoms = point_scores(scorer, test_forecasts)
    say("point scores done")
    windows = window_table(sales, val_forecasts, point["wrmsse"], cfg, dataset)
    weeks = week_scores(scorer, test_forecasts, window, cfg.horizon)
    quantile_fc, conformal = conformal_test(
        sales, val_forecasts, test_forecasts, choice, cfg, conf, dataset, window
    )
    say("conformal quantiles done")
    best = best_entries(choice)
    best_keys = {
        m: f"{e['model']} / {e['method']}"
        for m, e in best.items()
        if f"{e['model']} / {e['method']}" in quantile_fc
    }
    say(
        f"bootstrap: {n_wrmsse} WRMSSE resamples (about {n_wrmsse * 0.5 / 60:.0f} min), "
        f"{n_series} per-series"
    )
    draws = bootstrap(
        train, scorer, test_forecasts, quantile_fc, bottoms, cfg, dataset, n_wrmsse, n_series
    )

    a, b = PRIMARY
    w_a, w_b, n_w = wins(windows, a, b)
    primary = {}
    stat = paired(draws["wrmsse"], point["wrmsse"], a, b)
    primary["WRMSSE"] = stat | {
        "wins_a": w_a,
        "wins_b": w_b,
        "windows": n_w,
        "verdict": verdict(stat, w_a, w_b, a, b),
    }
    stat = paired(draws["rmsse_unique_id"], point["rmsse_unique_id"], a, b)
    primary["RMSSE item x store"] = stat | {"verdict": "reported, no rule"}
    ka, kb = best_keys.get(a), best_keys.get(b)
    if ka and kb:
        wspl_windows = pd.DataFrame(
            {
                **{
                    w: {ka: v[ka], kb: v[kb]}
                    for w, v in (val_wspl or {}).items()
                    if ka in v and kb in v
                },
                "test": {ka: conformal.loc[ka, "wspl"], kb: conformal.loc[kb, "wspl"]},
            }
        )
        sw_a, sw_b, sn = wins(wspl_windows, ka, kb)
        stat = paired(draws["wspl"], conformal["wspl"], ka, kb)
        primary[f"WSPL ({ka} vs {kb})"] = stat | {
            "wins_a": sw_a,
            "wins_b": sw_b,
            "windows": sn,
            "verdict": verdict(stat, sw_a, sw_b, a, b),
        }
    pairs = {m: paired(draws["wrmsse"], point["wrmsse"], m, b) for m in point.index if m != b}
    return {
        "window": [str(window.test_start.date()), str(window.test_end.date())],
        "point": point,
        "windows": windows,
        "weeks": weeks,
        "conformal": conformal,
        "primary": pd.DataFrame(primary).T,
        "pairs": pd.DataFrame(pairs).T.sort_values("diff"),
        "draws": draws,
        "quantile_fc": quantile_fc,
        "test_actual": scorer.actual,
    }


def load_validation_wspl(path: Path, choice: dict) -> dict[str, dict[str, float]]:
    """Per window, the WSPL of each chosen entry, from ``reports/conformal_<dataset>_<tag>.csv``.

    Raises:
        FileNotFoundError: If Phase 9's CSV is missing.
    """
    scores = pd.read_csv(path)
    for col in ("scale", "grouping", "calibration"):
        scores[col] = scores[col].fillna("-")
    out: dict[str, dict[str, float]] = {}
    for key, e in choice.items():
        mask = (scores["model"] == e["model"]) & (scores["method"] == e["method"])
        for col in ("scale", "grouping", "calibration"):
            mask &= scores[col] == e[col]
        for row in scores.loc[mask].itertuples():
            out.setdefault(row.window, {})[key] = float(row.wspl)
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make final``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--forecasts-dir", default="data/interim/forecasts")
    parser.add_argument("--test-forecasts-dir", default=TEST_FORECASTS)
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--plan", default=str(PLAN_PATH))
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    plan_hash = check_plan(Path(args.plan))
    dataset = "m5"
    cfg = load_backtest_config(args.backtest_config)
    conf = load_models_config(args.models_config).conformal
    data_cfg = load_data_config(args.data_config)
    if args.subset:
        data_cfg = data_cfg.model_copy(
            update={"subset": data_cfg.subset.model_copy(update={"mode": args.subset})}
        )
    raw_cfg = deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config))
    folder = prepared_dir(args.processed_dir, dataset, data_cfg)
    tag = folder.name
    reports = Path(args.reports_dir)
    sales = load_sales(folder, columns=sales_columns(dataset))
    window = locked_window(sales, cfg)
    test_fc = {
        m: by_w[window.name]
        for m, by_w in load_forecasts(
            Path(args.test_forecasts_dir) / dataset / tag, MODELS, [window]
        ).items()
    }
    missing = sorted(set(MODELS) - set(test_fc))
    if missing:
        print(f"[{dataset}] no test forecast for {missing}; left out")
    val_fc = load_forecasts(
        Path(args.forecasts_dir) / dataset / tag, tuple(test_fc), validation_windows(sales, cfg)
    )
    conformal_json = reports / f"conformal_{dataset}_{tag}.json"
    choice = json.loads(conformal_json.read_text(encoding="utf-8"))["chosen"]
    choice = {k: v for k, v in choice.items() if v["model"] in test_fc}
    val_wspl = load_validation_wspl(reports / f"conformal_{dataset}_{tag}.csv", choice)

    result = run_final_report(sales, val_fc, test_fc, choice, cfg, conf, dataset, val_wspl=val_wspl)
    version = dataset_version(folder)
    result["provenance"] = {
        "dataset_version": version,
        "config_hash": config_hash(raw_cfg),
        "plan_sha256": plan_hash,
        "bootstrap": (
            f"seed {SEED}; WRMSSE {N_WRMSSE}, WSPL and item x store RMSSE {N_SERIES} resamples"
        ),
    }
    prices = sales.loc[
        sales["ds"].between(window.test_start, window.test_end), [*KEYS, "sell_price"]
    ]
    inventory, point_business = business_table(
        result["test_actual"], prices, test_fc, result["quantile_fc"]
    )
    result["inventory"], result["point_business"] = inventory, point_business
    report = write_report(result, dataset, tag, reports)
    print(f"[{dataset}] wrote {report}")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(result["primary"].round(4).to_string())
    if not args.no_track:
        _log(result, raw_cfg, Path(args.base_config), version, tag, report)


def _log(result: dict, raw_cfg: dict, base: Path, version: str, tag: str, report: Path) -> None:
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(base)
    tags = {"stage": "final", "phase": "10", "dataset": "m5", "subset": tag}
    with tracked_run("final-m5", project.tracking, raw_cfg, version, tags):
        for model, row in result["point"].iterrows():
            mlflow.log_metric(f"{model}_test_wrmsse", float(row["wrmsse"]))
        for name, row in result["primary"].iterrows():
            mlflow.set_tag(f"verdict_{name.split(' ')[0]}", str(row["verdict"]))
        for suffix in (".md", ".json"):
            mlflow.log_artifact(str(report.with_suffix(suffix)))


if __name__ == "__main__":
    main()
