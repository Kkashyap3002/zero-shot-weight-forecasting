"""Phase 10b-2 tests: the bootstrap over series and the final comparison report.

The bootstrap must reproduce the scorer exactly when every series counts once, and must equal a
scorer run on physically duplicated series for any other counts. The report is run end to end on
synthetic data with the real Phase 9 conformal pipeline producing its inputs.
"""

import json

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import BacktestConfig, ConformalConfig
from forecast_lab.evaluation.bootstrap import (
    HierarchyBootstrap,
    interval,
    per_series_terms,
    resample_counts,
    weighted_mean,
)
from forecast_lab.evaluation.metrics import WindowScorer, quantile_col
from forecast_lab.evaluation.splits import make_windows, split
from forecast_lab.pipeline import final_report as fp

CFG = BacktestConfig()  # the 12 M5 levels, Christmas excluded
QS = CFG.quantiles


def _sales(seed: int = 0) -> pd.DataFrame:
    """Small M5-like panel: 3 stores x 3 depts x 4 items, a late launch, gaps, no Christmas."""
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2014-12-01", "2016-05-22")
    frames = []
    for store in ("CA_1", "CA_2", "TX_1"):
        for dept in ("FOODS_1", "FOODS_2", "HOBBIES_1"):
            for k in range(4):
                item = f"{dept}_{k:03d}"
                days = ds[120:] if k == 0 else ds
                frames.append(
                    pd.DataFrame(
                        {
                            "unique_id": f"{item}_{store}",
                            "ds": days,
                            "y": rng.poisson(1 + k, len(days)).astype(float),
                            "item_id": item,
                            "dept_id": dept,
                            "cat_id": dept.split("_")[0],
                            "store_id": store,
                            "state_id": store[:2],
                            "sell_price": rng.uniform(1, 5),
                        }
                    )
                )
    sales = pd.concat(frames, ignore_index=True)
    sales = sales.drop(index=sales.sample(30, random_state=1).index)
    return sales.loc[sales["ds"].dt.strftime("%m-%d") != "12-25"].reset_index(drop=True)


def _forecast(actual: pd.DataFrame, level: float, rng, deciles: bool = False) -> pd.DataFrame:
    fc = actual[["unique_id", "ds"]].copy()
    fc["y_hat"] = np.maximum(level + rng.normal(0, 0.3, len(fc)), 0)
    if deciles:
        for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            fc[quantile_col(q)] = np.maximum(fc["y_hat"] + (q - 0.5) * 3, 0)
    return fc


def _window_scorer(sales):
    window = make_windows(sales["ds"].max(), 28, 3, 28)[-1]
    train, actual = split(sales, window)
    return train, WindowScorer(train, actual, CFG, "m5")


# ---------------------------------------------------------------- bootstrap


def test_bootstrap_with_unit_counts_equals_the_scorer_exactly():
    sales = _sales()
    train, scorer = _window_scorer(sales)
    rng = np.random.default_rng(0)
    a = _forecast(scorer.actual, 2.0, rng)
    a = a.assign(**{quantile_col(q): np.maximum(a["y_hat"] + (q - 0.5) * 4, 0) for q in QS})
    fcs = {"a": a, "b": _forecast(scorer.actual, 3.0, rng)}
    boot = HierarchyBootstrap(train, scorer.actual, CFG.levels_for("m5"), 28)
    out = boot.wrmsse(np.ones(boot.n_series), {m: boot.errors(f) for m, f in fcs.items()})
    for model, fc in fcs.items():
        ref = scorer.score(fc)
        assert out[model][0] == pytest.approx(ref["wrmsse"], abs=1e-12)
        assert out[model][1][()] == pytest.approx(ref["rmsse_total"], abs=1e-12)
    scored = scorer.actual.merge(fcs["a"].astype({"unique_id": str}), on=["unique_id", "ds"])
    terms = per_series_terms(scored, boot.ids, QS, scorer.stats.bottom_abs["scale"])
    weights = scorer.stats.bottom_abs["weight"].reindex(boot.ids).to_numpy()
    wspl = weighted_mean(terms, weights, np.ones(boot.n_series))
    assert wspl == pytest.approx(scorer.score(fcs["a"])["wspl"], abs=1e-12)


def test_bootstrap_counts_equal_physically_duplicated_series():
    sales = _sales(1)
    train, scorer = _window_scorer(sales)
    window = make_windows(sales["ds"].max(), 28, 3, 28)[-1]
    _, actual = split(sales, window)
    fc = _forecast(scorer.actual, 2.5, np.random.default_rng(2))
    boot = HierarchyBootstrap(train, scorer.actual, CFG.levels_for("m5"), 28)
    counts = np.random.default_rng(3).integers(0, 3, boot.n_series)
    got = boot.wrmsse(counts, {"m": boot.errors(fc)})["m"][0]

    def duplicate(df):
        parts = []
        for i, uid in enumerate(boot.ids):
            rows = df.loc[df["unique_id"].astype(str) == uid]
            parts += [rows.assign(unique_id=f"{uid}#{k}") for k in range(counts[i])]
        return pd.concat(parts, ignore_index=True)

    ref = WindowScorer(duplicate(train), duplicate(actual), CFG, "m5").score(duplicate(fc))
    assert got == pytest.approx(ref["wrmsse"], abs=1e-12)


def test_resample_counts_interval_and_missing_rows():
    counts = resample_counts(np.random.default_rng(0), 50)
    assert counts.sum() == 50 and len(counts) == 50 and (counts >= 0).all()
    lo, hi = interval(np.arange(1, 101, dtype=float))
    assert lo == pytest.approx(3.475) and hi == pytest.approx(97.525)
    sales = _sales()
    train, scorer = _window_scorer(sales)
    boot = HierarchyBootstrap(train, scorer.actual, CFG.levels_for("m5"), 28)
    with pytest.raises(ValueError, match="misses"):
        boot.errors(_forecast(scorer.actual.iloc[:-1], 1.0, np.random.default_rng(0)))
    assert np.isnan(weighted_mean(np.array([np.nan]), np.array([1.0]), np.array([1])))


# ---------------------------------------------------------------- the rule


def test_verdict_needs_both_the_interval_and_the_window_wins():
    better = {"ci_low": -0.2, "ci_high": -0.05}
    worse = {"ci_low": 0.05, "ci_high": 0.2}
    span = {"ci_low": -0.1, "ci_high": 0.1}
    assert fp.verdict(better, 3, 1, "a", "b") == "a better"
    assert fp.verdict(better, 2, 2, "a", "b") == "no clear difference"  # too few wins
    assert fp.verdict(worse, 0, 4, "a", "b") == "b better"
    assert fp.verdict(span, 4, 0, "a", "b") == "no clear difference"  # interval spans 0
    table = pd.DataFrame({"w1": [1.0, 2.0], "w2": [1.0, 0.5]}, index=["a", "b"])
    assert fp.wins(table, "a", "b") == (1, 1, 2)  # ties count for neither


def test_paired_difference_and_share():
    draws = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 2.5, 2.0, 5.0]})
    stat = fp.paired(draws, pd.Series({"a": 1.5, "b": 2.0}), "a", "b")
    assert stat["diff"] == -0.5 and stat["share_a_lower"] == 0.75


def test_best_entries_take_the_lowest_validation_wspl_per_model():
    choice = {
        "m / point": {"model": "m", "method": "point", "wspl": 0.30},
        "m / cqr": {"model": "m", "method": "cqr", "wspl": 0.25},
        "n / point": {"model": "n", "method": "point", "wspl": 0.27},
    }
    best = fp.best_entries(choice)
    assert best["m"]["method"] == "cqr" and best["n"]["method"] == "point"


# ---------------------------------------------------------------- end to end


def test_final_report_end_to_end(tmp_path):
    from forecast_lab.pipeline.conformal_backtest import run_conformal
    from forecast_lab.pipeline.conformal_backtest import write_report as write_conformal

    sales = _sales()
    rng = np.random.default_rng(5)
    windows = make_windows(sales["ds"].max(), 28, 3, 28)
    val_fc: dict[str, dict[str, pd.DataFrame]] = {"timesfm_3p0": {}, "lightgbm_tuned": {}}
    test_fc = {}
    for w in windows:
        _, actual = split(sales, w)
        tfm = _forecast(actual, 2.6, rng, deciles=True)
        lgb = _forecast(actual, 2.4, rng)
        if w.role == "validation":
            val_fc["timesfm_3p0"][w.name], val_fc["lightgbm_tuned"][w.name] = tfm, lgb
        else:
            test_fc = {"timesfm_3p0": tfm, "lightgbm_tuned": lgb}
    conf = ConformalConfig(scales=("none", "mean"), groupings=("none", "week"))
    scores = run_conformal(sales, val_fc, CFG, conf, "m5")
    write_conformal(scores, CFG, "m5", "tiny", {"dataset_version": "x"}, tmp_path)
    choice = json.loads((tmp_path / "conformal_m5_tiny.json").read_text("utf-8"))["chosen"]
    val_wspl = fp.load_validation_wspl(tmp_path / "conformal_m5_tiny.csv", choice)
    assert set(val_wspl) == {"val_2", "val_1"}

    result = fp.run_final_report(
        sales, val_fc, test_fc, choice, CFG, conf, "m5", 20, 50, log=False, val_wspl=val_wspl
    )
    assert list(result["windows"].columns) == ["val_3", "val_2", "val_1", "test"]
    assert set(result["conformal"].index) == set(choice)
    assert len(result["draws"]["wrmsse"]) == 20 and len(result["draws"]["wspl"]) == 50
    primary = result["primary"]
    assert primary.loc["WRMSSE", "windows"] == 4
    wspl_row = [i for i in primary.index if i.startswith("WSPL")]
    assert len(wspl_row) == 1 and primary.loc[wspl_row[0], "windows"] == 3
    assert set(primary["verdict"]) <= {
        "timesfm_3p0 better",
        "lightgbm_tuned better",
        "no clear difference",
        "reported, no rule",
    }
    # full-sample values in the primary table are the scorer's own numbers
    _, scorer = _window_scorer(sales)
    assert primary.loc["WRMSSE", "a"] == pytest.approx(
        scorer.score(test_fc["timesfm_3p0"])["wrmsse"]
    )

    prices = sales.loc[sales["ds"] >= windows[-1].test_start, ["unique_id", "ds", "sell_price"]]
    inv, pts = fp.business_table(result["test_actual"], prices, test_fc, result["quantile_fc"])
    assert set(inv["quantile"]) == set(fp.ORDER_UP_TO)
    assert inv["stockout_rate"].between(0, 1).all() and (inv["dollars_excess"] >= 0).all()
    # a higher stock level never stocks out more often
    for _, rows in inv.groupby("entry"):
        assert rows.sort_values("quantile")["stockout_rate"].is_monotonic_decreasing
    assert set(pts.index) == {"timesfm_3p0", "lightgbm_tuned"}

    result["inventory"], result["point_business"] = inv, pts
    result["provenance"] = {"plan_sha256": "x"}
    report = fp.write_report(result, "m5", "tiny", tmp_path)
    text = report.read_text("utf-8")
    assert "Primary comparison" in text and "Business translation" in text
    assert (tmp_path / "final_m5_tiny_bootstrap_wrmsse.csv").is_file()
    assert json.loads((tmp_path / "final_m5_tiny.json").read_text("utf-8"))["window"][1] == (
        "2016-05-22"
    )


def test_final_report_refuses_an_unfrozen_plan(tmp_path):
    plan = tmp_path / "plan.md"
    plan.write_text("**Status: DRAFT.**", encoding="utf-8")
    with pytest.raises(SystemExit):
        fp.main(["--plan", str(plan), "--processed-dir", str(tmp_path)])
