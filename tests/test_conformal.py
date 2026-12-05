"""Phase 9 tests: conformal quantiles, their pipeline, and the D-057 scoring fix.

Coverage is checked on synthetic data with known error distributions: when calibration and
target errors come from the same distribution, a 95% interval must hold about 95% of actuals.
"""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import BacktestConfig, ConformalConfig, load_models_config
from forecast_lab.evaluation.metrics import WindowScorer, quantile_col
from forecast_lab.evaluation.splits import make_windows, split
from forecast_lab.pipeline.backtest import sales_columns
from forecast_lab.uncertainty.conformal import (
    Calibration,
    ConformalSpec,
    base_values,
    conformal_quantile,
    horizon_group,
    native_levels,
    quantile_hits,
    scaled_residuals,
    series_scale,
)

QS = (0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995)
START = pd.Timestamp("2016-01-01")


def _train(values: dict[str, list[float]], end: str = "2015-12-31") -> pd.DataFrame:
    frames = []
    for uid, ys in values.items():
        ds = pd.date_range(end=end, periods=len(ys))
        frames.append(pd.DataFrame({"unique_id": uid, "ds": ds, "y": ys}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- building blocks


def test_series_scale_uses_only_the_last_horizon_days_with_a_floor():
    train = _train({"a": [100.0] * 5 + [2.0, 4.0], "b": [9.0] * 5 + [0.0, 0.0]})
    mean = series_scale(train, horizon=2, how="mean")
    assert mean["a"] == 3.0  # the older 100s are outside the last 2 days
    assert mean["b"] == 0.5  # no recent sales: floor 1 / horizon
    assert series_scale(train, 2, "sqrt_mean")["a"] == pytest.approx(np.sqrt(3.0))
    assert (series_scale(train, 2, "none") == 1.0).all()
    assert series_scale(train, 2, "mean", floor=0.1)["b"] == 0.1
    with pytest.raises(ValueError):
        series_scale(train, 2, "mean", floor=0.0)


def test_horizon_group_by_week_day_and_none():
    ds = pd.Series(pd.date_range(START, periods=15))
    assert horizon_group(ds, START, "week").tolist() == [0] * 7 + [1] * 7 + [2]
    assert horizon_group(ds, START, "day").tolist() == list(range(15))
    assert (horizon_group(ds, START, "none") == 0).all()
    with pytest.raises(ValueError):
        horizon_group(ds, START + pd.Timedelta(days=1), "week")


def test_base_values_point_and_interpolated_native_quantiles():
    fc = pd.DataFrame({"y_hat": [5.0], "q0.1": [2.0], "q0.5": [4.0], "q0.9": [10.0]})
    assert native_levels(fc) == [0.1, 0.5, 0.9]
    point = base_values(fc, (0.25, 0.975), "point")
    assert point[0.25][0] == 5.0 and point[0.975][0] == 5.0
    cqr = base_values(fc, (0.005, 0.3, 0.75, 0.995), "cqr")
    assert cqr[0.005][0] == 2.0  # held flat below the lowest native level
    assert cqr[0.3][0] == pytest.approx(3.0)  # halfway between 0.1 (2) and 0.5 (4)
    assert cqr[0.75][0] == pytest.approx(7.75)  # 5/8 of the way from 4 to 10
    assert cqr[0.995][0] == 10.0
    with pytest.raises(ValueError, match="quantile columns"):
        base_values(fc[["y_hat"]], (0.5,), "cqr")


def test_conformal_quantile_order_statistics_by_hand():
    r = np.arange(9, 0, -1, dtype=float)  # 1..9, unsorted on purpose
    assert conformal_quantile(r, 0.5) == 5.0  # ceil(10 * 0.5) = 5th
    assert conformal_quantile(r, 0.9) == 9.0  # ceil(9.0) = 9th
    assert conformal_quantile(r, 0.75) == 8.0  # ceil(7.5) = 8th
    assert conformal_quantile(r, 0.25) == 2.0  # floor(2.5) = 2nd
    assert conformal_quantile(r, 0.995) == 9.0  # past the end: the largest
    assert conformal_quantile(r, 0.005) == 1.0  # before the start: the smallest
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.5)


def test_spec_rejects_unknown_options():
    assert ConformalSpec().label == "point/mean/week"
    with pytest.raises(ValueError):
        ConformalSpec(scale="log")  # type: ignore[arg-type]


# ---------------------------------------------------------------- calibration on synthetic data


def _window(rng, levels, start, sd_frac, base_shift=0.0):
    """Forecast = true level; actual = level x (1 + sd_frac * N(0, 1)) for 28 days."""
    ds = pd.date_range(start, periods=28)
    ids = [f"s{i}" for i in range(len(levels))]
    frame = pd.DataFrame(
        {
            "unique_id": np.repeat(ids, 28),
            "ds": np.tile(ds, len(ids)),
            "level": np.repeat(levels, 28),
        }
    )
    noise = rng.standard_normal(len(frame))
    frame["y"] = frame["level"] * (1 + sd_frac * noise)
    frame["y_hat"] = frame["level"] + base_shift
    scale = pd.Series(levels, index=pd.Index(ids, name="unique_id"), name="scale")
    return frame, scale


def _coverage(fc, actual, lo, hi):
    merged = actual.merge(fc, on=["unique_id", "ds"])
    inside = (merged["y"] >= merged[quantile_col(lo)]) & (merged["y"] <= merged[quantile_col(hi)])
    return merged.assign(inside=inside)


def test_calibrated_intervals_hit_their_nominal_coverage():
    rng = np.random.default_rng(0)
    levels = rng.uniform(5, 50, size=300)
    cal_fc, cal_scale = _window(rng, levels, START, 0.2)
    tgt_fc, tgt_scale = _window(rng, levels, START + pd.Timedelta(days=28), 0.2)
    spec = ConformalSpec(scale="mean", grouping="week", base="point")
    res = scaled_residuals(cal_fc, cal_fc[["unique_id", "ds", "y"]], cal_scale, START, QS, spec)
    cal = Calibration.fit([res], QS, spec)
    out = cal.apply(tgt_fc[["unique_id", "ds", "y_hat"]], tgt_scale, START + pd.Timedelta(days=28))
    actual = tgt_fc[["unique_id", "ds", "y"]]
    for lo, hi in ((0.25, 0.75), (0.025, 0.975), (0.005, 0.995)):
        cov = _coverage(out, actual, lo, hi)["inside"].mean()
        assert cov == pytest.approx(hi - lo, abs=0.02)
    hits = quantile_hits(actual.merge(out, on=["unique_id", "ds"]), QS)
    assert all(hits[q] == pytest.approx(q, abs=0.02) for q in QS)


def test_without_scaling_big_series_are_under_covered_and_small_ones_over_covered():
    rng = np.random.default_rng(1)
    levels = np.r_[np.full(150, 2.0), np.full(150, 50.0)]
    cal_fc, cal_scale = _window(rng, levels, START, 0.2)
    tgt_fc, tgt_scale = _window(rng, levels, START + pd.Timedelta(days=28), 0.2)
    actual = tgt_fc[["unique_id", "ds", "y", "level"]]
    by_size = {}
    for scale in ("none", "mean"):
        spec = ConformalSpec(scale=scale, grouping="none", base="point")
        s_cal = cal_scale if scale == "mean" else cal_scale * 0 + 1
        s_tgt = tgt_scale if scale == "mean" else tgt_scale * 0 + 1
        res = scaled_residuals(cal_fc, cal_fc[["unique_id", "ds", "y"]], s_cal, START, QS, spec)
        out = Calibration.fit([res], QS, spec).apply(
            tgt_fc[["unique_id", "ds", "y_hat"]], s_tgt, START + pd.Timedelta(days=28)
        )
        cov = _coverage(out, actual, 0.025, 0.975).groupby("level")["inside"].mean()
        by_size[scale] = cov
    assert by_size["none"][2.0] > 0.99 and by_size["none"][50.0] < 0.90
    assert by_size["mean"][2.0] == pytest.approx(0.95, abs=0.03)
    assert by_size["mean"][50.0] == pytest.approx(0.95, abs=0.03)


def test_apply_clips_sorts_keeps_the_point_and_replaces_native_quantiles():
    spec = ConformalSpec(scale="none", grouping="week", base="cqr")
    fc = pd.DataFrame(
        {
            "unique_id": ["a"] * 2,
            "ds": [START, START + pd.Timedelta(days=7)],
            "y_hat": [1.0, 1.0],
            "q0.1": [0.0, 0.0],
            "q0.9": [2.0, 2.0],
        }
    )
    res = pd.DataFrame({"group": [0, 0, 0]} | {quantile_col(q): [-5.0, 0.0, 1.0] for q in QS})
    cal = Calibration.fit([res], QS, spec)
    out = cal.apply(fc, pd.Series({"a": 1.0}), START)
    cols = [quantile_col(q) for q in QS]
    assert "q0.1" not in out and "q0.9" not in out and (out["y_hat"] == 1.0).all()
    values = out[cols].to_numpy()
    assert (values >= 0).all() and (np.diff(values, axis=1) >= 0).all()
    # week 1 (group 1) was never calibrated: the pooled offsets fill in
    assert out.loc[1, cols].tolist() == out.loc[0, cols].tolist()


def test_scaled_residuals_need_every_scored_row():
    spec = ConformalSpec(scale="none", grouping="none", base="point")
    fc = pd.DataFrame({"unique_id": ["a"], "ds": [START], "y_hat": [1.0]})
    actual = pd.DataFrame({"unique_id": ["a", "a"], "ds": [START, START + pd.Timedelta(days=1)]})
    actual["y"] = 1.0
    with pytest.raises(ValueError, match="covers 1 of 2"):
        scaled_residuals(fc, actual, pd.Series({"a": 1.0}), START, (0.5,), spec)


# ---------------------------------------------------------------- pipeline


def _sales(n_series: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2015-06-01", "2016-05-22")
    levels = rng.uniform(0.5, 10, size=n_series)
    frames = [
        pd.DataFrame(
            {
                "unique_id": f"s{i}",
                "ds": ds,
                "y": rng.poisson(lv, size=len(ds)).astype(float),
                "sell_price": 2.0,
            }
        )
        for i, lv in enumerate(levels)
    ]
    return pd.concat(frames, ignore_index=True)


CFG = BacktestConfig(levels={"m5": ((), ("unique_id",))}, exclude_mmdd={"m5": ()})


def _forecasts(sales: pd.DataFrame) -> dict[str, dict[str, pd.DataFrame]]:
    """A point model (the series' mean so far) and a decile model, for every val window."""
    out: dict[str, dict[str, pd.DataFrame]] = {"point_model": {}, "decile_model": {}}
    windows = make_windows(sales["ds"].max(), 28, 3, 28)
    for w in windows:
        if w.role != "validation":
            continue
        train, actual = split(sales, w)
        mean = train.groupby("unique_id")["y"].mean()
        fc = actual[["unique_id", "ds"]].copy()
        fc["y_hat"] = fc["unique_id"].map(mean).to_numpy()
        out["point_model"][w.name] = fc
        deciles = fc.copy()
        for q in (0.1, 0.5, 0.9):
            deciles[quantile_col(q)] = deciles["y_hat"] * (0.5 + q)
        out["decile_model"][w.name] = deciles
    return out


def test_run_conformal_scores_val_2_and_val_1_only_and_writes_a_report(tmp_path):
    from forecast_lab.pipeline.conformal_backtest import (
        best_specs,
        run_conformal,
        write_report,
    )

    sales = _sales()
    conf = ConformalConfig(scales=("none", "mean"), groupings=("none", "week"))
    scores = run_conformal(sales, _forecasts(sales), CFG, conf, "m5")
    assert set(scores["window"]) == {"val_2", "val_1"}
    assert set(scores["method"]) == {"point", "cqr"}
    assert set(scores.loc[scores["model"] == "point_model", "method"]) == {"point"}
    # 2 scales x 2 groupings x 2 calibrations x 2 windows per base
    assert (scores.groupby(["model", "method"]).size() == 16).all()
    # val_2 learns from val_3 only; val_1 from both ("all") or val_2 alone ("last")
    v1 = scores.loc[scores["window"] == "val_1"].groupby("calibration")["n_residuals"].first()
    v2 = scores.loc[scores["window"] == "val_2", "n_residuals"].iloc[0]
    assert v1["all"] == 2 * v2 and v1["last"] == v2
    best = best_specs(scores)
    assert len(best) == 3 and best["wspl"].notna().all()
    report = write_report(scores, CFG, "m5", "tiny", {"dataset_version": "x"}, tmp_path)
    text = report.read_text(encoding="utf-8")
    assert "Chosen combinations" in text and "decile_model / cqr" in text
    assert (tmp_path / "conformal_m5_tiny.json").is_file()


def test_run_conformal_never_reads_the_test_window():
    from forecast_lab.pipeline.conformal_backtest import run_conformal

    sales = _sales()
    conf = ConformalConfig(scales=("mean",), groupings=("week",), calibrations=("all",))
    before = run_conformal(sales, _forecasts(sales), CFG, conf, "m5")
    test = make_windows(sales["ds"].max(), 28, 3, 28)[-1]
    spoiled = sales.copy()
    spoiled.loc[spoiled["ds"] >= test.test_start, "y"] = 1e9
    after = run_conformal(spoiled, _forecasts(sales), CFG, conf, "m5")
    pd.testing.assert_frame_equal(before, after)


def test_native_quantiles_are_scored_unchanged():
    from forecast_lab.pipeline.conformal_backtest import methods_for, run_model

    sales = _sales(5)
    fcs = _forecasts(sales)["point_model"]
    full = {k: v.assign(**{quantile_col(q): v["y_hat"] for q in QS}) for k, v in fcs.items()}
    assert methods_for(next(iter(full.values())), QS) == ["point", "cqr", "native"]
    from forecast_lab.pipeline.conformal_backtest import prepare_windows

    conf = ConformalConfig(scales=("none",), groupings=("none",), calibrations=("all",))
    prepared = prepare_windows(sales, CFG, conf, "m5")
    scores = run_model("eq", full, prepared, CFG, conf)
    native = scores.loc[scores["method"] == "native"]
    assert len(native) == 2 and native["scale"].isna().all()


def test_conformal_config_and_models_yaml():
    conf = load_models_config("configs/models.yaml").conformal
    assert "lightgbm_tuned" in conf.models and "timesfm_3p0" in conf.models
    assert set(conf.calibrations) == {"all", "last"}
    with pytest.raises(ValueError):
        ConformalConfig(scales=())
    with pytest.raises(ValueError):
        ConformalConfig(groupings=("month",))  # type: ignore[arg-type]


# ---------------------------------------------------------------- D-057: one weighting for all


def test_m5_is_always_scored_with_dollar_weights():
    assert "sell_price" in sales_columns("m5")
    assert sales_columns("electricity") == ["unique_id", "ds", "y"]
    sales = _sales(4)
    w = make_windows(sales["ds"].max(), 28, 3, 28)[0]
    train, actual = split(sales, w)
    with pytest.raises(ValueError, match="sell_price"):
        WindowScorer(train.drop(columns="sell_price"), actual, CFG, "m5")
    # dollar and unit weights really differ when prices differ between series
    priced = train.assign(sell_price=np.where(train["unique_id"] == "s0", 100.0, 1.0))
    dollars = WindowScorer(priced, actual, CFG, "m5").stats.levels[("unique_id",)]["weight"]
    units = WindowScorer(train, actual, CFG, "electricity").stats.levels[("unique_id",)]["weight"]
    assert dollars.idxmax() == "s0" and not np.allclose(
        dollars / dollars.sum(), units / units.sum()
    )


def test_scoreboard_scores_every_model_with_one_scorer(tmp_path):
    from forecast_lab.pipeline.scoreboard import level_table, saved_models, score_all, summary

    sales = _sales(6)
    fcs = _forecasts(sales)
    scores = score_all(sales, fcs, CFG, "m5")
    assert len(scores) == 2 * 3 and set(scores["window"]) == {"val_3", "val_2", "val_1"}
    head = summary(scores)
    assert list(head.columns[:2]) == ["wrmsse", "bias"] and "wrmsse_val_1" in head
    # both models share the same point forecast, so their scores are identical
    assert head["wrmsse"].iloc[0] == pytest.approx(head["wrmsse"].iloc[1])
    assert {"total", "unique_id"} <= set(level_table(scores).columns)
    windows = [w for w in make_windows(sales["ds"].max(), 28, 3, 28) if w.role == "validation"]
    for model, names in (("complete", ["val_3", "val_2", "val_1"]), ("partial", ["val_1"])):
        folder = tmp_path / model
        folder.mkdir()
        for name in names:
            (folder / f"{name}.parquet").touch()
    assert saved_models(tmp_path, windows) == ("complete",)
    assert saved_models(tmp_path / "missing", windows) == ()


# ---------------------------------------------------------------- Phase 10a: the ensemble


def test_ensemble_is_the_equal_weight_mean_in_any_row_order():
    from forecast_lab.pipeline.ensemble import combine

    a = pd.DataFrame({"unique_id": ["x", "y"], "ds": [START, START], "y_hat": [1.0, 4.0]})
    b = a.iloc[::-1].assign(y_hat=[0.0, 3.0])  # reversed order: y gets 0, x gets 3
    out = combine([a, b])
    assert out["y_hat"].tolist() == [2.0, 2.0]
    with pytest.raises(ValueError, match="different rows"):
        combine([a, a.iloc[:1]])
    with pytest.raises(ValueError, match="different rows"):
        combine([a, a.assign(unique_id=["x", "z"])])


def test_ensemble_rule_needs_a_lower_mean_and_two_window_wins():
    from forecast_lab.pipeline.ensemble import passes

    def scores(ens):
        ref = [0.70, 0.80, 0.60]
        rows = [("ref", f"val_{i}", r) for i, r in enumerate(ref)]
        rows += [("ens", f"val_{i}", e) for i, e in enumerate(ens)]
        return pd.DataFrame(rows, columns=["model", "window", "wrmsse"])

    assert passes(scores([0.69, 0.79, 0.61]), "ens", "ref")[0]  # lower mean, 2 wins
    assert not passes(scores([0.50, 0.81, 0.61]), "ens", "ref")[0]  # lower mean, 1 win
    ok, reason = passes(scores([0.71, 0.79, 0.62]), "ens", "ref")  # 1 win, higher mean
    assert not ok and "fails" in reason and "1 of 3" in reason


def test_ensemble_config_rejects_bad_members():
    from forecast_lab.config import EnsembleConfig

    cfg = load_models_config("configs/models.yaml").ensemble
    assert cfg.members == ("lightgbm_tuned", "timesfm_3p0") and cfg.reference == "lightgbm_tuned"
    assert cfg.name in load_models_config("configs/models.yaml").conformal.models
    with pytest.raises(ValueError):
        EnsembleConfig(members=("a",), reference="a")
    with pytest.raises(ValueError):
        EnsembleConfig(members=("a", "b"), reference="c")
