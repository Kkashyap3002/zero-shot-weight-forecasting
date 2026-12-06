"""Phase 11b tests: PSI, per-series block statistics, and the monitoring replay."""

import json

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import ConformalConfig, LightGBMConfig, MonitoringConfig
from forecast_lab.monitoring.drift import block_stats, input_drift, psi, psi_status
from forecast_lab.pipeline import forecast as fc
from forecast_lab.pipeline import monitor as mo
from test_forecast import ENTRY, no_pyarrow  # noqa: F401  (fixture)
from test_lgbm_pipeline import CFG, FEAT, _m5_like, lag28_trainer

MON = MonitoringConfig()


# ---------------------------------------------------------------- PSI


def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20_000)
    assert psi(ref, rng.normal(0, 1, 5_000)) < 0.01
    assert psi(ref, rng.normal(1, 1, 5_000)) > 0.25
    assert 0.02 < psi(ref, rng.normal(0.3, 1, 5_000)) < 0.25


def test_psi_handles_ties_missing_values_and_constant_references():
    ref = np.r_[np.zeros(800), np.linspace(0.1, 1, 200)]  # mostly ties at 0
    assert np.isfinite(psi(ref, ref))
    assert psi(ref, ref) == pytest.approx(0.0)
    assert psi(ref, np.ones(100)) > 0.25
    assert np.isnan(psi(np.ones(10), np.zeros(10)))
    assert np.isnan(psi(np.array([np.nan]), ref))
    assert psi(np.r_[ref, np.nan], ref) == pytest.approx(0.0)


def test_status_levels_and_worst():
    assert [psi_status(v, 0.1, 0.25) for v in (0.05, 0.1, 0.3, np.nan)] == [
        "ok",
        "warn",
        "alert",
        "n/a",
    ]
    assert mo.worst(["ok", "n/a", "warn"]) == "warn"
    assert mo.worst([]) == "n/a"
    with pytest.raises(ValueError):
        MonitoringConfig(psi_warn=0.3, psi_alert=0.2)


# ---------------------------------------------------------------- block statistics


def _flat(days=200, level=2.0, price=1.0, ids=("a", "b", "c", "d")):
    ds = pd.date_range("2016-01-01", periods=days)
    return pd.concat(
        [pd.DataFrame({"unique_id": u, "ds": ds, "y": level, "sell_price": price}) for u in ids],
        ignore_index=True,
    )


def test_block_boundaries_and_price_change():
    sales = _flat(days=84)
    end = sales["ds"].max()
    sales.loc[sales["ds"] > end - pd.Timedelta(days=28), "sell_price"] = 1.5
    sales.loc[(sales["unique_id"] == "a") & (sales["ds"] == end), "y"] = 0.0
    stats = block_stats(sales, end, 28, 2)
    assert set(stats) == {0, 1, 2}
    assert stats[0].loc["a", "zero_share"] == pytest.approx(1 / 28)
    assert stats[0].loc["a", "mean_demand"] == pytest.approx(2 * 27 / 28)
    assert stats[0].loc["b", "price_change"] == pytest.approx(0.5)
    assert stats[1].loc["b", "price_change"] == pytest.approx(0.0)
    assert stats[2]["price_change"].isna().all()  # no block before it was read
    # nothing after ``end`` is read
    later = pd.concat([sales, sales.assign(ds=sales["ds"] + pd.Timedelta(days=84), y=99.0)])
    pd.testing.assert_frame_equal(block_stats(later, end, 28, 2)[0], stats[0])


def test_input_drift_flags_a_demand_jump_and_counts_silent_and_new_series():
    rng = np.random.default_rng(1)
    sales = _flat(days=420, ids=[f"s{i}" for i in range(200)])
    sales["y"] = rng.poisson(2.0, len(sales)).astype(float)
    end = sales["ds"].max()
    calm = input_drift(sales, end, 28, 13)
    assert calm["psi_mean_demand"] < 0.1 and calm["silent_series"] == 0
    jumped = sales.copy()
    last = jumped["ds"] > end - pd.Timedelta(days=28)
    jumped.loc[last, "y"] = jumped.loc[last, "y"] + 3  # higher demand and no zero days
    jumped.loc[last & (jumped["unique_id"] == "s0"), "y"] = 0.0
    new = pd.DataFrame(
        {"unique_id": "new", "ds": pd.date_range(end - pd.Timedelta(days=9), end), "y": 1.0}
    )
    out = input_drift(pd.concat([jumped, new.assign(sell_price=1.0)]), end, 28, 13)
    assert out["psi_mean_demand"] > 0.25 and out["psi_zero_share"] > 0.1
    assert out["silent_series"] == 1 and out["new_series"] == 1
    with pytest.raises(ValueError, match="no data"):
        input_drift(sales, end + pd.Timedelta(days=100), 28, 13)


# ---------------------------------------------------------------- replay


def _replay_inputs(tmp_path, sales=None):
    from forecast_lab.pipeline.lgbm_backtest import run_lightgbm

    base, series, calendar = _m5_like(periodic=False)
    sales = base if sales is None else sales
    windows = fc.calibration_windows(sales, CFG)
    result, _ = run_lightgbm(
        sales,
        series,
        calendar,
        CFG,
        FEAT,
        LightGBMConfig(),
        "m5",
        log=False,
        trainer=lag28_trainer,
        windows=windows,
    )
    files = {}
    for w in windows:
        path = tmp_path / f"{w.name}.parquet"
        result.forecasts[w.name].to_parquet(path, index=False)
        files[w.name] = path
    return sales, files


def test_replay_scores_each_window_with_only_earlier_windows(tmp_path, no_pyarrow):  # noqa: F811
    sales, files = _replay_inputs(tmp_path)
    table = mo.replay(sales, CFG, MON, ConformalConfig(), ENTRY, files, "m5")
    assert list(table.index) == ["val_3", "val_2", "val_1", "test"]
    first = table.loc["val_3"]
    assert first["status_wrmsse"] == "n/a" and first["status_coverage"] == "n/a"
    assert table.loc["test", "calibrated_on"] == "val_3, val_2, val_1"
    assert table.loc["val_2", "calibrated_on"] == "val_3"
    assert table[["coverage_95", "coverage_99"]].iloc[1:].notna().all().all()
    assert set(table["performance_status"]) <= {"ok", "alert", "n/a"}

    # an honest replay: changing the test window's actuals changes only the test row
    spoiled = sales.copy()
    test_start = fc.calibration_windows(sales, CFG)[-1].test_start
    spoiled.loc[spoiled["ds"] >= test_start, "y"] += 5.0
    other = mo.replay(spoiled, CFG, MON, ConformalConfig(), ENTRY, files, "m5")
    cols = ["wrmsse", "bias", "coverage_95", "psi_mean_demand"]
    pd.testing.assert_frame_equal(
        other.loc[["val_3", "val_2", "val_1"], cols], table.iloc[:3][cols]
    )
    assert other.loc["test", "wrmsse"] != table.loc["test", "wrmsse"]


def test_accuracy_alert_fires_above_the_tolerance(tmp_path, no_pyarrow):  # noqa: F811
    sales, files = _replay_inputs(tmp_path)
    test = pd.read_parquet(files["test"])
    test["y_hat"] = test["y_hat"] * 3  # a much worse forecast for the last window
    test.to_parquet(files["test"], index=False)
    table = mo.replay(sales, CFG, MON, ConformalConfig(), ENTRY, files, "m5")
    assert table.loc["test", "status_wrmsse"] == "alert"
    assert table.loc["test", "performance_status"] == "alert"


def test_report_is_written(tmp_path, no_pyarrow):  # noqa: F811
    sales, files = _replay_inputs(tmp_path)
    table = mo.replay(sales, CFG, MON, ConformalConfig(), ENTRY, files, "m5")
    last = pd.Timestamp(sales["ds"].max())
    latest = {"origin": str(last.date())} | mo.drift_row(sales, last, CFG, MON)
    latest["performance_status"] = "awaiting actuals"
    report = mo.write_report(table, latest, MON, "m5", "tiny", {"x": "y"}, tmp_path)
    text = report.read_text("utf-8")
    assert "replay" in text and "latest (" in text and "Performance replay" in text
    payload = json.loads((tmp_path / "monitor_m5_tiny.json").read_text("utf-8"))
    assert set(payload["windows"]) == {"val_3", "val_2", "val_1", "test"}


# ---------------------------------------------------------------- forecast card trust


def test_forecast_card_trust_comes_from_the_final_report(tmp_path):
    from forecast_lab.config import ProductionConfig

    prod = ProductionConfig()
    assert fc.load_trust(tmp_path / "missing.json", prod) is None
    path = tmp_path / "final.json"
    path.write_text(
        json.dumps(
            {
                "test": {"lightgbm_tuned": {"wrmsse": 0.6869}},
                "conformal": {
                    "lightgbm_tuned / point": {"coverage_95": 0.9578, "coverage_99": 0.9918}
                },
            }
        ),
        encoding="utf-8",
    )
    trust = fc.load_trust(path, prod)
    assert trust == {"wrmsse": 0.6869, "coverage_95": 0.9578, "coverage_99": 0.9918}
    inp = type("I", (), {"trust": trust})()
    assert "95.8%" in fc.trust_lines(inp)[0] and "0.6869" in fc.trust_lines(inp)[0]
    assert "No final report" in fc.trust_lines(type("I", (), {"trust": None})())[0]
