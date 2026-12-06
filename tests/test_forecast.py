"""Phase 11a tests: the stage runner and the production forecast pipeline.

The forecast runs end to end on a small M5-like panel with a stand-in model (the same-weekday-
four-weeks-ago predictor of the LightGBM tests), so no LightGBM is needed here.
"""

import json

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import ConformalConfig, LightGBMConfig, ProductionConfig
from forecast_lab.evaluation.metrics import quantile_col
from forecast_lab.pipeline import forecast as fc
from forecast_lab.pipeline.orchestrator import MARKER, Pipeline, Stage, file_digest, stage_key
from test_lgbm_pipeline import CFG, FEAT, _m5_like, lag28_trainer

QS = CFG.quantiles


@pytest.fixture
def no_pyarrow(monkeypatch):
    """Parquet needs pyarrow, which the sandbox lacks: store frames as pickles instead."""
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, p, index=False: self.to_pickle(p))
    monkeypatch.setattr(pd, "read_parquet", pd.read_pickle)


# ---------------------------------------------------------------- orchestrator


def _counting(calls, name, value=1):
    def run(ctx):
        calls.append(name)
        for dep, folder in ctx.inputs.items():
            assert (folder / "out.txt").is_file(), dep  # upstream outputs are finished
        (ctx.out_dir / "out.txt").write_text(str(ctx.params.get("v", value)), encoding="utf-8")
        return {"v": ctx.params.get("v", value)}

    return run


def _stages(calls, v=1):
    return [
        Stage("a", _counting(calls, "a"), params={"v": v}),
        Stage("b", _counting(calls, "b"), deps=("a",)),
        Stage("c", _counting(calls, "c"), deps=("a", "b")),
    ]


def test_stages_run_in_order_and_are_reused_when_nothing_changed(tmp_path):
    calls: list[str] = []
    first = Pipeline(_stages(calls), tmp_path, "commit1").run(log=None)
    assert calls == ["a", "b", "c"] and not any(r.cached for r in first.values())
    assert json.loads((first["c"].out_dir / MARKER).read_text())["upstream"].keys() == {"a", "b"}
    again = Pipeline(_stages(calls), tmp_path, "commit1").run(log=None)
    assert calls == ["a", "b", "c"] and all(r.cached for r in again.values())
    assert again["a"].info == {"v": 1}


def test_a_changed_parameter_reruns_that_stage_and_everything_downstream(tmp_path):
    calls: list[str] = []
    Pipeline(_stages(calls, v=1), tmp_path, "c1").run(log=None)
    calls.clear()
    Pipeline(_stages(calls, v=2), tmp_path, "c1").run(log=None)
    assert calls == ["a", "b", "c"]
    calls.clear()
    Pipeline(_stages(calls, v=2), tmp_path, "c2").run(log=None)  # new commit: new keys
    assert calls == ["a", "b", "c"]


def test_force_and_uncommitted_code_rerun_stages(tmp_path):
    calls: list[str] = []
    Pipeline(_stages(calls), tmp_path, "c1").run(log=None)
    calls.clear()
    Pipeline(_stages(calls), tmp_path, "c1").run(force=("b",), log=None)
    assert calls == ["b"]  # c's key does not change, so c is reused
    calls.clear()
    pipe = Pipeline(_stages(calls), tmp_path, None)
    assert not pipe.caching
    pipe.run(log=None)
    pipe.run(log=None)
    assert calls == ["a", "b", "c"] * 2
    with pytest.raises(ValueError, match="unknown"):
        pipe.run(force=("z",), log=None)


def test_a_crash_leaves_no_finished_folder_and_the_next_run_redoes_it(tmp_path):
    calls: list[str] = []

    def boom(ctx):
        (ctx.out_dir / "partial.txt").write_text("half", encoding="utf-8")
        raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        Pipeline([Stage("a", boom)], tmp_path, "c1").run(log=None)
    assert not list(tmp_path.glob(f"a/*/{MARKER}"))
    result = Pipeline([Stage("a", _counting(calls, "a"))], tmp_path, "c1").run(log=None)
    assert calls == ["a"] and not (result["a"].out_dir / "partial.txt").exists()


def test_stage_list_is_checked_and_keys_are_stable(tmp_path):
    run = _counting([], "x")
    with pytest.raises(ValueError, match="twice"):
        Pipeline([Stage("a", run), Stage("a", run)], tmp_path, "c")
    with pytest.raises(ValueError, match="not defined earlier"):
        Pipeline([Stage("b", run, deps=("a",)), Stage("a", run)], tmp_path, "c")
    s = Stage("a", run, params={"x": 1, "y": [1, 2]})
    assert stage_key(s, {}, "c") == stage_key(
        Stage("a", run, params={"y": [1, 2], "x": 1}), {}, "c"
    )
    assert stage_key(s, {}, "c") != stage_key(s, {"up": "k"}, "c")
    f = tmp_path / "f.txt"
    f.write_text("abc", encoding="utf-8")
    assert file_digest(f).startswith("ba7816bf")  # SHA-256 of "abc"


# ---------------------------------------------------------------- production forecast


ENTRY = {
    "model": "lightgbm_tuned",
    "method": "point",
    "scale": "sqrt_mean",
    "grouping": "day",
    "calibration": "all",
    "wspl": 0.26,
}


def _inputs(tmp_path, entry=ENTRY):
    from forecast_lab.pipeline.lgbm_backtest import run_lightgbm

    sales, series, calendar = _m5_like(periodic=False)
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
        path = tmp_path / "fc" / f"{w.name}.parquet"
        path.parent.mkdir(exist_ok=True)
        result.forecasts[w.name].to_parquet(path, index=False)
        files[w.name] = path
    return fc.Inputs(
        dataset="m5",
        tag="tiny",
        data_version="v0",
        sales=sales,
        series=series,
        calendar=calendar,
        cfg=CFG,
        feat_cfg=FEAT,
        lgb_cfg=LightGBMConfig(),
        prod=ProductionConfig(),
        conf=ConformalConfig(),
        entry=entry,
        residual_files=files,
    )


def test_forecast_pipeline_end_to_end(tmp_path, no_pyarrow):
    inp = _inputs(tmp_path)
    prov = {"git_commit": "abc", "dataset_version": "v0", "config_hash": "h"}
    pipe = fc.build_pipeline(inp, prov, tmp_path / "cache", "abc", trainer=lag28_trainer)
    res = pipe.run(log=None)
    out = pd.read_parquet(res["publish"].out_dir / "forecast.parquet")
    days = pd.date_range(inp.origin + pd.Timedelta(days=1), periods=28)
    assert len(out) == 4 * 28 and set(out["ds"]) == set(days)
    cols = [quantile_col(q) for q in QS]
    values = out[["y_hat", *cols]].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    assert (np.diff(out[cols].to_numpy(), axis=1) >= 0).all()
    # four calibration windows of 4 series x 28 days
    assert res["calibrate"].info["n_residuals"] == 4 * 4 * 28
    card = (res["publish"].out_dir / "card.md").read_text("utf-8")
    assert "Forecast card" in card and "git_commit: `abc`" in card and "CA_1" in card
    # the point forecast is the stand-in model's: same weekday four weeks earlier
    last = inp.sales.loc[inp.sales["ds"] > inp.origin - pd.Timedelta(days=28)]
    lag = last.assign(ds=last["ds"] + pd.Timedelta(days=28))[["unique_id", "ds", "y"]]
    merged = out.merge(lag, on=["unique_id", "ds"])
    assert np.allclose(merged["y_hat"], merged["y"])

    again = fc.build_pipeline(inp, prov, tmp_path / "cache", "abc", trainer=lag28_trainer)
    assert all(r.cached for r in again.run(log=None).values())
    # a different conformal combination recalibrates; the trained model is reused
    other = _inputs(tmp_path, ENTRY | {"scale": "none", "grouping": "week"})
    changed = fc.build_pipeline(other, prov, tmp_path / "cache", "abc", trainer=lag28_trainer)
    status = {k: r.cached for k, r in changed.run(log=None).items()}
    assert status == {"validate": True, "train": True, "calibrate": False, "publish": False}


def test_publish_gate_rejects_broken_forecasts(tmp_path, no_pyarrow):
    inp = _inputs(tmp_path)
    days = pd.date_range(inp.origin + pd.Timedelta(days=1), periods=28)
    ids = sorted(inp.sales["unique_id"].unique())
    good = pd.DataFrame({"unique_id": np.repeat(ids, 28), "ds": np.tile(days, len(ids))})
    recent = inp.sales.loc[inp.sales["ds"] > inp.origin - pd.Timedelta(days=28), "y"].mean()
    good["y_hat"] = recent
    for i, q in enumerate(QS):
        good[quantile_col(q)] = recent * (0.5 + i / 8)
    assert fc.sanity_checks(good, inp, QS)["total_ratio"] == pytest.approx(1.0)
    cases = {
        "negative": good.assign(y_hat=-1.0),
        "order": good.assign(**{quantile_col(0.995): 0.0}),
        "rows": good.iloc[:-1],
        "outside": good.assign(y_hat=good["y_hat"] * 5),
        "missing": good.assign(y_hat=np.nan),
    }
    for name, bad in cases.items():
        with pytest.raises(fc.ForecastSanityError):
            fc.sanity_checks(bad, inp, QS)
        assert name


def test_validate_stage_rejects_a_calendar_that_stops_before_the_horizon(tmp_path, no_pyarrow):
    inp = _inputs(tmp_path)
    inp.calendar = inp.calendar.loc[inp.calendar["ds"] <= inp.origin + pd.Timedelta(days=10)]
    pipe = fc.build_pipeline(inp, {}, tmp_path / "cache", None, trainer=lag28_trainer)
    with pytest.raises(ValueError, match="calendar ends"):
        pipe.run(log=None)


def test_missing_calibration_forecast_and_config_bounds(tmp_path):
    sales, _, _ = _m5_like()
    with pytest.raises(FileNotFoundError, match="calibrate"):
        fc.residual_files(sales, CFG, ProductionConfig(), tmp_path, tmp_path)
    with pytest.raises(ValueError):
        ProductionConfig(total_ratio_bounds=(1.2, 2.0))
    with pytest.raises(ValueError):
        ProductionConfig(calibration_windows=())
