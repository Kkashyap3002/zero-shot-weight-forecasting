"""Phase 10b tests: the guarded, single-shot test-window run.

The point of this module is that the test window is scored once, with a frozen plan and a clean
tree, and that nothing from the test days can leak into a forecast. The heavy models are
replaced by fake runners; the baseline runner is real.
"""

import json

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import BacktestConfig, load_features_config, load_models_config
from forecast_lab.evaluation.splits import make_windows
from forecast_lab.pipeline import final_run as fr
from forecast_lab.pipeline.backtest import (
    ModelResult,
    locked_window,
    resolve_windows,
    validation_windows,
)

CFG = BacktestConfig(levels={"m5": ((), ("unique_id",))}, exclude_mmdd={"m5": ()})


def _sales(n_series: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2015-06-01", "2016-05-22")
    frames = [
        pd.DataFrame(
            {
                "unique_id": f"s{i}",
                "ds": ds,
                "y": rng.poisson(1 + i, size=len(ds)).astype(float),
                "sell_price": 2.0,
            }
        )
        for i in range(n_series)
    ]
    return pd.concat(frames, ignore_index=True)


def _ctx(sales, tmp_path, dataset="m5"):
    return fr.Context(
        dataset=dataset,
        tag="tiny",
        data_version="v0",
        sales=sales,
        series=pd.DataFrame({"unique_id": sales["unique_id"].unique()}),
        calendar=None,
        cfg=CFG,
        window=locked_window(sales, CFG),
        models_cfg=load_models_config("configs/models.yaml"),
        tuned_cfg=None,
        feat_cfg=load_features_config("configs/features.yaml"),
        reports_dir=tmp_path / "reports",
    )


# ---------------------------------------------------------------- the guards


def test_plan_must_exist_and_be_frozen(tmp_path):
    plan = tmp_path / "plan.md"
    with pytest.raises(fr.PlanError, match="not found"):
        fr.check_plan(plan)
    plan.write_text("# plan\n\n**Status: DRAFT.**\n", encoding="utf-8")
    with pytest.raises(fr.PlanError, match="not FROZEN"):
        fr.check_plan(plan)
    plan.write_text("# plan\n\n**Status: FROZEN** (2026-12-06)\n", encoding="utf-8")
    digest = fr.check_plan(plan)
    assert len(digest) == 64
    plan.write_text("# plan\n\n**Status: FROZEN** (2026-12-07)\n", encoding="utf-8")
    assert fr.check_plan(plan) != digest  # any edit changes the recorded hash


def test_repo_plan_is_frozen_and_names_the_models_the_registry_runs():
    assert fr.check_plan()  # docs/test_plan.md as committed
    text = fr.PLAN_PATH.read_text(encoding="utf-8")
    for name in ("lightgbm_tuned", "linear_ridge", "dlinear", "timesfm_3p0", "timesfm_2p5"):
        assert name in text and name in {o for e in fr.REGISTRY.values() for o in e.outputs}
    assert "timesfm_3p0_cov" not in {o for e in fr.REGISTRY.values() for o in e.outputs}
    assert "ens_lgbm_tfm3" not in {o for e in fr.REGISTRY.values() for o in e.outputs}


def test_dirty_tree_blocks_the_run():
    fr.check_clean_tree(lambda: False)
    with pytest.raises(fr.PlanError, match="uncommitted"):
        fr.check_clean_tree(lambda: True)


def test_main_refuses_an_unfrozen_plan_before_touching_any_data(tmp_path):
    plan = tmp_path / "plan.md"
    plan.write_text("**Status: DRAFT.**", encoding="utf-8")
    with pytest.raises(fr.PlanError):
        fr.main(["--plan", str(plan), "--processed-dir", str(tmp_path / "missing")])


# ---------------------------------------------------------------- windows


def test_runners_default_to_validation_and_can_be_given_the_test_window():
    sales = _sales(2)
    val = resolve_windows(sales, CFG, None)
    assert [w.name for w in val] == ["val_3", "val_2", "val_1"]
    test = locked_window(sales, CFG)
    assert test.name == "test" and test.role == "test"
    assert resolve_windows(sales, CFG, [test]) == [test]
    assert test.test_end == sales["ds"].max()
    assert all(w.test_end < test.test_start for w in validation_windows(sales, CFG))
    assert test == make_windows(sales["ds"].max(), 28, 3, 28)[-1]


# ---------------------------------------------------------------- single-shot behaviour


def _fake(name_out, value=1.0):
    def run(ctx):
        out = []
        for name in name_out:
            res = ModelResult(name)
            res.by_window[ctx.window.name] = {"wrmsse": value, "bias": 0.0}
            actual = ctx.sales.loc[
                ctx.sales["ds"].between(ctx.window.test_start, ctx.window.test_end)
            ]
            res.forecasts[ctx.window.name] = actual[["unique_id", "ds"]].assign(y_hat=value)
            out.append(res)
        return out

    return run


def test_run_final_scores_once_skips_existing_and_redo_is_explicit(tmp_path, monkeypatch):
    # the logic under test is which files exist, not the parquet format: no pyarrow needed
    monkeypatch.setattr(
        pd.DataFrame, "to_parquet", lambda self, path, index=False: self.to_csv(path, index=False)
    )
    sales = _sales(2)
    ctx = _ctx(sales, tmp_path)
    reg = {
        "a": fr.Entry(("a",), _fake(("a",))),
        "b": fr.Entry(("b", "b_median"), _fake(("b", "b_median"))),
        "only_m5": fr.Entry(("c",), _fake(("c",)), datasets=("m5",)),
    }
    root = tmp_path / "test_forecasts"
    first = fr.run_final(ctx, ("a", "b"), reg, root, log=False)
    assert first["ran"] == ["a", "b"] and first["skipped"] == []
    for out in ("a", "b", "b_median"):
        assert (root / out / "test.parquet").is_file()
        payload = json.loads((ctx.reports_dir / f"test_{out}_m5_tiny.json").read_text("utf-8"))
        assert payload["window"] == "test" and payload["test_end"] == "2016-05-22"
    again = fr.run_final(ctx, ("a", "b"), reg, root, log=False)
    assert again["skipped"] == ["a", "b"] and again["ran"] == []  # scored once
    redone = fr.run_final(ctx, ("a", "b"), reg, root, redo=("a",), log=False)
    assert redone["redone"] == ["a"] and redone["skipped"] == ["b"]
    elec = _ctx(sales, tmp_path, dataset="electricity")
    skipped = fr.run_final(elec, ("only_m5",), reg, tmp_path / "e", log=False)
    assert skipped["not_for_dataset"] == ["only_m5"]
    with pytest.raises(fr.PlanError, match="unknown"):
        fr.run_final(ctx, ("zzz",), reg, root, log=False)
    with pytest.raises(fr.PlanError, match="among the models"):
        fr.run_final(ctx, ("a",), reg, root, redo=("b",), log=False)


def test_manifest_records_every_run_with_commit_and_plan_hash(tmp_path):
    sales = _sales(2)
    ctx = _ctx(sales, tmp_path)
    done = {"ran": ["a"], "skipped": [], "redone": [], "not_for_dataset": []}
    fr.write_manifest(ctx, done, "h" * 64, "abc1234", ctx.reports_dir)
    path = fr.write_manifest(
        ctx, done | {"ran": [], "redone": ["a"]}, "h" * 64, "def5678", ctx.reports_dir
    )
    runs = json.loads(path.read_text("utf-8"))["runs"]
    assert [r["git_commit"] for r in runs] == ["abc1234", "def5678"]
    assert runs[1]["redone"] == ["a"] and runs[0]["locked_window"] == ["2016-04-25", "2016-05-22"]


# ---------------------------------------------------------------- the real baseline runner


def test_baselines_on_the_test_window_forecast_only_test_days_and_never_see_them(tmp_path):
    sales = _sales(6)
    ctx = _ctx(sales, tmp_path)
    results = fr._baselines(ctx)
    assert {r.name for r in results} == set(fr.ALL_BASELINES)
    days = pd.date_range(ctx.window.test_start, ctx.window.test_end)
    for r in results:
        frame = r.forecasts["test"]
        assert set(frame["ds"]) == set(days) and set(r.by_window) == {"test"}
    # change the test days' actuals: forecasts must not move, scores must
    spoiled = sales.copy()
    in_test = spoiled["ds"] >= ctx.window.test_start
    spoiled.loc[in_test, "y"] = spoiled.loc[in_test, "y"] + 50.0
    after = fr._baselines(_ctx(spoiled, tmp_path))
    for a, b in zip(results, after, strict=True):
        pd.testing.assert_frame_equal(a.forecasts["test"], b.forecasts["test"])
    assert any(
        a.by_window["test"]["wrmsse"] != b.by_window["test"]["wrmsse"]
        for a, b in zip(results, after, strict=True)
    )


# ---------------------------------------------------------------- frozen linear setting


def test_linear_setting_comes_from_the_validation_report(tmp_path):
    with pytest.raises(fr.PlanError, match="not found"):
        fr.frozen_linear_spec(tmp_path, "m5", "tiny")
    (tmp_path / "linear_ridge_m5_tiny.json").write_text(
        json.dumps({"setting": {"lookback": 728, "weighting": "level", "alpha": 1e-5}}),
        encoding="utf-8",
    )
    spec = fr.frozen_linear_spec(tmp_path, "m5", "tiny")
    assert (spec.lookback, spec.weighting, spec.alpha) == (728, "level", 1e-5)
