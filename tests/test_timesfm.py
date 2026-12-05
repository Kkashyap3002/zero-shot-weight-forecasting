"""Phase 8b tests: the TimesFM adapters, cache and backtest runner, with a stand-in model.

The stand-in repeats the last 7 days (a seasonal-naive forecast). On data that repeats weekly
that is exact, so the runner must score 0 and its intervals must behave as constructed.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import BacktestConfig, TimesFMConfig, load_models_config
from forecast_lab.models.timesfm_model import DECILES, TimesFMOutput, from_25, from_30
from forecast_lab.pipeline.timesfm_backtest import (
    cache_key,
    load_references,
    run_timesfm,
    to_frame,
    write_report,
)

START = "2015-06-01"
DAYS = 330
WEEK = np.array([5.0, 2.0, 0.0, 8.0, 3.0, 11.0, 1.0])
CFG = BacktestConfig(horizon=28, n_val_windows=3, step=28, exclude_mmdd={})
TF = TimesFMConfig(context_days=64, chunk_series=2)


def _weekly(levels=(1.0, 3.0, 40.0)):
    ds = pd.date_range(START, periods=DAYS)
    rows = [
        pd.DataFrame(
            {"unique_id": f"S_{i}", "ds": ds, "y": np.tile(WEEK + 1, DAYS // 7 + 1)[:DAYS] * lv}
        )
        for i, lv in enumerate(levels)
    ]
    series = pd.DataFrame({"unique_id": [f"S_{i}" for i in range(len(levels))]})
    return pd.concat(rows, ignore_index=True), series.assign(demand_class="smooth")


class StandIn:
    """Seasonal naive with a +-1 band; records what it was given."""

    def __init__(self):
        self.calls: list[list[np.ndarray]] = []
        self.covariates: list = []

    def __call__(self, ctx, horizon, covariates=None):
        self.calls.append(ctx)
        self.covariates.append(covariates)
        point = np.stack([np.tile(c[-7:], horizon // 7 + 1)[:horizon] for c in ctx]).astype(float)
        offsets = np.linspace(-1.0, 1.0, len(DECILES))
        deciles = point[..., None] + offsets
        return TimesFMOutput(mean=point, point=point - 0.5, deciles=deciles)


def make_loader(stand_in):
    def loader(version, cfg):
        return stand_in

    return loader


def refuse(version, cfg):
    raise AssertionError("the model must not be loaded when every window is cached")


# ---------------------------------------------------------------- adapters


def test_from_25_takes_the_mean_from_the_first_quantile_column():
    q = np.zeros((2, 28, 10))
    q[..., 0] = 7.0
    q[..., 1:] = np.arange(1, 10)
    out = from_25((np.full((2, 28), 5.0), q))
    assert (out.mean == 7.0).all() and (out.point == 5.0).all()
    assert out.deciles.shape == (2, 28, 9) and (out.deciles[0, 0] == np.arange(1, 10)).all()
    with pytest.raises(ValueError, match="10 quantile columns"):
        from_25((np.zeros((2, 28)), np.zeros((2, 28, 9))))


def test_from_30_averages_the_nine_quantiles():
    q = np.tile(np.arange(1.0, 10.0), (28, 1))
    out = from_30([SimpleNamespace(forecast=np.full(28, 4.0), quantiles=q)] * 3)
    assert out.mean.shape == (3, 28) and (out.mean == 5.0).all() and (out.point == 4.0).all()
    with pytest.raises(ValueError, match="9 quantiles"):
        from_30([SimpleNamespace(forecast=np.zeros(28), quantiles=np.zeros((28, 10)))])


def test_clipped_removes_negative_values():
    out = TimesFMOutput(np.array([[-1.0, 2.0]]), np.array([[-3.0, 1.0]]), -np.ones((1, 2, 9)))
    c = out.clipped()
    assert c.mean.min() == 0 and c.point.min() == 0 and c.deciles.max() == 0


def test_to_frame_has_the_decile_columns():
    out = to_frame(np.array(["A", "B"]), pd.date_range("2016-01-01", periods=28),
                   np.ones((2, 28)), np.zeros((2, 28, 9)))  # fmt: skip
    assert list(out.columns) == ["unique_id", "ds", "y_hat", *[f"q{q:g}" for q in DECILES]]
    assert len(out) == 56 and out["ds"].iloc[28] == pd.Timestamp("2016-01-01")


def test_cache_key_changes_with_every_setting():
    base = cache_key("3.0", TF, "v1", "val_1")
    assert base == cache_key("3.0", TF, "v1", "val_1")
    assert len({
        base,
        cache_key("2.5", TF, "v1", "val_1"),
        cache_key("3.0", TF.model_copy(update={"context_days": 128}), "v1", "val_1"),
        cache_key("3.0", TF, "v2", "val_1"),
        cache_key("3.0", TF, "v1", "val_2"),
    }) == 5  # fmt: skip


def test_timesfm_config_in_models_yaml():
    cfg = load_models_config("configs/models.yaml").timesfm
    assert cfg.context_days == 1024 and set(cfg.checkpoints) == {"2.5", "3.0"}
    with pytest.raises(ValueError, match="multiple of 32"):
        TimesFMConfig(context_days=1000)


# ---------------------------------------------------------------- runner


def test_runner_scores_both_rows_and_uses_only_the_last_context_days(tmp_path):
    sales, series = _weekly()
    stand_in = StandIn()
    mean_res, median_res = run_timesfm(
        sales, CFG, TF, "3.0", "electricity", "v1", tmp_path, make_loader(stand_in), log=False
    )
    assert mean_res.name == "timesfm_3p0" and median_res.name == "timesfm_3p0_median"
    assert list(mean_res.by_window) == ["val_3", "val_2", "val_1"]
    for window in mean_res.by_window:
        m, md = mean_res.by_window[window], median_res.by_window[window]
        assert m["wrmsse"] == pytest.approx(0.0, abs=1e-9)  # seasonal naive is exact here
        assert md["wrmsse"] > 0  # the "median" row is shifted by -0.5
        assert m["coverage_80"] == 1.0 and m["width_80"] == pytest.approx(2.0)  # q0.1=-1, q0.9=+1
    assert len(stand_in.calls) == 3 * 2  # 3 windows x 2 chunks of at most 2 series
    assert all(len(c) == 64 for call in stand_in.calls for c in call)  # truncated to 64 days
    assert len(list(tmp_path.rglob("*.npz"))) == 3


def test_a_second_run_reads_the_cache_and_gives_the_same_scores(tmp_path):
    sales, _ = _weekly()
    first, _ = run_timesfm(
        sales, CFG, TF, "2.5", "electricity", "v1", tmp_path, make_loader(StandIn()), log=False
    )
    again, _ = run_timesfm(sales, CFG, TF, "2.5", "electricity", "v1", tmp_path, refuse, log=False)
    for w in first.by_window:
        assert again.by_window[w]["wrmsse"] == first.by_window[w]["wrmsse"]
        pd.testing.assert_frame_equal(again.forecasts[w], first.forecasts[w])


def test_the_model_never_sees_days_after_the_origin(tmp_path):
    sales, _ = _weekly()
    a, b = StandIn(), StandIn()
    run_timesfm(sales, CFG, TF, "3.0", "electricity", "v1", tmp_path / "a", make_loader(a),
                log=False)  # fmt: skip
    changed = sales.copy()
    last_origin = pd.Timestamp(START) + pd.Timedelta(days=DAYS - 1 - 28)
    changed.loc[changed["ds"] > last_origin, "y"] = 1e6  # only the val_1 horizon changes
    run_timesfm(changed, CFG, TF, "3.0", "electricity", "v1", tmp_path / "b", make_loader(b),
                log=False)  # fmt: skip
    for ca, cb in zip(a.calls, b.calls, strict=True):
        assert all(np.array_equal(x, y) for x, y in zip(ca, cb, strict=True))


def test_report_flags_electricity_and_lists_both_rows(tmp_path):
    sales, series = _weekly()
    mean_res, median_res = run_timesfm(
        sales, CFG, TF, "3.0", "electricity", "v1", tmp_path, make_loader(StandIn()), log=False
    )
    path = write_report(
        mean_res, median_res, series, None, TF, "3.0", "electricity", "daily", {}, tmp_path
    )
    text = path.read_text()
    assert "Possibly memorised" in text and "Non-Commercial" in text
    assert "timesfm_3p0_median" in text and "80% interval" in text
    other = write_report(mean_res, median_res, series, None, TF, "3.0", "m5", "x", {}, tmp_path)
    assert "Possibly memorised" not in other.read_text()


def test_load_references_skips_its_own_rows(tmp_path):
    import json

    for name in ("baselines", "timesfm_2p5", "timesfm_3p0"):
        payload = {"models": {name: {"mean": {}, "by_window": {}},
                              f"{name}_median": {"mean": {}, "by_window": {}}}}  # fmt: skip
        (tmp_path / f"{name}_m5_x.json").write_text(json.dumps(payload))
    refs = load_references(tmp_path, "m5", "x", {"timesfm_3p0", "timesfm_3p0_median"})
    assert set(refs["models"]) == {"baselines", "baselines_median", "timesfm_2p5",
                                   "timesfm_2p5_median"}  # fmt: skip


def test_main_runs_end_to_end_without_tracking(tmp_path, monkeypatch):
    from forecast_lab.models import timesfm_model
    from forecast_lab.pipeline import timesfm_backtest as tb

    sales, series = _weekly()
    saved = {}
    monkeypatch.setattr(tb, "prepared_dir", lambda *a, **k: tmp_path / "daily")
    monkeypatch.setattr(tb, "load_sales", lambda f, columns=None: sales[columns])
    monkeypatch.setattr(tb, "load_series", lambda f: series)
    monkeypatch.setattr(tb, "dataset_version", lambda f: "test-version")
    monkeypatch.setattr(tb, "save_forecasts", lambda results, out: saved.update(results))
    monkeypatch.setattr(timesfm_model, "load", make_loader(StandIn()))
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        f"models:\n  timesfm:\n    context_days: 64\n    cache_dir: {tmp_path / 'cache'}\n",
        encoding="utf-8",
    )
    tb.main(
        [
            "--model", "3.0", "--dataset", "electricity",
            "--models-config", str(models_yaml),
            "--reports-dir", str(tmp_path / "reports"), "--no-track",
        ]
    )  # fmt: skip
    assert (tmp_path / "reports" / "timesfm_3p0_electricity_daily.md").is_file()
    assert set(saved) == {"timesfm_3p0", "timesfm_3p0_median"}
