"""Phase 7b tests: DLinear, its training windows and its backtest runner.

The first group needs only numpy: the window sampling must match the closed-form model's
rules exactly, the loss formula must match a direct computation, and the runner is tested with
a stand-in trainer. Tests marked with ``importorskip("torch")`` train the real model.
"""

import json

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import BacktestConfig, DLinearConfig, load_models_config
from forecast_lab.evaluation.splits import make_windows
from forecast_lab.models.linear import (
    LinearModel,
    gather_windows,
    holdout_split,
    input_windows,
    moving_average_matrix,
    normal_equations,
    sample_index,
    scale_inputs,
    solve,
    training_origins,
)
from forecast_lab.pipeline.dlinear_backtest import (
    load_references,
    optimality_gap,
    run_dlinear,
    training_table,
    write_report,
)
from forecast_lab.pipeline.linear_backtest import prepare_window

START = "2015-06-01"
DAYS = 330
WEEK = np.array([5.0, 2.0, 0.0, 8.0, 3.0, 11.0, 1.0])
CFG = BacktestConfig(horizon=28, n_val_windows=3, step=28, exclude_mmdd={})
SMALL = DLinearConfig(
    lookback={"electricity": 28},
    kernel=5,
    batch_size=16,
    learning_rate=0.01,
    max_epochs=40,
    patience=40,
    lr_halving=False,
    train_days=120,
    min_live_days=7,
    num_threads=1,
    chunk_rows=100,
)


def _weekly(levels=(1.0, 3.0, 40.0), days=DAYS):
    ds = pd.date_range(START, periods=days)
    rows = [
        pd.DataFrame(
            {"unique_id": f"S_{i}", "ds": ds, "y": np.tile(WEEK + 1, days // 7 + 1)[:days] * lv}
        )
        for i, lv in enumerate(levels)
    ]
    series = pd.DataFrame({"unique_id": [f"S_{i}" for i in range(len(levels))]})
    return pd.concat(rows, ignore_index=True), series.assign(demand_class="smooth")


def _noisy_panel(n=6, days=300, seed=4):
    rng = np.random.default_rng(seed)
    y = rng.poisson(rng.uniform(0.2, 15, (n, 1)) * np.ones((n, days))).astype(float)
    y[0, :120] = np.nan  # a late launch
    y[1, 50:90] = 0.0  # a long zero stretch
    return y


# ---------------------------------------------------------------- windows (numpy only)


def test_sample_index_uses_the_same_windows_as_the_closed_form_model():
    y = _noisy_panel()
    for lookback in (14, 28, 56):
        origins = training_origins(299, lookback, 28, 200)
        series, origin = sample_index(y, origins, lookback, 28, 7)
        eq = normal_equations(y, 299, lookback, 28, 200, 7)
        assert len(series) == eq.n_samples
        assert origin.min() >= origins.start and origin.max() <= origins.stop - 1


def test_gather_windows_returns_inputs_then_targets():
    y = np.arange(40.0).reshape(2, 20)
    x, t = gather_windows(y, np.array([1, 0]), np.array([5, 9]), 3, 2)
    assert x.tolist() == [[23.0, 24.0, 25.0], [7.0, 8.0, 9.0]]
    assert t.tolist() == [[26.0, 27.0], [10.0, 11.0]]


def test_holdout_targets_never_overlap_stage1_targets():
    origin, lookback, horizon = 400, 56, 28
    stage1, holdout, full = holdout_split(origin, lookback, horizon, 300)
    assert holdout.start + horizon == origin  # holdout targets are the last 28 known days
    assert stage1.stop - 1 + horizon < holdout.start + 1  # stage-1 targets end before them
    assert full.stop - 1 + horizon == origin and full.start == stage1.start
    with pytest.raises(ValueError, match="holdout"):
        holdout_split(lookback + horizon + 10, lookback, horizon, 300)


def test_mean_loss_matches_a_direct_computation():
    y = _noisy_panel()
    for weighting in ("none", "level"):
        eq = normal_equations(y, 299, 28, 28, 200, 7, weighting)
        rng = np.random.default_rng(5)
        coef, intercept = rng.normal(0, 0.05, (28, 28)), rng.normal(1, 0.1, 28)
        series, origin = sample_index(y, training_origins(299, 28, 28, 200), 28, 28, 7)
        x, t = gather_windows(y, series, origin, 28, 28)
        scaled, level = scale_inputs(x)
        w = level if weighting == "level" else np.ones(len(level))
        err = scaled @ coef + intercept - t / level[:, None]
        direct = float((w[:, None] * err**2).sum() / (w.sum() * 28))
        assert eq.mean_loss(coef, intercept) == pytest.approx(direct, rel=1e-8)
        ridge = solve(eq, 1e-8)
        assert eq.mean_loss(ridge.coef, ridge.intercept) <= eq.mean_loss(coef, intercept)


def test_dlinear_config_in_models_yaml():
    cfg = load_models_config("configs/models.yaml").dlinear
    assert cfg.lookback_for("m5") == 728 and cfg.lookback_for("electricity") == 546
    assert cfg.weighting == "level" and cfg.kernel % 2 == 1
    with pytest.raises(KeyError):
        cfg.lookback_for("other")
    with pytest.raises(ValueError):
        DLinearConfig(kernel=24)


# ---------------------------------------------------------------- runner with a stand-in trainer


class _History:
    def __init__(self):
        self.train_loss, self.holdout_loss, self.refit_loss = [0.5, 0.2], [0.4, 0.3], [0.2]
        self.best_epoch, self.n_train_pairs, self.n_holdout_pairs, self.seconds = 2, 100, 3, 0.1


class _ClosedForm:
    """Stands in for a trained DLinear: the closed-form solution, already collapsed."""

    def __init__(self, model):
        self.model = model

    def as_linear(self):
        return self.model


def closed_form_trainer(y, origin, horizon, lookback, cfg, log=None):
    eq = normal_equations(y, origin, lookback, horizon, cfg.train_days, cfg.min_live_days)
    return _ClosedForm(solve(eq, 1e-8)), _History()


def test_runner_scores_every_window_and_reports_the_gap(tmp_path):
    sales, series = _weekly()
    result, histories, linears = run_dlinear(
        sales, CFG, SMALL, "electricity", log=False, trainer=closed_form_trainer
    )
    assert list(result.by_window) == ["val_3", "val_2", "val_1"]
    for m in result.by_window.values():
        assert m["wrmsse"] == pytest.approx(0.0, abs=1e-5)
        # The stand-in is the optimum and the data is exactly periodic: both losses are ~0, so
        # compare them directly (a percentage of ~0 is meaningless).
        assert m["train_loss_dlinear"] == pytest.approx(m["train_loss_closed_form"], abs=1e-6)
        assert m["best_epoch"] == 2
    table = training_table(result, histories)
    assert list(table.index) == ["val_3", "val_2", "val_1"] and table["epochs run"].iloc[0] == 2

    path = write_report(
        result, histories, linears, series, None, SMALL, "electricity", "daily", {}, tmp_path
    )
    text = path.read_text()
    assert "gap to the closed-form optimum" in text and "no tuning" in text
    assert (tmp_path / "dlinear_electricity_daily.json").is_file()


def test_gap_is_positive_for_a_worse_model():
    sales, _ = _weekly()
    window = [w for w in make_windows(sales["ds"].max(), 28, 3, 28) if w.role == "validation"][0]
    pw = prepare_window(sales, window, CFG, "electricity")
    flat = LinearModel(coef=np.zeros((28, 28)), intercept=np.ones(28))  # "every day = the mean"
    gap = optimality_gap(pw, flat, 28, 28, SMALL)
    assert gap["loss_gap_pct"] > 10 and gap["train_loss_closed_form"] < 1e-6


def test_load_references_includes_linear_ridge(tmp_path):
    for name in ("baselines", "linear_ridge", "dlinear"):
        payload = {"models": {name: {"mean": {}, "by_window": {}}}}
        (tmp_path / f"{name}_m5_x.json").write_text(json.dumps(payload))
    refs = load_references(tmp_path, "m5", "x")
    assert set(refs["models"]) == {"baselines", "linear_ridge"}  # never itself


# ---------------------------------------------------------------- the real model (needs torch)


def test_decomposition_and_collapse_match_numpy():
    torch = pytest.importorskip("torch")
    from forecast_lab.models.dlinear import DLinear

    torch.manual_seed(0)
    model = DLinear(lookback=35, horizon=28, kernel=25)
    x = torch.randn(4, 35, dtype=torch.float32)
    remainder, trend = model.decompose(x)
    expected = x.double().numpy() @ moving_average_matrix(35, 25).T
    assert trend.double().numpy() == pytest.approx(expected, abs=1e-5)
    assert (remainder + trend).numpy() == pytest.approx(x.numpy(), abs=1e-6)
    linear = model.as_linear()
    with torch.no_grad():
        out = model(x).double().numpy()
    assert x.double().numpy() @ linear.coef + linear.intercept == pytest.approx(out, abs=1e-4)


def test_training_learns_the_weekly_pattern_and_is_reproducible():
    pytest.importorskip("torch")
    from forecast_lab.models.dlinear import train_dlinear

    sales, _ = _weekly()
    y = np.stack([g["y"].to_numpy() for _, g in sales.groupby("unique_id")])
    origin = 299
    model, history = train_dlinear(y, origin, 28, 28, SMALL)
    again, _ = train_dlinear(y, origin, 28, 28, SMALL)
    a, b = model.as_linear(), again.as_linear()
    assert a.coef == pytest.approx(b.coef) and a.intercept == pytest.approx(b.intercept)

    assert len(history.train_loss) == len(history.holdout_loss) <= SMALL.max_epochs
    assert 1 <= history.best_epoch <= len(history.train_loss)
    assert len(history.refit_loss) == history.best_epoch  # refit runs exactly the best epochs
    assert history.n_holdout_pairs == 3  # one holdout window per series
    # Predicting the window mean every day gives about 0.49 here; the pattern must be learned.
    assert min(history.holdout_loss) < 0.25
    pred = a.predict(input_windows(y, origin, 28))
    assert np.isfinite(pred).all() and (pred >= 0).all()


def test_training_never_reads_after_the_origin():
    pytest.importorskip("torch")
    from forecast_lab.models.dlinear import train_dlinear

    sales, _ = _weekly()
    y = np.stack([g["y"].to_numpy() for _, g in sales.groupby("unique_id")])
    origin = 250
    cfg = SMALL.model_copy(update={"max_epochs": 3, "patience": 3})
    clean = y.copy()
    clean[:, origin + 1 :] = np.nan
    garbage = y.copy()
    garbage[:, origin + 1 :] = 1e6
    a, _ = train_dlinear(clean, origin, 28, 28, cfg)
    b, _ = train_dlinear(garbage, origin, 28, 28, cfg)
    assert a.as_linear().coef == pytest.approx(b.as_linear().coef)


def test_runner_with_the_real_trainer():
    pytest.importorskip("torch")
    sales, _ = _weekly()
    cfg = SMALL.model_copy(update={"max_epochs": 2, "patience": 2})
    result, histories, _ = run_dlinear(sales, CFG, cfg, "electricity", log=False)
    assert set(histories) == {"val_3", "val_2", "val_1"}
    for m in result.by_window.values():
        assert np.isfinite(m["wrmsse"]) and m["train_loss_dlinear"] >= 0
