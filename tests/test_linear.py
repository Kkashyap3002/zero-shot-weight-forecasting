"""Phase 7a tests: the closed-form linear model and its backtest runner.

Exact answers come from data that repeats weekly: the same weekday one week earlier is then
a perfect forecast, and a linear map can represent it, so the fitted model must forecast the
validation windows with (almost) zero error.
"""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import BacktestConfig, LinearConfig, load_models_config
from forecast_lab.evaluation.splits import make_windows
from forecast_lab.models.linear import (
    LinearModel,
    dlinear_as_linear,
    fill_excluded_days,
    input_windows,
    moving_average_matrix,
    normal_equations,
    scale_inputs,
    solve,
    training_origins,
)
from forecast_lab.pipeline.linear_backtest import (
    Spec,
    best_spec,
    check_tune_windows,
    prepare_window,
    run_grid,
    run_linear,
    weight_by_input_week,
    write_report,
)

START = "2015-06-01"
DAYS = 330
WEEK = np.array([5.0, 2.0, 0.0, 8.0, 3.0, 11.0, 1.0])
CFG = BacktestConfig(horizon=28, n_val_windows=3, step=28, exclude_mmdd={})
LIN = LinearConfig(
    lookbacks=(14, 28), alphas=(1e-8, 1.0), train_days=120, min_live_days=7, chunk_rows=50
)


def _weekly_sales(levels=(1.0, 3.0, 40.0), days=DAYS, launch_late=False):
    ds = pd.date_range(START, periods=days)
    rows = []
    for i, level in enumerate(levels):
        y = np.tile(WEEK + 1, days // 7 + 1)[:days] * level
        frame = pd.DataFrame({"unique_id": f"S_{i}", "ds": ds, "y": y})
        if launch_late and i == 0:
            frame = frame.iloc[200:]  # launched 200 days in
        rows.append(frame)
    sales = pd.concat(rows, ignore_index=True)
    series = pd.DataFrame(
        {"unique_id": [f"S_{i}" for i in range(len(levels))], "demand_class": "smooth"}
    )
    return sales, series


# ---------------------------------------------------------------- DLinear as one matrix


def test_moving_average_matrix_matches_padded_average():
    rng = np.random.default_rng(1)
    for length, kernel in ((30, 25), (10, 25), (7, 3)):
        x = rng.normal(size=length)
        pad = (kernel - 1) // 2
        padded = np.concatenate([np.repeat(x[0], pad), x, np.repeat(x[-1], pad)])
        expected = np.convolve(padded, np.ones(kernel) / kernel, mode="valid")
        m = moving_average_matrix(length, kernel)
        assert m @ x == pytest.approx(expected)
        assert m.sum(axis=1) == pytest.approx(np.ones(length))


def test_moving_average_matrix_rejects_even_kernel():
    with pytest.raises(ValueError, match="odd"):
        moving_average_matrix(10, 4)


def test_dlinear_collapses_to_one_linear_map():
    rng = np.random.default_rng(2)
    length, horizon, kernel = 35, 28, 25
    ws, wt = rng.normal(size=(horizon, length)), rng.normal(size=(horizon, length))
    bs, bt = rng.normal(size=horizon), rng.normal(size=horizon)
    x = rng.normal(size=(4, length))
    trend = x @ moving_average_matrix(length, kernel).T
    dlinear = (x - trend) @ ws.T + bs + trend @ wt.T + bt  # the two-branch forward pass
    coef, intercept = dlinear_as_linear(ws, wt, bs, bt, kernel)
    assert x @ coef + intercept == pytest.approx(dlinear)


# ---------------------------------------------------------------- scaling and windows


def test_scale_inputs_fills_missing_days_and_handles_zero_windows():
    x = np.array([[np.nan, 2.0, 4.0], [0.0, 0.0, 0.0], [np.nan, np.nan, np.nan]])
    scaled, level = scale_inputs(x)
    assert level[0] == 3.0 and level[1] == 0.0 and np.isnan(level[2])
    assert scaled[0] == pytest.approx([1.0, 2 / 3, 4 / 3])  # missing day = the window mean
    assert (scaled[1:] == 0).all()


def test_predict_gives_zero_for_zero_windows_and_never_negative():
    model = LinearModel(coef=np.full((3, 2), -1.0), intercept=np.array([0.5, 0.5]))
    out = model.predict(np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]))
    assert (out == 0).all()  # zero level -> 0; negative forecast -> clipped to 0


def test_training_origins_keep_targets_on_or_before_the_origin():
    r = training_origins(origin=200, lookback=28, horizon=28, train_days=120)
    assert r.stop - 1 + 28 == 200  # the last target day is the origin itself
    assert r.start == 80
    with pytest.raises(ValueError, match="not enough history"):
        training_origins(origin=40, lookback=28, horizon=28, train_days=120)


def test_input_windows_pad_before_the_panel_start():
    y = np.arange(10.0).reshape(1, 10)
    assert input_windows(y, 4, 3).tolist() == [[2.0, 3.0, 4.0]]
    padded = input_windows(y, 1, 4)
    assert np.isnan(padded[0, :2]).all() and padded[0, 2:].tolist() == [0.0, 1.0]


def test_fill_excluded_days_uses_the_value_a_week_earlier():
    dates = pd.date_range("2015-12-10", periods=20)
    y = np.arange(20.0).reshape(1, 20)
    y[0, 15] = 0.0  # 2015-12-25, stores closed
    out = fill_excluded_days(y, dates, ("12-25",))
    assert out[0, 15] == 8.0 and y[0, 15] == 0.0  # filled in a copy
    assert fill_excluded_days(y, dates, ()) == pytest.approx(y)


# ---------------------------------------------------------------- leakage and fitting


def test_normal_equations_never_read_after_the_origin():
    sales, _ = _weekly_sales()
    y = np.stack([g["y"].to_numpy() for _, g in sales.groupby("unique_id")])
    origin = 250
    clean = y.copy()
    clean[:, origin + 1 :] = np.nan
    garbage = y.copy()
    garbage[:, origin + 1 :] = np.random.default_rng(3).uniform(0, 1e6, (3, DAYS - origin - 1))
    a = normal_equations(clean, origin, 28, 28, 120, 7)
    b = normal_equations(garbage, origin, 28, 28, 120, 7)
    assert a.xtx == pytest.approx(b.xtx) and a.xty == pytest.approx(b.xty)
    changed = y.copy()
    changed[:, origin] += 5.0  # the origin itself is a legitimate target day
    c = normal_equations(changed, origin, 28, 28, 120, 7)
    assert not np.allclose(a.xty, c.xty)


def test_level_weighting_changes_the_fit_only_through_the_weights():
    rng = np.random.default_rng(4)
    y = rng.poisson(rng.uniform(0.5, 20, (6, 1)) * np.ones((6, 300))).astype(float)
    plain = normal_equations(y, 299, 28, 28, 200, 7, "none")
    level = normal_equations(y, 299, 28, 28, 200, 7, "level")
    assert plain.n_samples == level.n_samples
    assert plain.weight_sum == plain.n_samples and level.weight_sum != level.n_samples


def test_solve_rejects_zero_alpha():
    y = np.tile(WEEK + 1, 50)[None, :300]
    eq = normal_equations(y, 299, 14, 28, 200, 7)
    with pytest.raises(ValueError, match="positive"):
        solve(eq, 0.0)


def test_weekly_data_is_forecast_exactly_after_scaling():
    sales, _ = _weekly_sales(levels=(1.0, 7.0, 300.0))
    y = np.stack([g["y"].to_numpy() for _, g in sales.groupby("unique_id")])
    origin = 271
    model = solve(normal_equations(y, origin, 28, 28, 200, 7), 1e-8)
    pred = model.predict(input_windows(y, origin, 28))
    assert pred == pytest.approx(y[:, origin + 1 : origin + 29], rel=1e-5, abs=1e-6)
    weeks = weight_by_input_week(model, weeks=4)
    assert list(weeks.index) == ["week 1", "week 2", "week 3", "week 4", "older", "intercept"]


# ---------------------------------------------------------------- runner


def test_grid_runs_on_tune_windows_only_and_picks_the_best():
    sales, _ = _weekly_sales()
    windows = [w for w in make_windows(sales["ds"].max(), 28, 3, 28) if w.role == "validation"]
    prepared = {w.name: prepare_window(sales, w, CFG, "electricity") for w in windows}
    grid = run_grid(prepared, LIN, 28, log=False)
    assert len(grid) == 2 * 2 * 2  # lookbacks x weightings x alphas
    assert "wrmsse_val_1" not in grid  # the held-out window is never scored in the grid
    assert grid["wrmsse_mean"].is_monotonic_increasing
    spec = best_spec(grid)
    assert spec.alpha == 1e-8 and grid["wrmsse_mean"].iloc[0] == pytest.approx(0.0, abs=1e-5)


def test_check_tune_windows():
    windows = [w for w in make_windows("2016-01-01", 28, 3, 28) if w.role == "validation"]
    check_tune_windows(("val_3", "val_2"), windows)
    with pytest.raises(ValueError, match="not validation windows"):
        check_tune_windows(("val_2", "test"), windows)
    with pytest.raises(ValueError, match="held-out"):
        check_tune_windows(("val_3", "val_2", "val_1"), windows)


def test_run_linear_scores_every_validation_window_with_late_launches(tmp_path):
    sales, series = _weekly_sales(launch_late=True)
    spec = Spec(lookback=28, weighting="none", alpha=1e-8)
    result, models = run_linear(sales, CFG, LIN, spec, "electricity", log=False)
    assert list(result.by_window) == ["val_3", "val_2", "val_1"]
    for metrics in result.by_window.values():
        # Training windows that straddle the late launch are filled with the window mean and
        # are not perfectly predictable, so the fit is close to exact but not exact.
        assert 0.0 <= metrics["wrmsse"] < 0.02
        assert metrics["scored_rows"] == 3 * 28  # the late series is forecast and scored
    assert set(models) == {"val_3", "val_2", "val_1"}

    grid = pd.DataFrame(
        [
            {
                "lookback": 28,
                "weighting": "none",
                "alpha": 1e-8,
                "wrmsse_val_3": 0.0,
                "wrmsse_val_2": 0.0,
                "wrmsse_mean": 0.0,
                "fit_seconds": 0.1,
            }
        ]
    )
    references = {
        "models": {"seasonal_mean": {"mean": result.mean_metrics(), "by_window": result.by_window}}
    }
    path = write_report(
        result,
        spec,
        grid,
        models,
        series,
        references,
        "electricity",
        "full",
        {"dataset_version": "x"},
        tmp_path,
        ("val_3", "val_2"),
    )
    text = path.read_text()
    assert "held-out window(s), not used to choose: val_1" in text
    assert "seasonal_mean" in text and "week 1" in text
    assert (tmp_path / "linear_ridge_electricity_full_grid.csv").is_file()


def test_christmas_is_filled_in_the_m5_history():
    ds = pd.date_range("2014-10-01", "2016-03-27")
    y = np.tile(WEEK + 1, len(ds) // 7 + 1)[: len(ds)]
    y[ds.strftime("%m-%d") == "12-25"] = 0.0
    sales = pd.DataFrame({"unique_id": "A", "ds": ds, "y": y, "sell_price": 1.0})
    cfg = CFG.model_copy(
        update={"exclude_mmdd": {"m5": ("12-25",)}, "levels": {"m5": ((), ("unique_id",))}}
    )
    window = [w for w in make_windows(ds.max(), 28, 3, 28) if w.role == "validation"][-1]
    pw = prepare_window(sales, window, cfg, "m5")
    xmas = np.flatnonzero(pd.date_range(ds[0], periods=pw.y.shape[1]).strftime("%m-%d") == "12-25")
    assert (pw.y[0, xmas] == pw.y[0, xmas - 7]).all() and (pw.y[0, xmas] > 0).all()


def test_models_yaml_has_a_valid_linear_section():
    lin = load_models_config("configs/models.yaml").linear
    assert lin.tune_windows == ("val_3", "val_2")
    assert lin.min_live_days <= min(lin.lookbacks)
    with pytest.raises(ValueError):
        LinearConfig(alphas=(0.0,))
    with pytest.raises(ValueError):
        LinearConfig(lookbacks=(14,), min_live_days=28)


def test_edge_notes_flag_choices_at_the_grid_edge():
    from forecast_lab.pipeline.linear_backtest import edge_notes

    lin = LinearConfig(lookbacks=(28, 56, 112), alphas=(0.01, 0.1, 1.0))
    assert edge_notes(Spec(56, "none", 0.1), lin) == []
    notes = edge_notes(Spec(112, "none", 0.01), lin)
    assert len(notes) == 2 and "lookback 112" in notes[0] and "alpha 0.01" in notes[1]


def test_main_runs_end_to_end_without_tracking(tmp_path, monkeypatch):
    from forecast_lab.pipeline import linear_backtest as lb

    sales, series = _weekly_sales()
    folder = tmp_path / "full"
    saved = {}
    monkeypatch.setattr(lb, "prepared_dir", lambda *a, **k: folder)
    monkeypatch.setattr(lb, "load_sales", lambda f, columns=None: sales[columns])
    monkeypatch.setattr(lb, "load_series", lambda f: series)
    monkeypatch.setattr(lb, "dataset_version", lambda f: "test-version")
    monkeypatch.setattr(lb, "save_forecasts", lambda results, out: saved.update(results))
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        "models:\n  linear:\n    lookbacks: [14, 28]\n    alphas: [0.00000001, 1.0]\n"
        "    train_days: 120\n    min_live_days: 7\n",
        encoding="utf-8",
    )
    lb.main(
        [
            "--dataset", "electricity",
            "--models-config", str(models_yaml),
            "--reports-dir", str(tmp_path / "reports"),
            "--no-track",
        ]
    )  # fmt: skip
    report = (tmp_path / "reports" / "linear_ridge_electricity_full.md").read_text()
    assert "chosen setting: L=14" in report or "chosen setting: L=28" in report
    assert set(saved["linear_ridge"].forecasts) == {"val_3", "val_2", "val_1"}
