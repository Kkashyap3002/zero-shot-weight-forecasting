"""Phase 8a tests: the probe's series selection and context building (no model needed)."""

import numpy as np
import pandas as pd

from forecast_lab.pipeline.timesfm_probe import contexts, select_rows


def test_select_rows_covers_every_class_and_is_fixed_by_the_seed():
    ids = np.array([f"S{i}" for i in range(100)])
    classes = ["intermittent"] * 70 + ["lumpy"] * 20 + ["smooth"] * 7 + ["erratic"] * 3
    series = pd.DataFrame({"unique_id": ids, "demand_class": classes})
    rows = select_rows(ids, series, 24, seed=1)
    assert len(rows) <= 24 and len(set(rows)) == len(rows)
    assert set(np.array(classes)[rows]) == {"intermittent", "lumpy", "smooth", "erratic"}
    assert rows.tolist() == select_rows(ids, series, 24, seed=1).tolist()


def test_contexts_drop_days_before_launch_and_never_read_after_the_origin():
    y = np.array([[np.nan, np.nan, 1.0, 2.0, 3.0, 99.0], [4.0, 5.0, 6.0, 7.0, 8.0, 99.0]])
    ctx, inner_nan = contexts(y, np.array([0, 1]), origin=4)
    assert ctx[0].tolist() == [1.0, 2.0, 3.0] and ctx[1].tolist() == [4.0, 5.0, 6.0, 7.0, 8.0]
    assert inner_nan == 0 and all(c.dtype == np.float32 for c in ctx)


def test_probe_window_loads_the_columns_the_scorer_needs(monkeypatch, tmp_path):
    from forecast_lab.pipeline import timesfm_probe as tp

    ds = pd.date_range("2014-01-01", "2016-05-22")
    sales = pd.DataFrame(
        {
            "unique_id": "I1_CA_1",
            "item_id": "I1",
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": "CA_1",
            "state_id": "CA",
            "ds": ds,
            "y": np.tile([1.0, 0.0, 2.0, 3.0, 0.0, 5.0, 1.0], len(ds) // 7 + 1)[: len(ds)],
            "sell_price": 1.0,
        }
    )
    series = pd.DataFrame({"unique_id": ["I1_CA_1"], "demand_class": ["smooth"]})
    monkeypatch.setattr(tp, "prepared_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(tp, "load_sales", lambda f, columns=None: sales[columns])
    monkeypatch.setattr(tp, "load_series", lambda f: series)
    pw, loaded = tp.probe_window("data/processed", "configs/data.yaml", "configs/backtest.yaml")
    assert pw.window.name == "val_1" and pw.y.shape[0] == 1
    assert loaded is series


def test_mean_forecast_and_truncate():
    from types import SimpleNamespace

    from forecast_lab.pipeline.timesfm_probe import mean_forecast, truncate

    q25 = np.zeros((2, 28, 10))
    q25[..., 0] = 3.0  # 2.5: the first quantile column is the mean
    assert mean_forecast("2.5", (np.ones((2, 28)), q25)).tolist() == [[3.0] * 28] * 2
    q30 = np.tile(np.arange(1.0, 10.0), (28, 1))  # 3.0: nine quantiles 1..9, average 5
    raw30 = [SimpleNamespace(forecast=np.ones(28), quantiles=q30)]
    assert mean_forecast("3.0", raw30)[0].tolist() == [5.0] * 28
    ctx = [np.arange(10.0), np.arange(3.0)]
    assert [len(c) for c in truncate(ctx, 4)] == [4, 3] and truncate(ctx, None) is ctx
