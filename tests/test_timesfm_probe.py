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
