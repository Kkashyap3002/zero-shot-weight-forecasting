"""Phase 8c tests: TimesFM 3.0 covariates (SNAP, events, past prices) and their plumbing."""

import numpy as np
import pandas as pd
import pytest

from forecast_lab.config import BacktestConfig, TimesFMConfig
from forecast_lab.evaluation.splits import make_windows
from forecast_lab.features.covariates import build_covariates, relative_price
from forecast_lab.features.lags import CalendarInputs, Panel
from forecast_lab.models.timesfm_model import DECILES, TimesFMOutput
from forecast_lab.pipeline.linear_backtest import prepare_window
from forecast_lab.pipeline.timesfm_backtest import cache_key, covariate_factory, run_timesfm

START = "2015-06-01"
DAYS = 330
CFG = BacktestConfig(horizon=28, n_val_windows=3, step=28, exclude_mmdd={})
TF = TimesFMConfig(context_days=64, chunk_series=2)


class StandIn:
    """Seasonal naive that records the contexts and covariates it was given."""

    def __init__(self):
        self.calls, self.covariates = [], []

    def __call__(self, ctx, horizon, covariates=None):
        self.calls.append(ctx)
        self.covariates.append(covariates)
        point = np.stack([np.tile(c[-7:], horizon // 7 + 1)[:horizon] for c in ctx]).astype(float)
        deciles = point[..., None] + np.linspace(-1.0, 1.0, len(DECILES))
        return TimesFMOutput(mean=point, point=point, deciles=deciles)


def make_loader(stand_in):
    return lambda version, cfg: stand_in


def _sales(launch_late=True):
    ds = pd.date_range(START, periods=DAYS)
    frames = []
    for i, (state, level) in enumerate((("CA", 1.0), ("TX", 3.0), ("WI", 10.0))):
        y = np.tile([5.0, 2.0, 0.0, 8.0, 3.0, 11.0, 1.0], DAYS // 7 + 1)[:DAYS] * level
        price = np.where(np.arange(DAYS) < 200, 2.0, 2.5) * (i + 1)
        f = pd.DataFrame({"unique_id": f"S_{i}", "ds": ds, "y": y, "state_id": state,
                          "sell_price": price})  # fmt: skip
        frames.append(f.iloc[200:] if (launch_late and i == 0) else f)  # 18-74 days by window
    return pd.concat(frames, ignore_index=True)


def _calendar():
    ds = pd.date_range(START, periods=DAYS + 60)
    cal = pd.DataFrame({"ds": ds})
    for k, state in enumerate(("CA", "TX", "WI")):
        cal[f"snap_{state}"] = ((ds.day + k) <= 10).astype(int)  # different days per state
    cal["event_name_1"] = np.where(ds.day_of_week == 6, "Sunday", None)
    cal["event_name_2"] = None
    cal["event_type_1"] = np.where(ds.day_of_week == 6, "Cultural", None)
    return cal


def _window(sales, name="val_1"):
    windows = make_windows(sales["ds"].max(), 28, 3, 28)
    return [w for w in windows if w.name == name][0]


def test_relative_price_fills_gaps_and_averages_to_one():
    out = relative_price(np.array([np.nan, 2.0, np.nan, 4.0]))  # filled: 2, 2, 2, 4; mean 2.5
    assert out.tolist() == pytest.approx([0.8, 0.8, 0.8, 1.6])
    assert relative_price(np.full(3, np.nan)).tolist() == [1.0, 1.0, 1.0]


def test_build_covariates_shapes_and_alignment():
    sales = _sales(launch_late=False)
    window = _window(sales)
    train = sales.loc[sales["ds"] <= window.train_end]
    panel = Panel.from_long(train, 28, window.train_end, with_price=True)
    cal = CalendarInputs.from_frame(_calendar(), panel, np.array(["CA", "TX", "WI"]))
    covs = build_covariates(panel, cal, np.array([2, 0]), [64, 10], 28)
    assert covs.past_future[0].shape == (2, 92) and covs.past_only[0].shape == (1, 64)
    assert covs.past_future[1].shape == (2, 38) and covs.past_only[1].shape == (1, 10)
    # SNAP of row 2 (WI) over its context + horizon, read straight from the calendar
    dates = panel.dates[panel.origin - 63 : panel.origin + 29]
    expected = ((dates.day + 2) <= 10).astype("float32")
    assert covs.past_future[0][0] == pytest.approx(expected)
    assert covs.past_future[0][1] == pytest.approx((dates.day_of_week == 6).astype("float32"))
    assert covs.slice(1, 2).past_only[0].shape == (1, 10) and len(covs) == 2


def test_future_prices_never_reach_the_covariates():
    sales = _sales()
    window = _window(sales)
    pw = prepare_window(sales, window, CFG, "electricity")
    changed = sales.copy()
    changed.loc[changed["ds"] > window.train_end, "sell_price"] = 1e6
    rows = np.array([0, 1, 2])
    assert len(pw.ids) == 3
    a = covariate_factory(sales, _calendar(), pw, 28)(rows, [64, 64, 64])
    b = covariate_factory(changed, _calendar(), pw, 28)(rows, [64, 64, 64])
    for x, y in zip(a.past_only + a.past_future, b.past_only + b.past_future, strict=True):
        assert np.array_equal(x, y)


def test_runner_passes_matching_covariates_and_names_the_model(tmp_path):
    sales = _sales()
    stand_in = StandIn()
    mean_res, median_res = run_timesfm(
        sales, CFG, TF, "3.0", "electricity", "v1", tmp_path, make_loader(stand_in),
        log=False, calendar=_calendar(),
    )  # fmt: skip
    assert mean_res.name == "timesfm_3p0_cov" and median_res.name == "timesfm_3p0_cov_median"
    for ctx, covs in zip(stand_in.calls, stand_in.covariates, strict=True):
        assert covs is not None and len(covs) == len(ctx)
        for c, po, pf in zip(ctx, covs.past_only, covs.past_future, strict=True):
            assert po.shape == (1, len(c)) and pf.shape == (2, len(c) + 28)
    lengths = {len(c) for call in stand_in.calls for c in call}
    assert max(lengths) == 64 and min(lengths) < 64  # the late series has shorter contexts
    assert all(p.parent.name == "timesfm_3p0_cov" for p in tmp_path.rglob("*.npz"))


def test_covariates_need_timesfm_3_and_change_the_cache_key():
    with pytest.raises(ValueError, match="3.0 only"):
        run_timesfm(_sales(), CFG, TF, "2.5", "electricity", "v1", None, make_loader(StandIn()),
                    log=False, calendar=_calendar())  # fmt: skip
    plain = cache_key("3.0", TF, "v1", "val_1")
    assert plain == cache_key("3.0", TF, "v1", "val_1", covariates=False)
    assert plain != cache_key("3.0", TF, "v1", "val_1", covariates=True)
    flipped = TF.model_copy(update={"covariate_univariate": True})
    assert cache_key("3.0", TF, "v1", "val_1", True) != cache_key(
        "3.0", flipped, "v1", "val_1", True
    )


def test_cli_rejects_covariates_for_2_5_and_skips_electricity(capsys):
    from forecast_lab.pipeline import timesfm_backtest as tb

    with pytest.raises(SystemExit):
        tb.main(["--model", "2.5", "--covariates", "--no-track"])
    tb.main(["--model", "3.0", "--covariates", "--dataset", "electricity", "--no-track"])
    assert "covariates exist for M5 only" in capsys.readouterr().out
