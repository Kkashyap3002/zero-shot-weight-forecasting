"""Thin wrapper around LightGBM for the global forecasting model (Phase 6).

Kept small on purpose: all the forecasting logic (features, windows, scaling) lives in
``forecast_lab.features.lags`` and the runner. This module only trains a booster, predicts
and reports feature importance, so the LightGBM calls are in one place.

LightGBM is imported inside the functions, so the rest of the package (and its tests) works
without it installed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from forecast_lab.config import LightGBMConfig


def train_booster(x: pd.DataFrame, y: np.ndarray, cfg: LightGBMConfig) -> Any:
    """Train one LightGBM booster.

    Unordered pandas ``category`` columns are treated as categorical features automatically
    (``categorical_feature="auto"``, the documented default for DataFrames).

    Args:
        x: Feature rows.
        y: Target per row (units, or units / level in scaled mode). Must be >= 0 for the
            Tweedie and Poisson objectives.
        cfg: Parameters and number of boosting rounds.

    Returns:
        The trained ``lightgbm.Booster``.
    """
    import lightgbm as lgb

    if cfg.objective in ("tweedie", "poisson") and float(np.nanmin(y)) < 0:
        raise ValueError(f"objective {cfg.objective!r} needs a non-negative target")
    data = lgb.Dataset(x, label=y, free_raw_data=False)
    return lgb.train(cfg.params(), data, num_boost_round=cfg.num_boost_round)


def predict(booster: Any, x: pd.DataFrame, cfg: LightGBMConfig) -> np.ndarray:
    """Predict on the original scale, never below zero.

    ``predict`` returns transformed values (units) unless ``raw_score=True``. The LightGBM docs
    don't spell this out for Tweedie, so a check refuses negative output: a log-link model
    can't predict below zero, so negatives would mean we were handed raw scores.
    """
    pred = np.asarray(booster.predict(x, raw_score=False), dtype="float64")
    if cfg.objective in ("tweedie", "poisson") and pred.size and float(pred.min()) < 0:
        raise RuntimeError("negative predictions from a log-link objective: raw scores returned?")
    return np.maximum(pred, 0.0)


def importance(booster: Any) -> pd.Series:
    """Share of the total split gain per feature (sums to 1), largest first."""
    gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype="float64")
    share = pd.Series(gain, index=booster.feature_name())
    total = share.sum()
    return (share / total if total > 0 else share).sort_values(ascending=False)
