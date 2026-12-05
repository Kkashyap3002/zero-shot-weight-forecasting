"""Phase 8: TimesFM 2.5 and 3.0 behind one small interface, zero-shot on CPU.

Both models get the same input (the last ``context_days`` days of each series, nothing after
the forecast origin) and return the same three arrays:

* ``mean``: the mean forecast, scored by WRMSSE (D-052). TimesFM 2.5 has a mean output; for
  3.0 it is the average of its nine quantiles (0.1-0.9), an approximation of the mean.
* ``point``: each model's own point forecast, which is the median. On intermittent series the
  median day is often 0, so this forecast runs low; it is reported as a second row.
* ``deciles``: quantiles 0.1, 0.2, ..., 0.9.

The probe (Phase 8a) found the API used here: 2.5 returns ``(point, quantiles)`` with the mean
as the first of 10 quantile columns; 3.0's ``predict_batch`` returns a generator of outputs with
``.forecast`` and ``.quantiles`` and needs ``univariate=True`` to forecast series one by one.
``timesfm`` and ``torch`` are imported only when a model is loaded, so tests run without them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forecast_lab.config import TimesFMConfig

if TYPE_CHECKING:
    from forecast_lab.features.covariates import Covariates

DECILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class TimesFMOutput:
    """Forecasts for ``n`` series: ``mean`` and ``point`` ``(n, H)``, ``deciles`` ``(n, H, 9)``."""

    mean: np.ndarray
    point: np.ndarray
    deciles: np.ndarray

    def clipped(self) -> TimesFMOutput:
        """All values at least 0 (sales and energy use cannot be negative)."""
        return TimesFMOutput(
            np.maximum(self.mean, 0.0), np.maximum(self.point, 0.0), np.maximum(self.deciles, 0.0)
        )

    @staticmethod
    def concat(parts: list[TimesFMOutput]) -> TimesFMOutput:
        """Stack outputs of consecutive chunks of series."""
        return TimesFMOutput(
            np.concatenate([p.mean for p in parts]),
            np.concatenate([p.point for p in parts]),
            np.concatenate([p.deciles for p in parts]),
        )


# predict(contexts, horizon, covariates=None) -> TimesFMOutput
Predict = Callable[..., TimesFMOutput]


def contexts(y: np.ndarray, rows: np.ndarray, origin: int) -> tuple[list[np.ndarray], int]:
    """History up to and including ``origin`` for each row, days before launch removed.

    Returns:
        The float32 contexts and how many NaN days were left inside a context after the
        launch (filled with 0; expected to be 0 for prepared data).
    """
    out, inner_nan = [], 0
    for r in rows:
        h = y[r, : origin + 1]
        live = np.flatnonzero(~np.isnan(h))
        h = h[live[0] :] if len(live) else h[-1:]
        inner_nan += int(np.isnan(h).sum())
        out.append(np.nan_to_num(h, nan=0.0).astype(np.float32))
    return out, inner_nan


def truncate(ctx: list[np.ndarray], days: int | None) -> list[np.ndarray]:
    """Keep only the last ``days`` days of every context (``None`` keeps everything)."""
    return ctx if days is None else [c[-days:] for c in ctx]


def from_25(raw: tuple[np.ndarray, np.ndarray]) -> TimesFMOutput:
    """2.5's ``(point, quantiles)``: quantile column 0 is the mean, columns 1-9 are 0.1-0.9."""
    point, q = np.asarray(raw[0], dtype=float), np.asarray(raw[1], dtype=float)
    if q.shape[-1] != 10:
        raise ValueError(f"expected 10 quantile columns from TimesFM 2.5, got {q.shape[-1]}")
    return TimesFMOutput(mean=q[..., 0], point=point, deciles=q[..., 1:])


def from_30(outputs: list[object]) -> TimesFMOutput:
    """3.0's list of outputs with ``.forecast (H,)`` and ``.quantiles (H, 9)``."""
    point = np.stack([np.asarray(o.forecast, dtype=float) for o in outputs])  # type: ignore[attr-defined]
    q = np.stack([np.asarray(o.quantiles, dtype=float) for o in outputs])  # type: ignore[attr-defined]
    if q.shape[-1] != len(DECILES):
        raise ValueError(f"expected 9 quantiles from TimesFM 3.0, got {q.shape[-1]}")
    return TimesFMOutput(mean=q.mean(axis=-1), point=point, deciles=q)


def load(version: str, cfg: TimesFMConfig) -> Predict:
    """Load one TimesFM version on CPU and return its ``predict(contexts, horizon)``.

    Raises:
        KeyError: If ``version`` has no checkpoint in the config.
        ValueError: If 3.0's configured quantiles are not the deciles.
    """
    import torch

    torch.set_num_threads(cfg.num_threads)
    checkpoint = cfg.checkpoints[version]
    if version == "2.5":
        import timesfm

        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(checkpoint, torch_compile=False)
        model.compile(
            timesfm.ForecastConfig(
                max_context=cfg.context_days,
                max_horizon=cfg.max_horizon,
                per_core_batch_size=cfg.batch_size,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )

        def predict25(
            ctx: list[np.ndarray], h: int, covariates: Covariates | None = None
        ) -> TimesFMOutput:
            if covariates is not None:
                raise ValueError("covariates are used with TimesFM 3.0 only")
            return from_25(model.forecast(horizon=h, inputs=ctx))

        return predict25

    from timesfm3 import ModelConfig, TimesFM3Evaluator

    config = ModelConfig(
        checkpoint_path=checkpoint, per_core_batch_size=cfg.batch_size, device="cpu"
    )
    levels = tuple(round(float(q), 6) for q in config.quantiles)
    if levels != DECILES:
        raise ValueError(f"TimesFM 3.0 quantiles are {levels}, expected {DECILES}")
    model30 = TimesFM3Evaluator(config)

    def predict30(
        ctx: list[np.ndarray], h: int, covariates: Covariates | None = None
    ) -> TimesFMOutput:
        if covariates is None:
            outputs = model30.predict_batch(ctx, horizon=h, return_quantiles=True, univariate=True)
        else:
            outputs = model30.predict_batch(
                ctx,
                horizon=h,
                past_only_covariates=covariates.past_only,
                past_future_covariates=covariates.past_future,
                return_quantiles=True,
                univariate=cfg.covariate_univariate,
            )
        return from_30(list(outputs))  # a generator: nothing runs until it is consumed

    return predict30
