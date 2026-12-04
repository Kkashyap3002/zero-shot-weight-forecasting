"""Phase 7b: DLinear in PyTorch, trained by gradient descent.

The model is the reference design: the input window is split into a trend (moving average,
ends padded by repeating the first and last value) and a remainder; each part goes through its
own ``nn.Linear(lookback, horizon)`` and the two outputs are added. One set of weights is
shared by all series (the reference's ``individual=False``).

Inputs and targets use the same scaling as the closed-form model of step 7a (each window
divided by its own mean), and the loss is the same weighted squared error. After training the
two layers are collapsed into one ``LinearModel`` (``models.linear.dlinear_as_linear``), so
forecasting, clipping and scoring share the exact code path of ``linear_ridge``.

Training:

* Adam, mini-batches drawn from every usable (series, origin) pair, learning rate halved after
  every epoch (the reference's ``type1`` schedule), at most ``max_epochs`` epochs.
* Early stopping on a holdout: the window whose 28 target days are the last 28 known days.
  Stage 1 trains on targets that end before those days and picks the best epoch.
* Refit (stage 2): retrain from the same start on every pair, targets up to the origin, for
  the chosen number of epochs, so DLinear sees the same data as ``linear_ridge``.
* Fixed seeds, ``torch.use_deterministic_algorithms(True)`` and a fixed thread count make a
  rerun on the same machine give the same model.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from forecast_lab.config import DLinearConfig
from forecast_lab.models.linear import (
    LinearModel,
    dlinear_as_linear,
    gather_windows,
    holdout_split,
    sample_index,
    scale_inputs,
)


class DLinear(nn.Module):
    """Trend + remainder decomposition, one linear layer each, outputs added."""

    def __init__(self, lookback: int, horizon: int, kernel: int = 25) -> None:
        """Build the two layers.

        Raises:
            ValueError: If ``kernel`` is even.
        """
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError(f"kernel must be a positive odd number, got {kernel}")
        self.kernel = kernel
        self.pad = (kernel - 1) // 2
        self.pool = nn.AvgPool1d(kernel_size=kernel, stride=1, padding=0)
        self.seasonal = nn.Linear(lookback, horizon)
        self.trend = nn.Linear(lookback, horizon)

    def decompose(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split ``(batch, lookback)`` inputs into ``(remainder, trend)``."""
        front = x[:, :1].expand(-1, self.pad)
        back = x[:, -1:].expand(-1, self.pad)
        padded = torch.cat([front, x, back], dim=1)
        trend = self.pool(padded.unsqueeze(1)).squeeze(1)
        return x - trend, trend

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forecast ``(batch, horizon)`` on the scaled scale."""
        remainder, trend = self.decompose(x)
        return self.seasonal(remainder) + self.trend(trend)

    def as_linear(self) -> LinearModel:
        """The same model as one ``(coef, intercept)`` pair (float64)."""
        coef, intercept = dlinear_as_linear(
            self.seasonal.weight.detach().double().numpy(),
            self.trend.weight.detach().double().numpy(),
            self.seasonal.bias.detach().double().numpy(),
            self.trend.bias.detach().double().numpy(),
            self.kernel,
        )
        return LinearModel(coef=coef, intercept=intercept)


@dataclass
class TrainingHistory:
    """What happened during training, for the report and MLflow."""

    train_loss: list[float] = field(default_factory=list)  # stage 1, mean per epoch
    holdout_loss: list[float] = field(default_factory=list)  # stage 1, after each epoch
    best_epoch: int = 0  # 1-based
    refit_loss: list[float] = field(default_factory=list)  # stage 2, mean per epoch
    n_train_pairs: int = 0
    n_holdout_pairs: int = 0
    seconds: float = 0.0


def configure_torch(cfg: DLinearConfig) -> None:
    """Seeds, deterministic kernels and thread count, set before every fit."""
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(cfg.num_threads)


def _batch(
    y: np.ndarray,
    series: np.ndarray,
    origins: np.ndarray,
    lookback: int,
    horizon: int,
    weighting: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scaled inputs, scaled targets and per-window weights as float32 tensors."""
    x, t = gather_windows(y, series, origins, lookback, horizon)
    scaled, level = scale_inputs(x)
    w = level if weighting == "level" else np.ones(len(level))
    return (
        torch.from_numpy(scaled.astype(np.float32)),
        torch.from_numpy((t / level[:, None]).astype(np.float32)),
        torch.from_numpy(w.astype(np.float32)),
    )


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Mean over windows and days of ``w * (pred - target)^2``, divided by the mean weight."""
    return (w[:, None] * (pred - target) ** 2).sum() / (w.sum() * pred.shape[1])


def _epoch(
    model: DLinear,
    optimizer: torch.optim.Optimizer,
    y: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray],
    cfg: DLinearConfig,
    lookback: int,
    horizon: int,
    rng: np.random.Generator,
) -> float:
    """One pass over the pairs in random order; returns the weighted mean training loss."""
    series, origins = pairs
    order = rng.permutation(len(series))
    model.train()
    total, weight = 0.0, 0.0
    for start in range(0, len(order), cfg.batch_size):
        idx = order[start : start + cfg.batch_size]
        x, t, w = _batch(y, series[idx], origins[idx], lookback, horizon, cfg.weighting)
        optimizer.zero_grad()
        loss = weighted_mse(model(x), t, w)
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * float(w.sum())
        weight += float(w.sum())
    return total / weight


@torch.no_grad()
def evaluate(
    model: DLinear,
    y: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray],
    cfg: DLinearConfig,
    lookback: int,
    horizon: int,
) -> float:
    """Weighted mean squared error on the scaled scale for the given pairs."""
    model.eval()
    series, origins = pairs
    total, weight = 0.0, 0.0
    for start in range(0, len(series), cfg.batch_size * 4):
        sl = slice(start, start + cfg.batch_size * 4)
        x, t, w = _batch(y, series[sl], origins[sl], lookback, horizon, cfg.weighting)
        total += float(weighted_mse(model(x), t, w)) * float(w.sum())
        weight += float(w.sum())
    return total / weight


def _run(
    y: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray],
    cfg: DLinearConfig,
    lookback: int,
    horizon: int,
    epochs: int,
    on_epoch: Callable[[int, DLinear, float], bool] | None = None,
) -> DLinear:
    """Train a fresh model for up to ``epochs`` epochs; ``on_epoch`` may stop early."""
    configure_torch(cfg)
    rng = np.random.default_rng(cfg.seed)
    model = DLinear(lookback, horizon, cfg.kernel)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    for epoch in range(1, epochs + 1):
        loss = _epoch(model, optimizer, y, pairs, cfg, lookback, horizon, rng)
        if on_epoch is not None and on_epoch(epoch, model, loss):
            break
        if cfg.lr_halving:
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
    return model


def train_dlinear(
    y: np.ndarray,
    origin: int,
    horizon: int,
    lookback: int,
    cfg: DLinearConfig,
    log: Callable[[str], None] | None = None,
) -> tuple[DLinear, TrainingHistory]:
    """Train DLinear on one window's history (targets up to ``origin`` only).

    Args:
        y: ``(n, days)`` panel; NaN = not live. Columns after ``origin`` are never read.
        origin: Column of the last known day.
        horizon: Forecast days.
        lookback: Input days.
        cfg: Training settings.
        log: Optional printer for progress lines.

    Returns:
        The trained model (refitted on all pairs if ``cfg.refit``) and its history.

    Raises:
        ValueError: If there is not enough history for a holdout and training pairs.
    """
    started = time.perf_counter()
    y = y[:, : origin + 1]  # nothing after the origin, by construction
    stage1, holdout, full = holdout_split(origin, lookback, horizon, cfg.train_days)
    train_pairs = sample_index(y, stage1, lookback, horizon, cfg.min_live_days)
    hold_pairs = sample_index(y, holdout, lookback, horizon, cfg.min_live_days)
    if len(train_pairs[0]) == 0 or len(hold_pairs[0]) == 0:
        raise ValueError("no usable training or holdout windows")
    history = TrainingHistory(n_train_pairs=len(train_pairs[0]), n_holdout_pairs=len(hold_pairs[0]))
    best = {"loss": np.inf, "epoch": 0, "state": None}

    def track(epoch: int, model: DLinear, loss: float) -> bool:
        hold = evaluate(model, y, hold_pairs, cfg, lookback, horizon)
        history.train_loss.append(loss)
        history.holdout_loss.append(hold)
        if hold < best["loss"]:
            best.update(
                loss=hold,
                epoch=epoch,
                state={k: v.clone() for k, v in model.state_dict().items()},
            )
        if log:
            log(f"  epoch {epoch}: train {loss:.5f}, holdout {hold:.5f}")
        return epoch - int(best["epoch"]) >= cfg.patience

    model = _run(y, train_pairs, cfg, lookback, horizon, cfg.max_epochs, track)
    history.best_epoch = int(best["epoch"])
    if cfg.refit:
        all_pairs = sample_index(y, full, lookback, horizon, cfg.min_live_days)
        refit_losses: list[float] = []

        def record(epoch: int, _: DLinear, loss: float) -> bool:
            refit_losses.append(loss)
            if log:
                log(f"  refit epoch {epoch}: train {loss:.5f}")
            return False

        model = _run(y, all_pairs, cfg, lookback, horizon, history.best_epoch, record)
        history.refit_loss = refit_losses
        history.n_train_pairs = len(all_pairs[0])
    else:
        model.load_state_dict(best["state"])
    history.seconds = time.perf_counter() - started
    return model, history
