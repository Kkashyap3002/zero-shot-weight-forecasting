"""Seeding helpers.

Prefer passing explicit ``np.random.Generator`` objects (from :func:`make_rng`)
into functions rather than relying on global state. ``set_global_seed`` exists
for third-party code that reads the global RNGs (e.g. some torch internals).
"""

from __future__ import annotations

import importlib.util
import os
import random

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    """Return a NumPy Generator; pass this around instead of using global state."""
    return np.random.default_rng(seed)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy's legacy global RNG and torch (if installed).

    Note:
        ``PYTHONHASHSEED`` only affects *child* processes started after this call;
        the current interpreter's hash seed is fixed at startup.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - deliberately seeding legacy global state
    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
