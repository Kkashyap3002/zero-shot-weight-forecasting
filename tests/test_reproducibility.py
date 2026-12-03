import random

import numpy as np

from forecast_lab.reproducibility import make_rng, set_global_seed


def test_make_rng_is_deterministic():
    assert np.array_equal(make_rng(7).normal(size=5), make_rng(7).normal(size=5))


def test_different_seeds_differ():
    assert not np.array_equal(make_rng(1).normal(size=5), make_rng(2).normal(size=5))


def test_set_global_seed_repeats_python_and_numpy():
    set_global_seed(123)
    first = (random.random(), np.random.rand())  # noqa: NPY002
    set_global_seed(123)
    second = (random.random(), np.random.rand())  # noqa: NPY002
    assert first == second
