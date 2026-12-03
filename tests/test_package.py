import importlib

import pytest

SUBPACKAGES = [
    "data",
    "features",
    "validation",
    "models",
    "uncertainty",
    "pipeline",
    "monitoring",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_importable(name):
    importlib.import_module(f"forecast_lab.{name}")


def test_version():
    import forecast_lab

    assert forecast_lab.__version__ == "0.1.0"
