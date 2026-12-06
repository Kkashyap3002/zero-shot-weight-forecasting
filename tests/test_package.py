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


def test_version_matches_pyproject():
    import tomllib
    from pathlib import Path

    import forecast_lab

    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert forecast_lab.__version__ == project["version"] == "1.0.0"
