"""Config loading, validation and hashing.

Every run is driven by YAML. We validate the YAML with pydantic (so a typo fails
loudly instead of silently using a default) and compute a stable hash that gets
logged to MLflow. Two runs with the same hash used the same settings.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _StrictModel(BaseModel):
    """Base model that rejects unknown keys (catches YAML typos)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_StrictModel):
    """Filesystem locations, relative to the repo root."""

    data_raw: Path = Path("data/raw")
    data_interim: Path = Path("data/interim")
    data_processed: Path = Path("data/processed")
    reports: Path = Path("reports")


class TrackingConfig(_StrictModel):
    """MLflow tracking settings."""

    tracking_uri: str = "sqlite:///mlflow.db"
    artifact_location: Path = Path("mlartifacts")
    experiment_name: str = "forecast-lab"


class ProjectConfig(_StrictModel):
    """Top-level settings shared by every stage."""

    name: str
    seed: int = Field(ge=0)
    paths: PathsConfig = PathsConfig()
    tracking: TrackingConfig = TrackingConfig()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dict (empty file -> empty dict).

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed mapping.

    Raises:
        TypeError: If the top level of the file is not a mapping.
    """
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` without mutating either.

    Used to layer an experiment config on top of ``base.yaml``.
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def config_hash(config: dict[str, Any] | BaseModel, length: int = 12) -> str:
    """Return a short, order-independent SHA-256 hash of a config.

    Keys are sorted and values serialised canonically, so reordering the YAML
    does not change the hash but changing any value does.

    Args:
        config: Plain dict or pydantic model.
        length: Number of hex characters to keep.

    Returns:
        Hex digest prefix.
    """
    payload = config.model_dump(mode="json") if isinstance(config, BaseModel) else config
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


def load_project_config(path: str | Path = "configs/base.yaml") -> ProjectConfig:
    """Load and validate the top-level project config."""
    return ProjectConfig.model_validate(load_yaml(path))
