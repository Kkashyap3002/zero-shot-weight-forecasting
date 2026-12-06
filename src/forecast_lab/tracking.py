"""MLflow tracking helpers.

Every run carries three provenance tags so any reported number can be traced:
``git_commit`` (code), ``config_hash`` (settings) and ``dataset_version`` (data).

Backend: local SQLite (``sqlite:///mlflow.db``). MLflow 3.7 made SQLite the default
and the old ``./mlruns`` file store is deprecated (3.13+ raises unless
``MLFLOW_ALLOW_FILE_STORE=true``), so we do not use it.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forecast_lab.config import TrackingConfig, config_hash

if TYPE_CHECKING:
    import mlflow


def _git(*args: str, cwd: str | Path | None = None) -> str | None:
    """Run a git command and return stripped stdout, or None if it fails."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip()


# A Docker image has no .git folder; `make docker-build` bakes the commit in (D-067).
BUILD_COMMIT_ENV = "FORECAST_LAB_GIT_COMMIT"
BUILD_DIRTY_ENV = "FORECAST_LAB_GIT_DIRTY"


def get_git_commit(cwd: str | Path | None = None) -> str:
    """Current commit SHA; without a repo, the commit baked into the image; else ``"unknown"``."""
    return _git("rev-parse", "HEAD", cwd=cwd) or os.environ.get(BUILD_COMMIT_ENV) or "unknown"


def is_git_dirty(cwd: str | Path | None = None) -> bool:
    """True if tracked files have uncommitted changes (results may not be reproducible).

    Without a repo, the image's build-time flag decides: anything but ``"0"`` means the image
    was built from uncommitted changes.
    """
    status = _git("status", "--porcelain", "--untracked-files=no", cwd=cwd)
    if status is None and BUILD_DIRTY_ENV in os.environ:
        return os.environ[BUILD_DIRTY_ENV].strip() != "0"
    return bool(status)


def provenance_tags(
    config: dict[str, Any], dataset_version: str, cwd: str | Path | None = None
) -> dict[str, str]:
    """Build the provenance tags attached to every MLflow run."""
    return {
        "git_commit": get_git_commit(cwd),
        "git_dirty": str(is_git_dirty(cwd)).lower(),
        "config_hash": config_hash(config),
        "dataset_version": dataset_version,
    }


def configure_mlflow(tracking: TrackingConfig) -> str:
    """Point MLflow at our backend and ensure the experiment exists.

    Returns:
        The experiment id.
    """
    import mlflow

    mlflow.set_tracking_uri(tracking.tracking_uri)
    existing = mlflow.get_experiment_by_name(tracking.experiment_name)
    if existing is not None:
        exp_id = existing.experiment_id
    else:
        artifact_uri = Path(tracking.artifact_location).resolve().as_uri()
        exp_id = mlflow.create_experiment(tracking.experiment_name, artifact_location=artifact_uri)
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


@contextmanager
def tracked_run(
    run_name: str,
    tracking: TrackingConfig,
    config: dict[str, Any],
    dataset_version: str,
    extra_tags: dict[str, str] | None = None,
) -> Iterator[mlflow.ActiveRun]:
    """Start an MLflow run with provenance tags and the full config logged.

    Example:
        >>> with tracked_run("seasonal_naive", cfg.tracking, raw_cfg, "m5-v1") as run:
        ...     mlflow.log_metric("mase", 0.91)
    """
    import mlflow

    configure_mlflow(tracking)
    tags = provenance_tags(config, dataset_version) | (extra_tags or {})
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        mlflow.log_dict(config, "config.json")
        yield run
