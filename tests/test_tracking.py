import re
import subprocess

import pytest

from forecast_lab.config import TrackingConfig, config_hash
from forecast_lab.tracking import get_git_commit, is_git_dirty, provenance_tags


def _init_repo(path):
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=path, check=True)
    (path / "f.txt").write_text("x")
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=path, check=True)


def test_git_commit_unknown_outside_repo(tmp_path):
    assert get_git_commit(tmp_path) == "unknown"


def test_git_commit_and_dirty_flag(tmp_path):
    _init_repo(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{40}", get_git_commit(tmp_path))
    assert is_git_dirty(tmp_path) is False
    (tmp_path / "f.txt").write_text("changed")
    assert is_git_dirty(tmp_path) is True


def test_provenance_tags_contents(tmp_path):
    cfg = {"seed": 1}
    tags = provenance_tags(cfg, dataset_version="m5-v1", cwd=tmp_path)
    assert tags == {
        "git_commit": "unknown",
        "git_dirty": "false",
        "config_hash": config_hash(cfg),
        "dataset_version": "m5-v1",
    }


@pytest.mark.integration
def test_tracked_run_logs_to_sqlite(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from forecast_lab.tracking import tracked_run

    monkeypatch.chdir(tmp_path)
    tracking = TrackingConfig(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_location=tmp_path / "artifacts",
        experiment_name="test-exp",
    )
    cfg = {"seed": 3}
    with tracked_run("unit", tracking, cfg, dataset_version="toy") as run:
        mlflow.log_metric("mae", 1.5)

    stored = mlflow.get_run(run.info.run_id)
    assert stored.data.metrics["mae"] == 1.5
    assert stored.data.tags["config_hash"] == config_hash(cfg)
    assert stored.data.tags["dataset_version"] == "toy"
