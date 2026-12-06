"""Phase 11c tests: the Docker files keep the properties D-067 relies on.

Docker cannot run in every test environment, so these are static checks of the files; the image
itself is exercised by ``make docker-test`` and ``make docker-forecast``.
"""

import re
from pathlib import Path

import pytest

from forecast_lab import tracking

DOCKERFILE = Path("Dockerfile").read_text(encoding="utf-8")
IGNORE = {
    line.strip()
    for line in Path(".dockerignore").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
}


def _stage(name: str) -> str:
    """The Dockerfile text of one build stage."""
    parts = re.split(r"(?m)^FROM ", DOCKERFILE)
    for part in parts:
        if re.search(rf"\bAS {name}\b", part.splitlines()[0] if part else ""):
            return part
    raise AssertionError(f"no stage {name}")


def test_image_is_built_from_the_lockfile_without_dev_tools():
    builder = _stage("builder")
    assert "uv sync --locked --no-editable --no-dev" in builder
    assert "--frozen --no-install-project" in builder  # dependency layer cached separately
    assert "UV_PYTHON_DOWNLOADS=0" in builder  # the image's Python, as pinned by the tag


def test_runtime_stage_is_small_non_root_and_records_its_commit():
    runtime = _stage("runtime")
    assert "COPY --from=builder /app/.venv /app/.venv" in runtime
    assert "COPY src" not in runtime and "COPY . ." not in runtime  # no source tree
    assert "libgomp1" in runtime  # LightGBM's OpenMP runtime
    assert re.search(r"(?m)^USER app$", runtime)
    assert "FORECAST_LAB_GIT_COMMIT=${GIT_COMMIT}" in runtime
    assert "FORECAST_LAB_GIT_DIRTY=${GIT_DIRTY}" in runtime
    assert "GIT_PYTHON_REFRESH=quiet" in runtime  # no git in the image, on purpose


def test_data_secrets_and_local_state_stay_out_of_the_build_context():
    for entry in (".git", ".venv", ".env", "data", "reports", "mlflow.db", "mlartifacts"):
        assert entry in IGNORE, entry


# ---------------------------------------------------------------- commit inside the image


def test_baked_in_commit_is_used_only_without_a_repo(tmp_path, monkeypatch):
    monkeypatch.delenv(tracking.BUILD_COMMIT_ENV, raising=False)
    monkeypatch.delenv(tracking.BUILD_DIRTY_ENV, raising=False)
    assert tracking.get_git_commit(tmp_path) == "unknown"
    assert tracking.is_git_dirty(tmp_path) is False
    monkeypatch.setenv(tracking.BUILD_COMMIT_ENV, "a" * 40)
    monkeypatch.setenv(tracking.BUILD_DIRTY_ENV, "0")
    assert tracking.get_git_commit(tmp_path) == "a" * 40
    assert tracking.is_git_dirty(tmp_path) is False
    monkeypatch.setenv(tracking.BUILD_DIRTY_ENV, "3")  # built from 3 changed files
    assert tracking.is_git_dirty(tmp_path) is True


def test_a_real_repo_wins_over_the_baked_in_commit(tmp_path, monkeypatch):
    import subprocess

    if subprocess.run(["git", "--version"], capture_output=True).returncode != 0:
        pytest.skip("git not installed")
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=tmp_path, check=True)
    monkeypatch.setenv(tracking.BUILD_COMMIT_ENV, "b" * 40)
    monkeypatch.setenv(tracking.BUILD_DIRTY_ENV, "5")
    assert tracking.get_git_commit(tmp_path) != "b" * 40
    assert tracking.is_git_dirty(tmp_path) is False
