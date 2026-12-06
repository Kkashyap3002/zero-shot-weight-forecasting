"""A small stage runner: dependency order, content-hash caching, atomic outputs (Phase 11).

Each :class:`Stage` is a function that reads its upstream stages' folders and writes files into
its own. A stage's **key** is a hash of its name, its parameters, its upstream keys and the code
version, so it changes whenever anything that could change the output changes. A stage whose key
already has a finished folder is skipped; that is the whole caching rule.

* **No stale results:** with uncommitted changes there is no trustworthy code version, so nothing
  is reused (every stage reruns).
* **No half-written results:** a stage writes into a temporary folder that is renamed into place
  only after it finishes, together with a ``_stage.json`` marker; a crash leaves no marker, so the
  next run redoes the stage.

What this deliberately leaves out (scheduling, retries, a UI, distributed workers) is what tools
such as Airflow or Prefect add; each stage here is already a function with explicit inputs and
outputs, so moving it to such a tool is mostly wrapping (D-065).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MARKER = "_stage.json"


@dataclass(frozen=True)
class StageRun:
    """What a stage function receives."""

    name: str
    out_dir: Path  # write outputs here (a temporary folder until the stage finishes)
    inputs: dict[str, Path]  # upstream stage name -> its finished folder
    params: dict[str, Any]


@dataclass(frozen=True)
class Stage:
    """One step: its function, the stages it reads, and parameters that shape its output."""

    name: str
    run: Callable[[StageRun], dict[str, Any] | None]
    deps: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageResult:
    """How a stage went: its key and folder, whether it was reused, and what it reported."""

    key: str
    out_dir: Path
    cached: bool
    seconds: float
    info: dict[str, Any]


def stage_key(stage: Stage, upstream: dict[str, str], code_version: str) -> str:
    """16-hex-digit hash of everything that determines a stage's output."""
    blob = json.dumps(
        {"stage": stage.name, "params": stage.params, "upstream": upstream, "code": code_version},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def file_digest(path: Path) -> str:
    """SHA-256 of a file, for stage parameters that depend on files outside the pipeline."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Pipeline:
    """Stages run in the order given; every dependency must come earlier in the list."""

    def __init__(self, stages: list[Stage], root: Path, code_version: str | None) -> None:
        """Check the stage list.

        Args:
            stages: In execution order.
            root: Folder holding ``<stage>/<key>/`` outputs.
            code_version: Git commit of a clean tree, or ``None`` (caching off).

        Raises:
            ValueError: For duplicate names or a dependency that is not defined earlier.
        """
        seen: set[str] = set()
        for stage in stages:
            if stage.name in seen:
                raise ValueError(f"stage {stage.name!r} is defined twice")
            missing = [d for d in stage.deps if d not in seen]
            if missing:
                raise ValueError(f"stage {stage.name!r} depends on {missing}, not defined earlier")
            seen.add(stage.name)
        self.stages = stages
        self.root = root
        self.code_version = code_version

    @property
    def caching(self) -> bool:
        """Results are reused only when the code version is known (clean tree)."""
        return self.code_version is not None

    def run(
        self, force: tuple[str, ...] = (), log: Callable[[str], None] | None = print
    ) -> dict[str, StageResult]:
        """Run every stage, reusing finished ones whose key matches.

        Args:
            force: Stage names to rerun even if a finished folder exists.
            log: Progress printer, or ``None``.

        Raises:
            ValueError: For an unknown name in ``force``.
        """
        unknown = sorted(set(force) - {s.name for s in self.stages})
        if unknown:
            raise ValueError(f"unknown stages {unknown}")
        code = self.code_version or "uncommitted"
        results: dict[str, StageResult] = {}
        for stage in self.stages:
            upstream = {d: results[d].key for d in stage.deps}
            key = stage_key(stage, upstream, code)
            out = self.root / stage.name / key
            marker = out / MARKER
            if self.caching and marker.is_file() and stage.name not in force:
                info = json.loads(marker.read_text(encoding="utf-8"))
                results[stage.name] = StageResult(key, out, True, 0.0, info.get("info", {}))
                if log:
                    log(f"{stage.name}: reused {key}")
                continue
            tmp = out.with_name(out.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            started = time.perf_counter()
            info = (
                stage.run(
                    StageRun(
                        stage.name, tmp, {d: results[d].out_dir for d in stage.deps}, stage.params
                    )
                )
                or {}
            )
            seconds = time.perf_counter() - started
            (tmp / MARKER).write_text(
                json.dumps(
                    {
                        "stage": stage.name,
                        "key": key,
                        "code_version": code,
                        "upstream": upstream,
                        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                        "seconds": round(seconds, 2),
                        "info": info,
                    },
                    indent=2,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
            shutil.rmtree(out, ignore_errors=True)
            tmp.rename(out)
            results[stage.name] = StageResult(key, out, False, seconds, info)
            if log:
                log(f"{stage.name}: ran in {seconds:.1f}s ({key})")
        return results
