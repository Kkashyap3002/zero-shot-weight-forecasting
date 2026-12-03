"""SHA-256 manifests for raw data files.

Policy is *trust on first use*: the first successful download writes a manifest
(file name, size, SHA-256). Every later run verifies against it, so a silently
changed or truncated file is caught instead of quietly changing your results.
Manifests are small JSON files and are committed to git (``data/manifests/``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20  # 1 MiB


def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 of a file, reading it in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(root: Path, names: Iterable[str]) -> dict[str, Any]:
    """Describe ``names`` (relative to ``root``) by size and SHA-256.

    Raises:
        FileNotFoundError: If any listed file is missing.
    """
    files: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"cannot checksum missing file: {path}")
        files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return {"files": files}


def write_manifest(manifest_path: Path, root: Path, names: Iterable[str]) -> dict[str, Any]:
    """Build a manifest and save it as pretty, key-sorted JSON."""
    manifest = build_manifest(root, names)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def verify_manifest(manifest_path: Path, root: Path) -> list[str]:
    """Compare files under ``root`` with a saved manifest.

    Returns:
        A list of human-readable problems; empty means everything matches.
    """
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    problems: list[str] = []
    for name, expected in saved.items():
        path = root / name
        if not path.is_file():
            problems.append(f"{name}: missing")
        elif path.stat().st_size != expected["bytes"]:
            problems.append(f"{name}: size {path.stat().st_size} != expected {expected['bytes']}")
        elif sha256_file(path) != expected["sha256"]:
            problems.append(f"{name}: SHA-256 differs from manifest")
    return problems
