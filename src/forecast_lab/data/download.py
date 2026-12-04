"""Fetch and verify raw datasets: ``python -m forecast_lab.data.download``.

M5 needs a Kaggle account (see ``data/README.md``). The electricity debug dataset is a
plain HTTPS download from UCI. Downloaded files are untrusted input: we only extract
the one member we expect and never use ``extractall``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from forecast_lab.config import DataConfig, ElectricityConfig, M5Config, load_data_config
from forecast_lab.data.checksums import verify_manifest, write_manifest

Runner = Callable[..., subprocess.CompletedProcess[str]]

MANUAL_M5_HELP = """\
Could not get the M5 files automatically. Manual route:
  1. Log in to Kaggle, open https://www.kaggle.com/competitions/m5-forecasting-accuracy
     and click 'Join Competition' / accept the rules.
  2. Open the Data tab and download all files (or the three below).
  3. Unzip into {target}/ so these files exist:
{files}
"""


def _missing(folder: Path, names: tuple[str, ...]) -> list[str]:
    return [n for n in names if not (folder / n).is_file()]


def ensure_m5(cfg: M5Config, raw_root: Path, run: Runner = subprocess.run) -> Path:
    """Make sure the three M5 files exist under ``raw_root/<raw_subdir>``.

    Uses the Kaggle CLI (``kaggle competitions download <name> -p <dir> --unzip``) only
    when files are missing. You must have accepted the competition rules on the website
    and configured Kaggle credentials first.

    Returns:
        The folder containing the M5 files.

    Raises:
        FileNotFoundError: If files are still missing afterwards (message has manual steps).
    """
    target = raw_root / cfg.raw_subdir
    target.mkdir(parents=True, exist_ok=True)
    if not _missing(target, cfg.required_files):
        return target

    kaggle = shutil.which("kaggle")
    if kaggle is not None:
        cmd = [kaggle, "competitions", "download", cfg.kaggle_competition, "-p", str(target)]
        cmd.append("--unzip")
        result = run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            print(
                f"kaggle CLI failed (exit {result.returncode}):\n{result.stderr or result.stdout}"
            )
    else:
        print("kaggle CLI not found (run via `make data`, which installs the 'data' group).")

    still_missing = _missing(target, cfg.required_files)
    if still_missing:
        files = "\n".join(f"       {n}" for n in cfg.required_files)
        raise FileNotFoundError(
            f"missing in {target}: {still_missing}\n"
            + MANUAL_M5_HELP.format(target=target, files=files)
        )
    return target


DOWNLOAD_TIMEOUT_S = 60  # per read: a stalled connection fails instead of hanging forever
_CHUNK = 1 << 20  # 1 MiB
_PROGRESS_EVERY = 10 * _CHUNK


def _copy_with_progress(src: Any, dst: Any, total: int | None) -> int:
    """Copy a response to a file in chunks, printing progress every 10 MiB."""
    copied = next_report = 0
    while chunk := src.read(_CHUNK):
        dst.write(chunk)
        copied += len(chunk)
        if copied >= next_report:
            pct = f" ({copied / total:.0%})" if total else ""
            print(f"  {copied / _CHUNK:,.0f} MiB{pct}", flush=True)
            next_report += _PROGRESS_EVERY
    return copied


def ensure_electricity(
    cfg: ElectricityConfig,
    raw_root: Path,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Path:
    """Download the UCI zip and extract only the expected data file.

    The UCI server sometimes drops long downloads and does not support resuming. If
    that keeps happening, download the zip in a browser and run
    ``unzip -j <zip> LD2011_2014.txt -d data/raw/electricity/``; this function then
    skips the download because the file is already there.

    Returns:
        The folder containing the extracted file.

    Raises:
        FileNotFoundError: If the zip does not contain ``cfg.data_file``.
        OSError: If the download stalls for longer than ``DOWNLOAD_TIMEOUT_S`` or ends
            early (the partial ``.part`` file is removed).
    """
    target = raw_root / cfg.raw_subdir
    target.mkdir(parents=True, exist_ok=True)
    data_path = target / cfg.data_file
    if data_path.is_file():
        return target

    zip_path = target / cfg.zip_name
    part = zip_path.with_suffix(zip_path.suffix + ".part")
    print(f"Downloading {cfg.url} (~250 MB) ...", flush=True)
    try:
        with opener(cfg.url, timeout=DOWNLOAD_TIMEOUT_S) as resp, part.open("wb") as out:
            length = getattr(resp, "headers", {}).get("Content-Length")
            total = int(length) if length else None
            copied = _copy_with_progress(resp, out, total)
        if total is not None and copied != total:
            raise OSError(f"download ended early: got {copied:,} of {total:,} bytes")
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        names = {Path(n).name: n for n in zf.namelist()}
        if cfg.data_file not in names:
            raise FileNotFoundError(
                f"{cfg.data_file} not found in {zip_path.name}: {sorted(names)}"
            )
        # Write to a fixed path ourselves; never trust member paths from the archive.
        with zf.open(names[cfg.data_file]) as src, data_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    zip_path.unlink()
    return target


def register_or_verify(manifest_path: Path, folder: Path, names: tuple[str, ...]) -> str:
    """Write a manifest on first use, otherwise verify against it.

    Returns:
        ``"written"`` or ``"verified"``.

    Raises:
        RuntimeError: If any file differs from the saved manifest.
    """
    if not manifest_path.is_file():
        write_manifest(manifest_path, folder, names)
        return "written"
    problems = verify_manifest(manifest_path, folder)
    if problems:
        raise RuntimeError("checksum mismatch:\n  " + "\n  ".join(problems))
    return "verified"


def run_dataset(
    name: str, cfg: DataConfig, raw_root: Path, manifests: Path, *, verify_only: bool
) -> None:
    """Fetch (unless ``verify_only``) and checksum one dataset."""
    if name == "m5":
        if verify_only and _missing(raw_root / cfg.m5.raw_subdir, cfg.m5.required_files):
            raise FileNotFoundError("M5 files not present; run without --verify-only first")
        folder = raw_root / cfg.m5.raw_subdir if verify_only else ensure_m5(cfg.m5, raw_root)
        files: tuple[str, ...] = cfg.m5.required_files
    elif name == "electricity":
        if (
            verify_only
            and not (raw_root / cfg.electricity.raw_subdir / cfg.electricity.data_file).is_file()
        ):
            raise FileNotFoundError("electricity file not present; run without --verify-only first")
        folder = (
            raw_root / cfg.electricity.raw_subdir
            if verify_only
            else ensure_electricity(cfg.electricity, raw_root)
        )
        files = (cfg.electricity.data_file,)
    else:
        raise ValueError(f"unknown dataset: {name}")

    status = register_or_verify(manifests / f"{name}.json", folder, files)
    print(f"[{name}] files OK; manifest {status}: {manifests / f'{name}.json'}")
    if status == "written":
        print(f"[{name}] first download: commit this manifest so future runs can verify it.")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="all")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--verify-only", action="store_true", help="do not download anything")
    args = parser.parse_args(argv)

    cfg = load_data_config(args.config)
    names = ["m5", "electricity"] if args.dataset == "all" else [args.dataset]
    for name in names:
        run_dataset(
            name, cfg, Path(args.raw_dir), Path(args.manifest_dir), verify_only=args.verify_only
        )


if __name__ == "__main__":
    main()
