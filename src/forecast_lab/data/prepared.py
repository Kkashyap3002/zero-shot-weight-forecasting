"""Read the data written by ``make prepare`` (Phase 2) back in, one place for every stage."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from forecast_lab.config import DataConfig


def prepared_dir(processed_dir: str | Path, dataset: str, data_cfg: DataConfig) -> Path:
    """Folder of a prepared dataset: ``m5/<subset tag>`` or ``electricity/daily``.

    Raises:
        SystemExit: If the folder does not exist yet.
    """
    tag = data_cfg.subset.tag if dataset == "m5" else "daily"
    folder = Path(processed_dir) / dataset / tag
    if not folder.is_dir():
        raise SystemExit(f"{folder} not found: run `make prepare` first")
    return folder


def load_sales(folder: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Long sales table (``unique_id, ds, y`` + extras) from a prepared folder."""
    source = folder / "sales" if (folder / "sales").is_dir() else folder / "sales.parquet"
    return pd.read_parquet(source, columns=columns)


def load_series(folder: Path) -> pd.DataFrame:
    """One row per series: hierarchy, launch date and demand class."""
    return pd.read_parquet(folder / "series.parquet")


def dataset_version(folder: Path) -> str:
    """The raw-data version id that ``make prepare`` recorded for this folder."""
    report = folder / "prepare_report.json"
    if not report.is_file():
        return "unknown"
    return str(json.loads(report.read_text(encoding="utf-8")).get("dataset_version", "unknown"))


def load_calendar(folder: Path) -> pd.DataFrame | None:
    """The prepared M5 calendar (events, SNAP), or ``None`` for datasets without one."""
    path = folder / "calendar.parquet"
    return pd.read_parquet(path) if path.is_file() else None
