"""Config loading, validation and hashing.

Every run is driven by YAML. We validate the YAML with pydantic (so a typo fails
loudly instead of silently using a default) and compute a stable hash that gets
logged to MLflow. Two runs with the same hash used the same settings.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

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


class M5Config(_StrictModel):
    """Where M5 comes from and which files we require."""

    kaggle_competition: str = "m5-forecasting-accuracy"
    raw_subdir: str = "m5"
    sales_file: str = "sales_train_evaluation.csv"
    calendar_file: str = "calendar.csv"
    prices_file: str = "sell_prices.csv"

    @property
    def required_files(self) -> tuple[str, ...]:
        """File names that must exist in the raw M5 folder."""
        return (self.calendar_file, self.sales_file, self.prices_file)


class ElectricityConfig(_StrictModel):
    """UCI ElectricityLoadDiagrams20112014, our fast debug dataset."""

    url: str = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
    raw_subdir: str = "electricity"
    zip_name: str = "electricityloaddiagrams20112014.zip"
    data_file: str = "LD2011_2014.txt"


class ForecastTaskConfig(_StrictModel):
    """The forecasting problem itself: horizon, frequency and the decision it supports."""

    horizon: int = Field(default=28, gt=0)
    frequency: str = "D"
    season_length: int = Field(default=7, gt=0)
    decision: str = "Per store-item stock to order over the next horizon days."


class SubsetConfig(_StrictModel):
    """Which M5 series to prepare (Phase 2).

    ``sample`` takes the same fraction from every store x category cell, so the subset
    keeps the mix of stores, states and categories. ``stores`` keeps whole stores.
    ``full`` keeps all 30,490 series.
    """

    mode: Literal["sample", "stores", "full"] = "sample"
    sample_frac: float = Field(default=0.05, gt=0, le=1)
    stores: tuple[str, ...] = ("CA_1",)
    seed: int = Field(default=42, ge=0)

    @property
    def tag(self) -> str:
        """Short, filesystem-safe name used in output paths and MLflow tags."""
        if self.mode == "full":
            return "full"
        if self.mode == "stores":
            return "stores-" + "-".join(self.stores)
        return f"sample{round(self.sample_frac * 100, 2):g}pct-seed{self.seed}"


class IntermittencyConfig(_StrictModel):
    """Syntetos-Boylan demand classes (Syntetos, Boylan & Croston, 2005).

    ADI = average interval between non-zero demands; CV2 = squared coefficient of
    variation of the non-zero demand sizes. The cut-offs are the published ones.
    """

    adi_cutoff: float = Field(default=1.32, gt=0)
    cv2_cutoff: float = Field(default=0.49, gt=0)


class DataConfig(_StrictModel):
    """The ``data:`` section of ``configs/data.yaml``."""

    m5: M5Config = M5Config()
    electricity: ElectricityConfig = ElectricityConfig()
    task: ForecastTaskConfig = ForecastTaskConfig()
    subset: SubsetConfig = SubsetConfig()
    intermittency: IntermittencyConfig = IntermittencyConfig()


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


def load_data_config(path: str | Path = "configs/data.yaml") -> DataConfig:
    """Load and validate the ``data:`` section of the data config."""
    return DataConfig.model_validate(load_yaml(path).get("data", {}))


# ---------------------------------------------------------------- Phase 4: backtest

M5_LEVELS: tuple[tuple[str, ...], ...] = (
    (),  # 1 total
    ("state_id",),
    ("store_id",),
    ("cat_id",),
    ("dept_id",),
    ("state_id", "cat_id"),
    ("state_id", "dept_id"),
    ("store_id", "cat_id"),
    ("store_id", "dept_id"),
    ("item_id",),
    ("item_id", "state_id"),
    ("unique_id",),  # 12 item x store
)
M5_QUANTILES: tuple[float, ...] = (0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995)


class BacktestConfig(_StrictModel):
    """How forecasts are scored (Phase 4). Fixed before any model is built.

    Windows are counted back from the last date. The newest window is the locked
    **test** window, used once at the very end (Phase 10). The ``n_val_windows``
    before it are **validation** windows for model choice and tuning.
    """

    horizon: int = Field(default=28, gt=0)
    n_val_windows: int = Field(default=3, ge=1)
    step: int = Field(default=28, gt=0)
    # Month-days never scored, per dataset. M5 stores close on Christmas; electricity
    # clients still use power that day, so the rule is M5-only (D-026).
    exclude_mmdd: dict[str, tuple[str, ...]] = Field(default_factory=lambda: {"m5": ("12-25",)})
    quantiles: tuple[float, ...] = M5_QUANTILES
    levels: dict[str, tuple[tuple[str, ...], ...]] = Field(default_factory=dict)

    def levels_for(self, dataset: str) -> tuple[tuple[str, ...], ...]:
        """Aggregation levels for a dataset: from the config, else M5's 12 or total+bottom."""
        if dataset in self.levels:
            return self.levels[dataset]
        return M5_LEVELS if dataset == "m5" else ((), ("unique_id",))

    def exclude_for(self, dataset: str) -> tuple[str, ...]:
        """Month-days never scored for ``dataset`` (none if the dataset is not listed)."""
        return self.exclude_mmdd.get(dataset, ())


def load_backtest_config(path: str | Path = "configs/backtest.yaml") -> BacktestConfig:
    """Load and validate the ``backtest:`` section of the backtest config."""
    return BacktestConfig.model_validate(load_yaml(path).get("backtest", {}))


# ---------------------------------------------------------------- Phase 5: baselines


class BaselinesConfig(_StrictModel):
    """Settings for the simple benchmark forecasts every later model must beat (Phase 5)."""

    season_length: int = Field(default=7, gt=0)
    moving_average_window: int = Field(default=28, gt=0)
    seasonal_mean_weeks: int = Field(default=4, gt=0)
    ses_alphas: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3)
    croston_alpha: float = Field(default=0.1, gt=0, le=1)
    tsb_alpha: float = Field(default=0.1, gt=0, le=1)
    tsb_beta: float = Field(default=0.1, gt=0, le=1)
    empirical_window: int = Field(default=56, gt=0)


class ModelsConfig(_StrictModel):
    """The ``models:`` section of ``configs/models.yaml``. Later phases add their models."""

    baselines: BaselinesConfig = BaselinesConfig()


def load_models_config(path: str | Path = "configs/models.yaml") -> ModelsConfig:
    """Load and validate the ``models:`` section of the models config."""
    return ModelsConfig.model_validate(load_yaml(path).get("models", {}) or {})
