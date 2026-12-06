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
from pydantic import BaseModel, ConfigDict, Field, model_validator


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


class LightGBMConfig(_StrictModel):
    """Fixed starting parameters for the global LightGBM model (Phase 6a, untuned).

    Names follow LightGBM's own parameter names (checked against the 4.7.0 docs). Tuning
    with Optuna comes in step 6b and will write its result here.
    """

    objective: Literal["tweedie", "poisson", "regression"] = "tweedie"
    tweedie_variance_power: float = Field(default=1.2, ge=1.0, lt=2.0)  # 1 = Poisson, 2 = Gamma
    num_boost_round: int = Field(default=400, gt=0)
    learning_rate: float = Field(default=0.05, gt=0)
    num_leaves: int = Field(default=63, gt=1)
    min_data_in_leaf: int = Field(default=100, ge=1)
    feature_fraction: float = Field(default=0.8, gt=0, le=1)
    bagging_fraction: float = Field(default=0.8, gt=0, le=1)
    bagging_freq: int = Field(default=1, ge=0)
    lambda_l2: float = Field(default=1.0, ge=0)
    max_bin: int = Field(default=255, gt=1)
    seed: int = Field(default=42, ge=0)
    num_threads: int = Field(default=0, ge=0)  # 0 = LightGBM's default (all cores)

    def params(self) -> dict[str, Any]:
        """The parameter dict passed to ``lightgbm.train`` (rounds are passed separately)."""
        params: dict[str, Any] = {
            "objective": self.objective,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l2": self.lambda_l2,
            "max_bin": self.max_bin,
            "seed": self.seed,
            "num_threads": self.num_threads,
            "deterministic": True,  # same data + same params -> same model
            "force_row_wise": True,  # needed for deterministic=True on CPU
            "verbosity": -1,
        }
        if self.objective == "tweedie":
            params["tweedie_variance_power"] = self.tweedie_variance_power
        return params


class TuningConfig(_StrictModel):
    """Optuna search for LightGBM (Phase 6b).

    Trials are scored on ``tune_windows`` only. Every other validation window is a held-out
    check: if the tuned model doesn't also beat the untuned one there, the tuning fitted noise.
    The test window is never used.
    """

    n_trials: int = Field(default=20, gt=0)  # total, including trial 0 = the untuned settings
    tune_windows: tuple[str, ...] = ("val_3", "val_2")
    seed: int = Field(default=42, ge=0)
    n_startup_trials: int = Field(default=6, ge=1)  # random trials before TPE takes over
    prune_after_trials: int = Field(default=5, ge=0)  # MedianPruner startup trials
    storage: str = "sqlite:///optuna.db"  # resumable: rerunning continues the same study


class LinearConfig(_StrictModel):
    """Closed-form global linear model, DLinear's best case under squared error (Phase 7a).

    Every combination of ``lookbacks`` x ``weightings`` x ``alphas`` is scored on
    ``tune_windows``; the best one is then run on all validation windows. The other
    validation windows are the held-out check, as in the LightGBM tuning (D-039).
    """

    lookbacks: tuple[int, ...] = (56, 112, 224, 364)  # input days L; multiples of 7
    alphas: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0)  # ridge strength on the scaled scale
    weightings: tuple[Literal["none", "level"], ...] = ("none", "level")
    tune_windows: tuple[str, ...] = ("val_3", "val_2")
    train_days: int = Field(default=730, gt=0)  # target days used for training, as LightGBM
    min_live_days: int = Field(default=28, gt=0)  # live input days a training window needs
    chunk_rows: int = Field(default=20_000, gt=0)  # windows per chunk (memory bound)

    @model_validator(mode="after")
    def _check(self) -> LinearConfig:
        if not self.lookbacks or min(self.lookbacks) < 1:
            raise ValueError("lookbacks must be positive days")
        if not self.alphas or min(self.alphas) <= 0:
            raise ValueError("alphas must be positive")
        if not self.weightings:
            raise ValueError("weightings must not be empty")
        if self.min_live_days > min(self.lookbacks):
            raise ValueError("min_live_days is longer than the shortest lookback")
        return self


class DLinearConfig(_StrictModel):
    """DLinear trained by gradient descent in PyTorch (Phase 7b).

    Inputs, scaling and weighting match the closed-form ``linear_ridge`` of step 7a, so the
    two differ only in how the weights are found. Nothing here is tuned on the validation
    windows: the lookback and weighting are the ones step 7a chose, the training settings
    follow the reference implementation except for the batch size (see D-046).
    """

    lookback: dict[str, int] = Field(default_factory=lambda: {"m5": 728, "electricity": 546})
    weighting: Literal["none", "level"] = "level"
    kernel: int = Field(default=25, gt=0)  # moving-average window of the trend branch (odd)
    batch_size: int = Field(default=1024, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0)
    max_epochs: int = Field(default=10, gt=0)
    patience: int = Field(default=3, gt=0)  # stop after this many epochs without improvement
    lr_halving: bool = True  # halve the learning rate after every epoch
    refit: bool = True  # retrain on all windows for the best number of epochs
    train_days: int = Field(default=730, gt=0)
    min_live_days: int = Field(default=28, gt=0)
    seed: int = Field(default=42, ge=0)
    num_threads: int = Field(default=4, gt=0)  # physical cores (D-038)
    report_gap: bool = True  # compare the training loss with the closed-form optimum
    gap_alpha: float = Field(default=1e-5, gt=0)  # ridge strength of that optimum (D-045)
    chunk_rows: int = Field(default=20_000, gt=0)

    @model_validator(mode="after")
    def _check(self) -> DLinearConfig:
        if self.kernel % 2 == 0:
            raise ValueError("kernel must be odd")
        if not self.lookback or min(self.lookback.values()) < self.min_live_days:
            raise ValueError("every lookback must be at least min_live_days")
        return self

    def lookback_for(self, dataset: str) -> int:
        """Input days for ``dataset``.

        Raises:
            KeyError: If the dataset has no lookback.
        """
        if dataset not in self.lookback:
            raise KeyError(f"no DLinear lookback configured for {dataset!r}")
        return self.lookback[dataset]


class TimesFMConfig(_StrictModel):
    """TimesFM 2.5 and 3.0, zero-shot on CPU (Phase 8b). Fixed before any scoring (D-052)."""

    checkpoints: dict[str, str] = Field(
        default_factory=lambda: {
            "2.5": "google/timesfm-2.5-200m-pytorch",
            "3.0": "google/timesfm-3.0-pytorch",
        }
    )
    context_days: int = Field(default=1024, gt=0)  # last N days of history per series
    max_horizon: int = Field(default=256, gt=0)  # 2.5 only; the model card's value
    batch_size: int = Field(default=32, gt=0)  # the libraries' per_core_batch_size
    chunk_series: int = Field(default=64, gt=0)  # series per call, i.e. per progress line
    num_threads: int = Field(default=4, gt=0)  # physical cores (D-038)
    cache_dir: str = "data/interim/timesfm"  # finished windows; a rerun skips them
    # Phase 8c (3.0 only): `univariate` setting used when covariates are passed. The probe
    # decides it (D-054): with True, covariates might be ignored.
    covariate_univariate: bool = False

    @model_validator(mode="after")
    def _check(self) -> TimesFMConfig:
        if self.context_days % 32:
            raise ValueError("context_days must be a multiple of 32 (TimesFM patch length)")
        if not self.checkpoints:
            raise ValueError("checkpoints must not be empty")
        return self


class ConformalConfig(_StrictModel):
    """Conformal quantiles from saved validation forecasts (Phase 9, D-058).

    Every combination of scale, grouping and calibration windows is scored on the windows
    that have an earlier window to learn from (val_2 and val_1); the one with the lowest mean
    WSPL per model and base is what Phase 10 applies to the test window.
    """

    models: tuple[str, ...] = (
        "lightgbm_tuned",
        "lightgbm",
        "linear_ridge",
        "dlinear",
        "timesfm_3p0",
        "timesfm_2p5",
        "timesfm_3p0_cov",
        "seasonal_mean",
        "empirical_quantiles",
        "ens_lgbm_tfm3",
    )
    scales: tuple[Literal["none", "sqrt_mean", "mean"], ...] = ("none", "sqrt_mean", "mean")
    groupings: tuple[Literal["none", "week", "day"], ...] = ("none", "week", "day")
    # "all": every earlier window; "last": only the one just before (adapts faster)
    calibrations: tuple[Literal["all", "last"], ...] = ("all", "last")
    scale_floor: float | None = Field(default=None, gt=0)  # None: 1 / horizon

    @model_validator(mode="after")
    def _check(self) -> ConformalConfig:
        for name in ("models", "scales", "groupings", "calibrations"):
            if not getattr(self, name):
                raise ValueError(f"{name} must not be empty")
        return self


class EnsembleConfig(_StrictModel):
    """One pre-declared combination of saved point forecasts (Phase 10a, D-060).

    Fixed before it is scored: equal weights, no tuning, so the validation check cannot
    overfit. It enters the test plan only if it passes the rule in ``ensemble.passes``.
    """

    name: str = "ens_lgbm_tfm3"
    members: tuple[str, ...] = ("lightgbm_tuned", "timesfm_3p0")
    reference: str = "lightgbm_tuned"  # the model it has to beat

    @model_validator(mode="after")
    def _check(self) -> EnsembleConfig:
        if len(self.members) < 2 or len(set(self.members)) != len(self.members):
            raise ValueError("an ensemble needs at least two different members")
        if self.reference not in self.members:
            raise ValueError("reference must be one of the members")
        return self


class ProductionConfig(_StrictModel):
    """The production forecast (Phase 11, D-065): which model, how it is calibrated, checks.

    Nothing here is tuned: the model and its conformal combination are the ones the frozen
    evaluation chose (D-064), and production only retrains on all history.
    """

    model: Literal["lightgbm_tuned"] = "lightgbm_tuned"
    conformal_entry: str = "lightgbm_tuned / point"  # key in the Phase 9 report's "chosen"
    # residuals of every scored window calibrate the quantiles (more data, steadier tails)
    calibration_windows: tuple[str, ...] = ("val_3", "val_2", "val_1", "test")
    # sanity bound: forecast total over the horizon / actual total over the last horizon days
    total_ratio_bounds: tuple[float, float] = (0.5, 2.0)
    cache_dir: str = "data/interim/pipeline"
    output_dir: str = "data/outputs"

    @model_validator(mode="after")
    def _check(self) -> ProductionConfig:
        lo, hi = self.total_ratio_bounds
        if not 0 < lo < 1 < hi:
            raise ValueError("total_ratio_bounds must satisfy 0 < low < 1 < high")
        if not self.calibration_windows:
            raise ValueError("calibration_windows must not be empty")
        return self


class MonitoringConfig(_StrictModel):
    """Drift monitoring thresholds (Phase 11b, D-066). Set before any monitoring run.

    Input drift: PSI of per-series 28-day statistics against the same statistics over the
    previous ``reference_blocks`` blocks. Performance: each window against the windows before it.
    """

    psi_bins: int = Field(default=10, ge=3)
    psi_warn: float = Field(default=0.10, gt=0)  # common rule of thumb, not a statistical test
    psi_alert: float = Field(default=0.25, gt=0)
    reference_blocks: int = Field(default=13, ge=2)  # 13 x 28 days = one year
    wrmsse_tolerance: float = Field(default=0.10, gt=0)  # alert above (1 + tol) x worst earlier
    bias_share_alert: float = Field(default=0.10, gt=0)  # |bias| / mean demand
    coverage95_min: float = Field(default=0.92, gt=0, lt=0.95)
    coverage99_min: float = Field(default=0.97, gt=0, lt=0.99)

    @model_validator(mode="after")
    def _check(self) -> MonitoringConfig:
        if self.psi_warn >= self.psi_alert:
            raise ValueError("psi_warn must be below psi_alert")
        return self


class ModelsConfig(_StrictModel):
    """The ``models:`` section of ``configs/models.yaml``. Later phases add their models."""

    baselines: BaselinesConfig = BaselinesConfig()
    lightgbm: LightGBMConfig = LightGBMConfig()
    lightgbm_tuning: TuningConfig = TuningConfig()
    linear: LinearConfig = LinearConfig()
    dlinear: DLinearConfig = DLinearConfig()
    timesfm: TimesFMConfig = TimesFMConfig()
    conformal: ConformalConfig = ConformalConfig()
    ensemble: EnsembleConfig = EnsembleConfig()
    production: ProductionConfig = ProductionConfig()
    monitoring: MonitoringConfig = MonitoringConfig()


def load_models_config(path: str | Path = "configs/models.yaml") -> ModelsConfig:
    """Load and validate the ``models:`` section of the models config."""
    return ModelsConfig.model_validate(load_yaml(path).get("models", {}) or {})


# ---------------------------------------------------------------- Phase 6: features


class FeaturesConfig(_StrictModel):
    """Which features the global models see (Phase 6). Every group can be switched off.

    All features of a target day *t* come from days up to ``t - anchor_lag`` (the anchor day,
    set to the forecast horizon), so one model serves every day of the horizon without ever
    using its own earlier predictions. The group switches make later ablations a config change.
    """

    lags: tuple[int, ...] = (28, 35, 42, 49, 56, 364)  # days before the target day
    rolling_windows: tuple[int, ...] = (7, 28, 56)  # trailing windows ending on the anchor day
    level_window: int = Field(default=56, gt=0)  # window for the series level (scaled mode)
    train_days: int = Field(default=730, gt=0)  # target days per window used for training
    use_calendar: bool = True  # weekday, day of month, month, day of year
    use_snap: bool = True  # own-state SNAP flag (M5)
    use_events: bool = True  # event type and event flag (M5)
    use_price: bool = True  # price on the anchor day and relative to its recent mean (M5)
    use_yoy: bool = True  # recent level versus the same period a year earlier
    # Divide target and level-dependent features by the series' recent level. Helps when series
    # differ by orders of magnitude (electricity); off for M5 where counts are small.
    scale_by_level: dict[str, bool] = Field(
        default_factory=lambda: {"m5": False, "electricity": True}
    )

    @model_validator(mode="after")
    def _check(self) -> FeaturesConfig:
        if not self.lags or min(self.lags) < 1:
            raise ValueError("lags must be positive days")
        if not self.rolling_windows or min(self.rolling_windows) < 1:
            raise ValueError("rolling_windows must be positive days")
        return self

    def scaled(self, dataset: str) -> bool:
        """Whether ``dataset`` uses level scaling."""
        return self.scale_by_level.get(dataset, False)


def load_features_config(path: str | Path = "configs/features.yaml") -> FeaturesConfig:
    """Load and validate the ``features:`` section of the features config."""
    return FeaturesConfig.model_validate(load_yaml(path).get("features", {}) or {})
