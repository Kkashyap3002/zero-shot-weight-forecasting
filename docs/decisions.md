# Decision log

Short entries: what we decided, why, and what would make us revisit it.
This is useful in interviews, where "why X over Y?" is the usual follow-up question.

## Phase 0: Setup (2026-12-03)

**D-001: `uv` + `pyproject.toml` + `uv.lock` for environments.**
Ranges in `pyproject.toml`, exact pins in the lockfile, `uv sync --locked` in CI. It's faster than
pip-tools and works cross-platform. *Revisit if:* a library ships only conda builds.

**D-002: Python 3.11, capped `<3.13`.**
TimesFM's PyTorch build needs ≥3.11. The cap avoids resolution failures with numba-based libraries
(statsforecast). *Revisit in Phase 5* once statsforecast's current Python support is checked.

**D-003: MLflow with a local SQLite backend, not the `./mlruns` file store.**
The build spec said a file store was fine, but MLflow's current docs say SQLite became the default in
3.7, and the file store is in maintenance mode: 3.13+ raises unless `MLFLOW_ALLOW_FILE_STORE=true`.
SQLite is still a single local file with no server.

**D-004: `src/forecast_lab/` package instead of top-level `src/data`, `src/features`, ...**
Top-level packages named `data` or `features` collide with other installed packages and with
each other's imports. A single named package (`from forecast_lab.features import ...`) avoids
that and installs cleanly with `pip install -e .`.

**D-005: Model libraries added per phase, not up front.**
lightgbm, statsforecast, torch, timesfm and optuna are installed in the phase that uses them, after
checking their current docs (working agreement #6). This keeps Phase 0's environment light, and
each dependency gets added with a reason.

**D-006: Stage `make` targets fail until implemented.**
A stub that exits 0 could make an unbuilt pipeline look like it ran. Note that `make clean` means
*data cleaning* (per the spec), and cache cleanup is `make clean-cache`.

## Phase 1: Problem framing and data (2026-12-03)

**D-007: Forecasting task = 28 days ahead, daily, per store-item.**
The business decision: how many units of each item each store should stock for the next four weeks
(replenishment and safety stock). Daily frequency gives a 7-day season. Under- and over-forecasting
cost different amounts, which is why Phase 9 adds intervals rather than point forecasts alone.

**D-008: Use `sales_train_evaluation.csv` (d_1..d_1941), not `_validation`.**
It contains the 28-day validation window, so our rolling backtest folds can use the latest data
instead of leaving it unused. The competition's hidden final 28 days are not in any file we have.

**D-009: UCI electricity as the debug dataset.**
370 series, long history, a clear weekly cycle once aggregated to daily, and CC BY 4.0. After daily
aggregation it has the same shape of problem as M5 (horizon 28, season 7) but runs in seconds.

**D-010: Checksums are trust-on-first-use, manifests committed.**
I could not fetch the files in the build environment (network allowlist), so no real SHA-256 is
recorded in the repo yet. The first `make data` on your machine writes the manifests; committing them
pins your raw data from then on. Dataset facts (row counts, dates) come from `make data-card`, not
from memory or papers.

**D-011: M5 license left open on purpose.**
UCI states CC BY 4.0. For M5 only a third-party Zenodo mirror states a license, and the official
Kaggle rules page could not be read. Record the real terms in `data/README.md` before publishing.

**D-012: Kaggle CLI is an optional dependency group (`data`).**
Only the download step needs it, and `make data` uses `uv run --group data`. Competition name is
passed positionally (`kaggle competitions download m5-forecasting-accuracy -p ... --unzip`), as in
the current Kaggle CLI docs.
