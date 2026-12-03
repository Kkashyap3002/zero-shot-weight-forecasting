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
