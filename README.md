# Foundation Model vs Gradient Boosting: Probabilistic Demand Forecasting

> **Central question:** Does a zero-shot time series foundation model (Google TimesFM) actually beat a
> well-tuned LightGBM global model, on which kinds of series, and how well calibrated are the
> uncertainty intervals?

Status: 🚧 **Phases 0-9 complete (validation windows only; the test window stays locked until Phase 10). Point accuracy, M5 WRMSSE: tuned LightGBM 0.7201, closed-form linear 0.8189, best baseline 0.8347, DLinear 0.8427, zero-shot TimesFM 2.5/3.0 0.8938/0.8940 (best of all at item x store, weakest at aggregated levels); covariates did not help TimesFM (0.9073). Uncertainty, item x store WSPL with conformal quantiles: TimesFM 0.2509 (best), tuned LightGBM 0.2656.** Results, figures and findings will appear here only
after they've been produced by logged MLflow runs.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Repo, pinned env, lint/test, CI, MLflow tracking | ✅ |
| 1 | Problem framing, M5 + debug dataset download | ✅ |
| 2 | Wide→long, validation, intermittency stats | ✅ |
| 3 | EDA → modelling decisions | ✅ (5% sample) |
| 4 | Rolling-origin backtest + metrics (before any model) | ✅ |
| 5 | Baselines: naive, seasonal naive/mean, MA, SES, Croston-SBA, TSB, empirical quantiles (ETS/Theta/yearly still open) | ✅ |
| 6 | LightGBM global model: 6a untuned (direct, Tweedie), 6b Optuna tuning + error by forecast week | ✅ |
| 7 | 7a closed-form linear model (DLinear's best case under squared error), 7b DLinear in PyTorch | ✅ |
| 8 | TimesFM 2.5 and 3.0 zero-shot: 8a CPU probe, 8b backtest, 8c 3.0 with covariates | ✅ |
| 9 | Conformal quantiles for every model (split conformal + CQR, scaled and grouped by horizon) | ✅ |
| 10 | Comparison, significance tests, ablations, business translation: 10a frozen plan ✅, test run ✅, final report (code ready) | 🔶 |
| 11 | Orchestration, Docker, drift monitoring | |
| 12 | Tests, docs, reproducibility check | |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make`.
On Windows, use **WSL2** (recommended) or Git Bash with `make` installed.
LightGBM needs the OpenMP runtime: on Ubuntu/WSL run `apt-get install -y libgomp1` once.

```bash
uv python install 3.11       # uv reads .python-version
make lock                    # first time only: resolve exact versions -> uv.lock (commit it)
make setup                   # create .venv from uv.lock + install pre-commit hooks
make check                   # ruff lint + format check + pytest (same as CI)
make mlflow-check            # log a smoke run to the local MLflow store
make mlflow-ui               # browse runs at http://127.0.0.1:5000
```

Data (Phase 1): follow **`data/README.md`** (Kaggle token setup for WSL2), then `make data`, `make data-card`.

Prepare and explore (Phases 2-3):

```bash
make prepare              # validated Parquet for M5 (5% subset) + electricity -> data/processed/
make eda                  # reports/eda_m5_<subset>.md + figures
make prepare SUBSET=full  # all 30,490 M5 series, when you're ready
```

Backtest models on the validation windows (Phases 5-9, results logged to MLflow):

```bash
make backtest-plan       # show the windows
make baselines           # 8 baselines
make lightgbm            # global LightGBM, untuned
make horizon             # error by forecast week, from the saved forecasts
make tune                # Optuna search (resumable), then the tuned run
make linear              # closed-form linear model: grid on val_3+val_2, then all windows
make dlinear             # DLinear trained with Adam (PyTorch CPU build)
make probe-timesfm       # load TimesFM 2.5 / 3.0 on CPU and time 24 series (downloads weights)
make timesfm MODEL=3.0   # TimesFM zero-shot backtest (MODEL=3.0 or 2.5; hours on CPU, resumable)
make probe-timesfm-cov   # does TimesFM 3.0 use the covariates? 4 variants on 24 series
make timesfm-cov         # TimesFM 3.0 with SNAP, event and price covariates (M5)
make scoreboard          # rescore every saved forecast with the same scales and weights
make conformal           # conformal quantiles, WSPL and interval coverage for every model
make ensemble            # the pre-declared LightGBM + TimesFM average, checked on validation
make final-run           # score every frozen model ONCE on the locked test window (guarded)
make final               # final comparison: bootstrap, conformal on test, business table
```

`make help` lists every target. Pipeline stage targets that aren't built yet (`features`, `train`, `evaluate`, `report`) exit
with an error until their phase is built.

<details><summary>Without uv (plain pip)</summary>

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e . && pip install "ruff==0.16.9" pytest pytest-cov pre-commit
make check RUN=
```
This works, but it isn't locked. Use uv for reproducible runs.
</details>

## Reproducibility conventions

- **Environment:** `pyproject.toml` declares accepted version ranges; `uv.lock` pins exact versions.
  CI installs with `uv sync --locked`, so it fails if the lockfile is stale.
- **Config-driven:** every stage reads YAML from `configs/`. Configs are validated with pydantic
  (unknown keys are errors) and hashed.
- **Provenance:** every MLflow run is tagged with `git_commit`, `git_dirty`, `config_hash` and
  `dataset_version`, and stores its full config as an artifact.
- **Seeds:** one `seed` in `configs/base.yaml`; code takes explicit `numpy.random.Generator`s.
- **Tracking backend:** local SQLite (`mlflow.db`) with artifacts in `mlartifacts/`.

## Repository layout

```
configs/            YAML configs: base, data, features, models, backtest, conformal
data/               raw/ interim/ processed/  (git-ignored; see data/README.md)
docs/decisions.md   running log of design decisions and why
notebooks/          EDA only
src/forecast_lab/   data, features, validation, models, uncertainty, pipeline, monitoring
tests/              pytest suite
docker/             pipeline image (Phase 11)
reports/            figures, results tables, analysis write-up
```

## License

Code: MIT. Dataset and model-weight licenses will be recorded in `data/README.md` and
`docs/decisions.md` as each one is added.
