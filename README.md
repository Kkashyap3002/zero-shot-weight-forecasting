# Foundation Model vs Gradient Boosting: Probabilistic Demand Forecasting

> **Central question:** Does a zero-shot time series foundation model (Google TimesFM) actually beat a
> well-tuned LightGBM global model, on which kinds of series, and how well calibrated are the
> uncertainty intervals?

Status: 🚧 **Phases 0-10 complete; 11 (pipeline, Docker, drift) and 12 (packaging, docs) to
go.** Every number below comes from a logged run; the test window was scored once, under a
plan frozen before any test run (`docs/test_plan.md`).

## Results (M5, 1,520-series sample, locked test window 2016-04-25 to 2016-05-22)

**Answer: it depends on the level.** Tuned LightGBM is clearly better across the hierarchy;
zero-shot TimesFM 3.0 is better for item-level probabilistic forecasts.

| Comparison (TimesFM 3.0 vs tuned LightGBM) | TimesFM 3.0 | LightGBM | 95% bootstrap interval of the gap | Window wins | Verdict (plan rule) |
|---|---|---|---|---|---|
| WRMSSE, all 12 levels | 0.8468 | **0.6869** | +0.083 to +0.160 | LightGBM 4 of 4 | LightGBM better |
| WSPL, item x store (conformal quantiles) | **0.2440** | 0.2551 | -0.016 to -0.007 | TimesFM 3 of 3 | TimesFM 3.0 better |
| RMSSE, item x store | **0.8222** | 0.8360 | -0.025 to -0.003 | | reported only |

| Test WRMSSE | | Test WRMSSE | |
|---|---|---|---|
| tuned LightGBM | **0.6869** | TimesFM 2.5 (no claims: likely saw M5) | 0.8426 |
| LightGBM, untuned | 0.6870 | TimesFM 3.0 zero-shot | 0.8468 |
| closed-form linear (ridge) | 0.7714 | seasonal naive | 0.9461 |
| DLinear | 0.7728 | naive | 1.5854 |
| seasonal mean (best baseline) | 0.8238 | | |

- TimesFM 3.0 beats LightGBM from the item x state level down, and loses from store x
  department up (total level 0.900 against 0.499). It under-forecasts more (bias -0.119 against
  -0.062).
- Used as stock levels, TimesFM 3.0's conformalized 97.5% quantiles hold about 13% less excess
  inventory than LightGBM's (\$554k against \$636k over the sample and window) at the same
  stockout rate (2.5% against 2.4%); at 99.5%, about 23% less (\$1.16M against \$1.50M).
- Hyperparameter tuning gained 0.012 WRMSSE on validation and nothing on test (0.6869 against
  0.6870).
- Covariates (SNAP, events, price) made TimesFM 3.0 worse on validation (0.9073 against 0.8940),
  and an equal-weight LightGBM + TimesFM average failed its pre-declared rule; neither was run
  on test.
- Full tables: `reports/final_m5_sample5pct-seed42.md`; reasoning: `docs/decisions.md` (D-064).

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
| 10 | Comparison, significance tests, ablations, business translation | ✅ |
| 11 | Orchestration, Docker, drift monitoring: 11a forecast ✅, 11b monitoring ✅, 11c Docker (code ready) | 🔶 |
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
make forecast            # production forecast: next 28 days with conformal quantiles
make monitor             # drift monitoring: input-drift PSI + replay of the scored windows
make docker-build        # the pipeline image (see docker/README.md); docker-forecast, docker-test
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
