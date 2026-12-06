# Foundation Model vs Gradient Boosting: Probabilistic Demand Forecasting

![CI](https://github.com/Kkashyap3002/zero-shot-weight-forecasting/actions/workflows/ci.yml/badge.svg)

> **Question:** does a zero-shot time series foundation model (Google TimesFM) beat a tuned
> LightGBM global model on retail demand, on which kinds of series, and how well calibrated are
> the uncertainty intervals?

**Version 1.0.0, complete.** Every number below comes from a logged run. The test window was
scored once, under a plan frozen before any test run (`docs/test_plan.md`). Design decisions
and their reasons: `docs/decisions.md` (D-001 to D-068). Production model: `docs/model_card.md`.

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

- TimesFM 3.0 beats LightGBM from the item x state level down and loses from store x department
  up (total level 0.900 against 0.499). It under-forecasts more (bias -0.119 against -0.062).
- Used as stock levels, TimesFM 3.0's conformalized 97.5% quantiles hold about 13% less excess
  inventory than LightGBM's (\$554k against \$636k over the sample and window) at the same
  stockout rate (2.5% against 2.4%); at 99.5%, about 23% less (\$1.16M against \$1.50M).
- Conformal intervals hit their nominal coverage on test: 95.8% for the 95% interval and 99.2%
  for the 99% interval (tuned LightGBM).
- Hyperparameter tuning gained 0.012 WRMSSE on validation and nothing on test (0.6869 against
  0.6870).
- Tried and reported, not adopted: covariates (SNAP, events, price) made TimesFM 3.0 worse
  (0.9073 against 0.8940 on validation), and an equal-weight LightGBM + TimesFM average failed
  its pre-declared rule.
- The bootstrap interval for WRMSSE is conservative: resampling series breaks part of the error
  cancellation that LightGBM's aggregate accuracy relies on (D-064).

## How it works

```mermaid
flowchart LR
    subgraph Evaluation
        A[M5 raw data] --> B[prepare: validated<br/>long table, 5% sample]
        B --> C[rolling-origin backtest<br/>val_3, val_2, val_1]
        C --> D[baselines, LightGBM, ridge,<br/>DLinear, TimesFM 2.5 / 3.0]
        D --> E[scoreboard + conformal<br/>quantiles per model]
        E --> F[frozen test plan]
        F --> G[final-run: test window,<br/>scored once]
        G --> H[final report: bootstrap,<br/>verdicts, business table]
    end
    subgraph Production
        B --> P1[validate] --> P2[train tuned LightGBM<br/>on all history] --> P3[conformal quantiles<br/>from 4 scored windows] --> P4[publish gate<br/>+ forecast card]
        B --> M[monitor: input-drift PSI<br/>+ performance replay]
    end
```

- **No leakage:** every window trains only on days before its origin; conformal offsets come
  only from earlier windows; the test window was opened once, after the plan was frozen.
- **One scorer:** every model is scored by the same WRMSSE / WSPL code with dollar weights; the
  scorer refuses M5 data without prices (a bug found and fixed in Phase 9, D-057).
- **Production** (`make forecast`): four cached stages; a stage reruns only if its parameters,
  inputs or the commit change; nothing is published unless it passes the sanity gate.

## Where every number comes from

| Claim | Command | Report |
|---|---|---|
| Test WRMSSE, verdicts, bootstrap, business table | `make final-run` (once), `make final` | `reports/final_m5_sample5pct-seed42.md` |
| Validation scores of every model | `make scoreboard` | `reports/scoreboard_m5_sample5pct-seed42.md` |
| Conformal settings and validation WSPL | `make conformal` | `reports/conformal_m5_sample5pct-seed42.md` |
| Error by forecast week | `make horizon` | `reports/horizon_m5_sample5pct-seed42.md` |
| Ensemble check | `make ensemble` | `reports/ensemble_m5_sample5pct-seed42.md` |
| Production forecast | `make forecast` | `reports/forecast_m5_sample5pct-seed42.md` |
| Drift monitoring | `make monitor` | `reports/monitor_m5_sample5pct-seed42.md` |
| Which windows, which days | `make backtest-plan` | `docs/test_plan.md` |

Every run is also logged to MLflow with its commit, config hash and dataset version.

## Reproducibility

- **Environment:** exact versions in `uv.lock`; CI installs with `uv sync --locked`. The Docker
  image is built from the same lockfile.
- **Verified:** the production forecast trained locally and inside the Docker image is
  bit-for-bit identical (42,560 values, maximum difference 0.0), and the full test suite (282
  tests at that commit) passes in both (D-067).
- **Provenance:** every result records its git commit, config hash and dataset version; the test
  run also records the SHA-256 of the frozen plan.
- **Tests:** about 73% line and branch coverage at v1.0.0; CI fails below 70%, and a test checks
  that the headline numbers in this README match `reports/final_*.json`. The statistical
  core is near fully covered (metrics 100%, drift 99%, bootstrap 98%, conformal 95%); most
  uncovered lines are command-line wiring that needs the real data.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make`. On Windows,
use WSL2. LightGBM needs the OpenMP runtime: on Ubuntu/WSL run `apt-get install -y libgomp1`.

```bash
uv python install 3.11       # uv reads .python-version
make setup                   # .venv from uv.lock + pre-commit hooks
make check                   # ruff + pytest, as in CI
```

Data: follow `data/README.md` (Kaggle account and token, kept out of the repository), then
`make data` and `make prepare`. The data is not redistributed here.

Reproduce the results (each stage logs to MLflow; `make help` lists everything):

```bash
make baselines lightgbm tune linear dlinear   # validation backtests (minutes to an hour)
make timesfm MODEL=3.0 && make timesfm MODEL=2.5   # zero-shot TimesFM on CPU (hours, resumable)
make scoreboard conformal ensemble            # validation comparison, seconds
make final-run                                # the test window, once (needs a frozen plan, clean tree)
make final                                    # verdicts and business table (about 5 minutes)
make forecast monitor                         # production forecast and drift monitoring
make docker-build docker-test docker-forecast # the same inside Docker (see docker/README.md)
```

## Limitations and future work

- One spring test window, a 5% sample (1,520 of 30,490 series), one seed.
- WSPL is scored at item x store only; quantiles for aggregated levels would need their own
  forecasts.
- Recent demand is about 16% above the same weeks a year earlier (monitoring, D-066); the model
  coped on test, but growth is a reason to keep watching coverage.
- Not done, and deliberately not added after the test window was spent (D-068): ETS/Theta and a
  yearly-seasonal baseline; a level-aware LightGBM + TimesFM combination; all 30,490 series; a
  fair check on the competition's later 28 days (Kaggle late submission or the organisers'
  released actuals, under a plan frozen first).

## Repository layout

```
configs/            YAML configs (validated with pydantic, hashed into every run)
data/               raw/ interim/ processed/ outputs/  (git-ignored; see data/README.md)
docs/               decisions.md (D-001...), test_plan.md (frozen), model_card.md
docker/             how the image is built and run (Dockerfile at the root)
reports/            every results table, the forecast card, monitoring
src/forecast_lab/   data, features, models, evaluation, uncertainty, monitoring, pipeline
tests/              pytest suite
```

## Licenses

- **Code:** MIT.
- **M5 data:** Walmart data from the M5 competition, used for this study and not redistributed;
  the exact terms of use are still to be confirmed (D-011).
- **Model weights:** TimesFM 2.5 is Apache-2.0; TimesFM 3.0's weights are for non-commercial use
  (benchmarking allowed), which is one reason it is not the production model (D-065).
