# Can a pretrained AI model forecast retail demand better than a tuned LightGBM?

![CI](https://github.com/Kkashyap3002/zero-shot-weight-forecasting/actions/workflows/ci.yml/badge.svg)

**In one sentence:** on four weeks of Walmart sales it had never seen, a tuned LightGBM model
forecast store and department totals far better than Google's pretrained TimesFM, while TimesFM
gave slightly better uncertainty ranges for individual products.

Version 1.0.0, complete. Every number below comes from a logged run and can be checked (see
[How to check every number](#how-to-check-every-number)). Design choices and their reasons are in
`docs/decisions.md` (D-001 to D-068); the production model is described in `docs/model_card.md`.

## The question in plain words

A store has to decide today how many units of each product to stock for the next four weeks.
That needs a forecast of daily sales, and also a range ("probably 3, but up to 9 on a busy day"),
because running out and overstocking both cost money.

Two kinds of model can make that forecast:

- **LightGBM** learns from this store chain's own history. It needs feature engineering and
  training, and it is the usual winner of retail forecasting competitions.
- **TimesFM** is a *foundation model*: a large neural network pretrained by Google on huge amounts
  of time series from many domains. It is used *zero-shot*: we hand it our history and it
  forecasts, with no training on our data at all.

If the pretrained model were as good, a company could skip most of the modelling work. This
project tests that claim fairly, on the M5 Walmart dataset (1,520 product-store series, a 5%
sample of 30,490).

## Key findings

1. **For totals, LightGBM wins clearly.** Over all 12 levels of the store/product hierarchy, tuned
   LightGBM scored 0.6869 against TimesFM 3.0's 0.8468 (WRMSSE, lower is better), and it won all
   4 time windows it was tested on. At the grand-total level the gap is large: 0.499 against 0.900.
2. **For single products, TimesFM is slightly better.** At item-in-store level TimesFM 3.0's
   point forecasts (0.8222 against 0.8360) and uncertainty ranges (WSPL 0.2440 against 0.2551)
   were better, and it won 3 of 3 windows on the uncertainty score.
3. **Both verdicts passed a rule written before the test.** A model counts as better only if a
   bootstrap test says the gap is unlikely to be luck *and* it wins at least 3 windows.
4. **The uncertainty ranges are honest.** Using conformal prediction, the 95% range contained
   95.8% of actual sales and the 99% range 99.2% (tuned LightGBM, test window).
5. **In money terms:** stocking up to TimesFM's 97.5% level held about 13% less excess stock than
   LightGBM's (\$554k against \$636k over the sample) at the same stockout rate (2.5% against 2.4%).
6. **Some ideas did not work, and that is reported too.** Giving TimesFM extra inputs (food-stamp
   days, holidays, prices) made it worse; a 50/50 LightGBM + TimesFM average failed its pre-set
   rule; and hyperparameter tuning gained 0.012 on validation but nothing on the test window.
7. **It is reproducible to the last digit.** The production forecast trained on a laptop and
   inside a fresh Docker container matched exactly (42,560 values, largest difference 0.0), and a
   clean clone of the repository regenerated every committed report.

### All models on the test window (2016-04-25 to 2016-05-22, scored once)

| Model | What it is | Test WRMSSE |
|---|---|---|
| tuned LightGBM | gradient-boosted trees, trained on this data | **0.6869** |
| LightGBM, untuned | same, default settings | 0.6870 |
| closed-form linear (ridge) | linear model solved exactly | 0.7714 |
| DLinear | small neural network, linear inside | 0.7728 |
| seasonal mean | average of the same weekday, last 4 weeks (best simple rule) | 0.8238 |
| TimesFM 2.5 | pretrained, zero-shot; no claims, it may have seen M5 in training | 0.8426 |
| TimesFM 3.0 | pretrained, zero-shot | 0.8468 |
| seasonal naive | same weekday last week | 0.9461 |
| naive | tomorrow equals today | 1.5854 |

### The primary comparison

| Measure | TimesFM 3.0 | tuned LightGBM | 95% interval of the gap | Windows won | Verdict |
|---|---|---|---|---|---|
| WRMSSE, all 12 levels | 0.8468 | **0.6869** | +0.083 to +0.160 | LightGBM 4 of 4 | LightGBM better |
| WSPL, item in store | **0.2440** | 0.2551 | -0.016 to -0.007 | TimesFM 3 of 3 | TimesFM better |
| RMSSE, item in store | **0.8222** | 0.8360 | -0.025 to -0.003 | | reported only |

## Words used in this README

| Term | Meaning |
|---|---|
| WRMSSE | The official M5 accuracy score. Forecast error divided by how much the series normally changes day to day, weighted by dollar sales, averaged over 12 levels (from single products up to the grand total). 1.0 is about as wrong as "tomorrow equals today"; lower is better. |
| WSPL | Scores the uncertainty ranges (9 quantiles). It punishes a range that is too narrow and misses, and one that is wider than needed. Lower is better. |
| Quantile | A value actual sales should stay below a given share of the time. The 97.5% quantile is exceeded only 2.5% of the time: a natural stock level. |
| Coverage | The share of actual sales that fell inside a range. A 95% range should cover about 95%. |
| Conformal prediction | Builds ranges from a model's own past mistakes, without assuming any distribution. |
| Zero-shot | The model forecasts without any training on our data. |
| Backtest window | A past period treated as "the future": train on everything before it, forecast it, compare with what happened. |
| Test window | The last 28 days, kept locked until every choice was frozen, then scored once. |
| PSI | Measures how much recent data differs from older data (input drift). |

## How it works

```mermaid
flowchart LR
    subgraph Evaluation
        A[M5 raw data] --> B[prepare: validated<br/>long table, 5% sample]
        B --> C[backtest windows<br/>val_3, val_2, val_1]
        C --> D[baselines, LightGBM, ridge,<br/>DLinear, TimesFM 2.5 / 3.0]
        D --> E[scoreboard + conformal<br/>ranges per model]
        E --> F[frozen test plan]
        F --> G[final-run: test window,<br/>scored once]
        G --> H[final report: bootstrap,<br/>verdicts, money view]
    end
    subgraph Production
        B --> P1[validate] --> P2[train tuned LightGBM<br/>on all history] --> P3[conformal ranges<br/>from 4 scored windows] --> P4[sanity gate<br/>+ forecast card]
        B --> M[monitor: input drift<br/>+ performance replay]
    end
```

1. **Fair test.** Each model trains only on days before a window starts and forecasts the 28 days
   after it. Three validation windows were used to choose and tune; the test window was opened
   once, at the end, under a plan frozen in `docs/test_plan.md`.
2. **One scorer.** Every model is scored by the same code with the same weights.
3. **Same ranges for all.** Every model gets its uncertainty ranges the same way (conformal
   prediction), calibrated only on earlier windows.
4. **Production.** `make forecast` retrains the winner on all history, forecasts the next 28 days
   with ranges, and publishes only if the result passes sanity checks. `make monitor` watches for
   drift. Everything also runs in Docker.

## How to check every number

### 1. Read the reports (no setup needed)

Every result is a Markdown report committed in `reports/`:

| What you want to check | Report | Made by |
|---|---|---|
| Test scores, verdicts, bootstrap, money view | `reports/final_m5_sample5pct-seed42.md` | `make final-run` (once), `make final` |
| Validation scores of every model | `reports/scoreboard_m5_sample5pct-seed42.md` | `make scoreboard` |
| Uncertainty ranges: settings, coverage, WSPL | `reports/conformal_m5_sample5pct-seed42.md` | `make conformal` |
| Error by forecast week | `reports/horizon_m5_sample5pct-seed42.md` | `make horizon` |
| The 50/50 ensemble check | `reports/ensemble_m5_sample5pct-seed42.md` | `make ensemble` |
| The production forecast | `reports/forecast_m5_sample5pct-seed42.md` | `make forecast` |
| Drift monitoring | `reports/monitor_m5_sample5pct-seed42.md` | `make monitor` |

Each report lists the dataset version and config fingerprint it was made from.

### 2. Browse the runs in MLflow

Every stage logged a run to MLflow: its metrics, its full config, its report files, and tags for
the git commit, config hash and dataset version. To open it (from the project folder):

```bash
make mlflow-ui          # then open http://127.0.0.1:5000 in your browser (Ctrl+C to stop)
```

- Open the experiment **forecast-lab**. Each row is one run, named after its stage: `eda-m5`,
  `seasonal_mean-m5`, `lightgbm-m5`, `tune-lightgbm-m5`, `lightgbm_tuned-m5`, `linear_ridge-m5`,
  `dlinear-m5`, `timesfm_3p0-m5`, `scoreboard-m5`, `conformal-m5`, `ensemble-m5`, `test-m5`,
  `final-m5`, `forecast-m5`, `monitor-m5` and more.
- **Filter** with the search box, for example `tags.dataset = 'm5'` or `tags.phase = '10'`.
- **Compare models:** tick several model runs (for example `lightgbm_tuned-m5`, `dlinear-m5`,
  `timesfm_3p0-m5`), click **Compare**, and add the `wrmsse` metric to a bar chart.
- **Curves over time:** open `dlinear-m5` and plot `train_loss_val_1` and `holdout_loss_val_1`
  (one point per training epoch), or `tune-lightgbm-m5` and plot `trial_wrmsse` (one point per
  tuning trial).
- **Figures and files:** open a run's **Artifacts** tab. `eda-m5` holds the EDA figures in
  `figures/`; model runs hold their reports; `tune-lightgbm-m5` holds the tuned settings.
- **Provenance:** a run's **Tags** show `git_commit`, `config_hash` and `dataset_version`, so any
  number traces back to the exact code and data.

To pull runs into a table instead:

```bash
uv run python - <<'EOF'
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["forecast-lab"], filter_string="tags.dataset = 'm5'")
cols = ["tags.mlflow.runName", "metrics.wrmsse", "metrics.bias", "tags.git_commit"]
print(runs[[c for c in cols if c in runs]].sort_values("metrics.wrmsse").head(20).to_string())
EOF
```

### 3. Rerun it

The data is not stored in this repository (see `data/README.md` for the Kaggle download).

```bash
make setup && make check                      # environment + 288 tests, as in CI
make data && make prepare                     # download and validate the data
make baselines lightgbm tune linear dlinear   # validation backtests (minutes to an hour)
make timesfm MODEL=3.0 && make timesfm MODEL=2.5   # TimesFM on CPU (hours, resumable)
make scoreboard conformal ensemble            # validation comparison (seconds)
make final-run                                # the test window, once (needs the frozen plan)
make final                                    # verdicts and money view (about 5 minutes)
make forecast monitor                         # production forecast and drift monitoring
make docker-build docker-test docker-forecast # the same inside Docker (see docker/README.md)
```

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make`. On Windows use
WSL2, and install the OpenMP runtime once for LightGBM: `apt-get install -y libgomp1`.

## Why the numbers can be trusted

- **No peeking at the future:** tests overwrite all future data with random numbers and require
  identical forecasts.
- **One locked final exam:** the test window was scored once, after the plan was frozen; the code
  that runs it refuses to start otherwise.
- **Exact environment:** package versions are pinned in `uv.lock`; CI and Docker install from it.
- **Same result on another machine:** the Docker forecast matched the laptop forecast bit for bit.
- **Reports regenerate:** a fresh clone rebuilt every committed report exactly.
- **Tests:** 288 tests, about 73% coverage, run on every push; a test also fails if this README's
  headline numbers stop matching `reports/final_*.json`.

## Limitations

- One spring test window, a 5% sample, one random seed: results may differ in other seasons.
- Uncertainty is scored only at item-in-store level; ranges for totals would need their own model.
- Recent demand was about 16% above the same weeks a year earlier (monitoring warning). The model
  coped on the test window, but it is a reason to keep watching.
- Not done, on purpose: no new models were added after the test window was used (ETS, Theta, a
  smarter level-aware LightGBM + TimesFM blend, all 30,490 series). They would need new unseen data
  for a fair test (D-068).

## Repository layout

```
configs/            settings for every stage (checked on load, fingerprinted into every run)
data/               raw, interim, processed, outputs (not in git; see data/README.md)
docs/               decisions.md, test_plan.md (frozen), model_card.md
docker/             how the Docker image is built and run (Dockerfile at the root)
reports/            every results table, the forecast card, monitoring
src/forecast_lab/   data, features, models, evaluation, uncertainty, monitoring, pipeline
tests/              pytest suite
```

## Licenses

- **Code:** MIT.
- **M5 data:** Walmart data from the M5 competition, used for this study and not redistributed;
  the exact terms of use are still to be confirmed (D-011).
- **Model weights:** TimesFM 2.5 is Apache-2.0; TimesFM 3.0's weights are for non-commercial use
  (benchmarking allowed), one reason it is not the production model (D-065).
