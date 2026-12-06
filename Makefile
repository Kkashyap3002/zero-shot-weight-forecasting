# One command per stage (working agreement #5).
# RUN defaults to `uv run`; pip users can override:  make test RUN=
RUN      ?= uv run
# `data` needs the kaggle CLI, which lives in the optional 'data' dependency group.
DATA_RUN ?= uv run --group data
CONFIG   ?= configs/base.yaml
# m5 | electricity | all   (e.g. `make data DATASET=electricity`)
DATASET  ?= all
MODEL    ?= 3.0
# final-run covers M5 only unless told otherwise (electricity is a debug set, no claims)
DATASET_FINAL ?= m5
# Phases 2-3: override the subset in configs/data.yaml, e.g. `make prepare SUBSET=full`
SUBSET   ?=
SUBSET_ARG = $(if $(SUBSET),--subset $(SUBSET),)

.DEFAULT_GOAL := help
.PHONY: help setup lock lint format test cov check mlflow-check mlflow-ui \
        data data-verify data-card prepare clean eda backtest-plan baselines lightgbm horizon tune \
        lightgbm-tuned linear dlinear probe-timesfm timesfm probe-timesfm-cov timesfm-cov scoreboard conformal ensemble final-run final forecast monitor docker-build docker-forecast docker-test features train evaluate report clean-cache

help:  ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# ------------------------------------------------------------------ env
setup:  ## Create .venv from uv.lock and install git hooks
	uv sync
	$(RUN) pre-commit install

lock:  ## Re-resolve dependencies into uv.lock (commit the result)
	uv lock

# ------------------------------------------------------------------ quality
lint:  ## Ruff lint + format check (what CI runs)
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format:  ## Auto-fix lint issues and format code
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

test:  ## Run the test suite
	$(RUN) pytest

cov:  ## Tests with coverage report (fails below 70%, as in CI; measured 73% at v1.0.0)
	$(RUN) pytest --cov --cov-report=term-missing:skip-covered --cov-fail-under=70

check: lint test  ## Lint + tests (same as CI)

# ------------------------------------------------------------------ tracking
mlflow-check:  ## Log a smoke run to MLflow to prove tracking works
	$(RUN) python -m forecast_lab.pipeline.smoke --config $(CONFIG)

mlflow-ui:  ## Open the MLflow UI at http://127.0.0.1:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# ------------------------------------------------------------------ pipeline stages
# Stubs fail loudly so nobody mistakes "not built yet" for "ran fine".
data:  ## [Phase 1] Download raw data (M5 via Kaggle CLI, electricity from UCI) + checksum
	$(DATA_RUN) python -m forecast_lab.data.download --dataset $(DATASET)

data-verify:  ## [Phase 1] Re-check raw files against data/manifests/*.json (no download)
	$(RUN) python -m forecast_lab.data.download --dataset $(DATASET) --verify-only

data-card:  ## [Phase 1] Write reports/data_card_*.md|json from the raw files
	$(RUN) python -m forecast_lab.data.card --dataset $(DATASET)

prepare:  ## [Phase 2] Wide->long, trim pre-launch rows, validate, write Parquet
	$(RUN) python -m forecast_lab.data.prepare --dataset $(DATASET) $(SUBSET_ARG)

clean: prepare  ## [Phase 2] Same as `prepare` (data cleaning, not file cleanup)

eda:  ## [Phase 3] EDA report + figures for the prepared M5 subset
	$(RUN) python -m forecast_lab.eda.m5 $(SUBSET_ARG)

backtest-plan:  ## [Phase 4] Show backtest windows for the prepared data (no model)
	$(RUN) python -m forecast_lab.evaluation.plan --dataset m5 $(SUBSET_ARG)
	$(RUN) python -m forecast_lab.evaluation.plan --dataset electricity

baselines:  ## [Phase 5] Backtest the 8 baselines on the validation windows, log to MLflow
	$(RUN) python -m forecast_lab.pipeline.backtest --dataset $(DATASET) $(SUBSET_ARG)

lightgbm:  ## [Phase 6a] Backtest the global LightGBM model on the validation windows, log to MLflow
	$(RUN) python -m forecast_lab.pipeline.lgbm_backtest --dataset $(DATASET) $(SUBSET_ARG)

horizon:  ## [Phase 6b] Error by forecast week (days 1-7 ... 22-28) from the saved forecasts
	$(RUN) python -m forecast_lab.pipeline.horizon --dataset $(DATASET) $(SUBSET_ARG)

tune:  ## [Phase 6b] Optuna search on val_3+val_2 (resumable), then the tuned run on all windows
	$(RUN) python -m forecast_lab.pipeline.tune_lgbm --dataset m5 $(SUBSET_ARG)

lightgbm-tuned:  ## [Phase 6b] Rerun the tuned settings from configs/lightgbm_tuned.yaml
	$(RUN) python -m forecast_lab.pipeline.lgbm_backtest --dataset m5 $(SUBSET_ARG) \
		--models-config configs/lightgbm_tuned.yaml --model-name lightgbm_tuned

linear:  ## [Phase 7a] Closed-form linear model (DLinear's best case): grid on val_3+val_2, then all windows
	$(RUN) python -m forecast_lab.pipeline.linear_backtest --dataset $(DATASET) $(SUBSET_ARG)

dlinear:  ## [Phase 7b] DLinear trained with Adam (PyTorch, CPU) on the validation windows
	$(RUN) python -m forecast_lab.pipeline.dlinear_backtest --dataset $(DATASET) $(SUBSET_ARG)

probe-timesfm:  ## [Phase 8a] Load TimesFM 2.5 and 3.0 on CPU, time them on 24 M5 series (downloads weights once)
	-$(RUN) python -m forecast_lab.pipeline.timesfm_probe --model 2.5 --context-days 1024
	-$(RUN) python -m forecast_lab.pipeline.timesfm_probe --model 3.0 --context-days 1024
	-$(RUN) python -m forecast_lab.pipeline.timesfm_probe --model 3.0

timesfm:  ## [Phase 8b] TimesFM zero-shot backtest, MODEL=3.0 or 2.5 (hours on CPU; resumable)
	$(RUN) python -m forecast_lab.pipeline.timesfm_backtest --model $(MODEL) --dataset $(DATASET) $(SUBSET_ARG)

probe-timesfm-cov:  ## [Phase 8c] Does TimesFM 3.0 use SNAP/event/price covariates? 4 variants on 24 series
	$(RUN) python -m forecast_lab.pipeline.timesfm_cov_probe

timesfm-cov:  ## [Phase 8c] TimesFM 3.0 with covariates on M5 (hours on CPU; resumable)
	$(RUN) python -m forecast_lab.pipeline.timesfm_backtest --model 3.0 --covariates --dataset m5 $(SUBSET_ARG)

scoreboard:  ## [Phase 9] Rescore every saved validation forecast with the same scales and weights
	$(RUN) python -m forecast_lab.pipeline.scoreboard --dataset $(DATASET) $(SUBSET_ARG)

conformal:  ## [Phase 9] Conformal quantiles (WSPL, coverage) for every model from its saved forecasts
	$(RUN) python -m forecast_lab.pipeline.conformal_backtest --dataset $(DATASET) $(SUBSET_ARG)

ensemble:  ## [Phase 10a] Pre-declared LightGBM + TimesFM 3.0 average, checked on validation only
	$(RUN) python -m forecast_lab.pipeline.ensemble --dataset m5 $(SUBSET_ARG)

final-run:  ## [Phase 10b] Score every frozen model ONCE on the locked test window (needs FROZEN plan, clean tree)
	$(RUN) python -m forecast_lab.pipeline.final_run --dataset $(DATASET_FINAL) $(SUBSET_ARG)

final:  ## [Phase 10b] Final comparison on the test window: bootstrap, conformal, business table
	$(RUN) python -m forecast_lab.pipeline.final_report $(SUBSET_ARG)

forecast:  ## [Phase 11a] Production forecast: next 28 days, tuned LightGBM + conformal quantiles
	$(RUN) python -m forecast_lab.pipeline.forecast $(SUBSET_ARG)

monitor:  ## [Phase 11b] Drift monitoring: input-drift PSI + replay of the scored windows
	$(RUN) python -m forecast_lab.pipeline.monitor $(SUBSET_ARG)

features:  ## [Phase 6] Features are built inside `make lightgbm`, one set per backtest window
	@echo "features are built per window inside: make lightgbm"; exit 1

train:  ## [Phase 11] Production training happens inside `make forecast`; backtests: per-model targets
	@echo "production model: make forecast; backtests: make baselines / lightgbm / linear / dlinear / timesfm"; exit 1

evaluate: final  ## [Phase 10] Same as `make final` (the test window itself: make final-run, once)

report: final monitor  ## [Phases 10-11] Final comparison and monitoring reports

# ------------------------------------------------------------------ docker (Phase 11c, D-067)
IMAGE      ?= forecast-lab
GIT_COMMIT := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
GIT_DIRTY  := $(shell git status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')
UV_VERSION := $(shell uv --version 2>/dev/null | cut -d' ' -f2)
BUILD_ARGS  = --build-arg GIT_COMMIT=$(GIT_COMMIT) --build-arg GIT_DIRTY=$(GIT_DIRTY) \
              $(if $(UV_VERSION),--build-arg UV_VERSION=$(UV_VERSION))
MOUNTS      = -v "$(CURDIR)/data:/app/data" -v "$(CURDIR)/reports:/app/reports" \
              -v "$(CURDIR)/mlflow.db:/app/mlflow.db" \
              -v "$(CURDIR)/mlartifacts:$(CURDIR)/mlartifacts"
# mlartifacts is mounted at its host path: the MLflow experiment stores that absolute path

docker-build:  ## [Phase 11c] Build the runtime image (records the commit and whether the tree is clean)
	docker build --target runtime -t $(IMAGE):latest $(BUILD_ARGS) .

docker-forecast:  ## [Phase 11c] Run the production forecast inside the image (every stage rerun)
	mkdir -p data reports mlartifacts && touch mlflow.db
	docker run --rm --user "$$(id -u):$$(id -g)" $(MOUNTS) $(IMAGE):latest \
		forecast_lab.pipeline.forecast --force validate,train,calibrate,publish

docker-test:  ## [Phase 11c] Build the test image and run the test suite inside it
	docker build --target test -t $(IMAGE):test $(BUILD_ARGS) .
	docker run --rm $(IMAGE):test

# ------------------------------------------------------------------ housekeeping
clean-cache:  ## Remove Python / tool caches (not data, not MLflow)
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -prune -exec rm -rf {} +
	rm -f .coverage
