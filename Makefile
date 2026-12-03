# One command per stage (working agreement #5).
# RUN defaults to `uv run`; pip users can override:  make test RUN=
RUN    ?= uv run
CONFIG ?= configs/base.yaml

.DEFAULT_GOAL := help
.PHONY: help setup lock lint format test cov check mlflow-check mlflow-ui \
        data clean features train evaluate report clean-cache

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

cov:  ## Tests with coverage report
	$(RUN) pytest --cov --cov-report=term-missing

check: lint test  ## Lint + tests (same as CI)

# ------------------------------------------------------------------ tracking
mlflow-check:  ## Log a smoke run to MLflow to prove tracking works
	$(RUN) python -m forecast_lab.pipeline.smoke --config $(CONFIG)

mlflow-ui:  ## Open the MLflow UI at http://127.0.0.1:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# ------------------------------------------------------------------ pipeline stages
# Stubs fail loudly so nobody mistakes "not built yet" for "ran fine".
data:  ## [Phase 1] Download / verify raw data
	@echo "make data: not implemented yet (Phase 1)"; exit 1

clean:  ## [Phase 2] Wide->long, validate, write Parquet  (NOTE: data cleaning, not file cleanup)
	@echo "make clean: not implemented yet (Phase 2)"; exit 1

features:  ## [Phase 6] Build leakage-safe features
	@echo "make features: not implemented yet (Phase 6)"; exit 1

train:  ## [Phases 5-8] Backtest models
	@echo "make train: not implemented yet (Phases 5-8)"; exit 1

evaluate:  ## [Phases 9-10] Intervals + comparison
	@echo "make evaluate: not implemented yet (Phases 9-10)"; exit 1

report:  ## [Phase 10] Build figures and tables
	@echo "make report: not implemented yet (Phase 10)"; exit 1

# ------------------------------------------------------------------ housekeeping
clean-cache:  ## Remove Python / tool caches (not data, not MLflow)
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -prune -exec rm -rf {} +
	rm -f .coverage
