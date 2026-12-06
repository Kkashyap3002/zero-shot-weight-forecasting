# Changelog

## 1.0.0 (2026-12-06)

First complete release: every phase of the plan is done, and every number in the README comes
from a logged run (reasoning in `docs/decisions.md`, D-001 to D-068).

- **Data (Phases 1-3):** M5, a 5% sample of 1,520 item x store series (seed 42), cleaned into a
  long table with a dataset version hash; electricity as a debug set. EDA and demand classes.
- **Evaluation design (Phase 4):** rolling-origin backtest, horizon 28, three validation windows
  and a locked test window; WRMSSE over the 12 M5 levels (dollar weights), WSPL, bias, coverage.
- **Models (Phases 5-8):** eight baselines; global LightGBM, untuned and tuned; a closed-form
  ridge model and DLinear; zero-shot TimesFM 2.5 and 3.0, and 3.0 with covariates.
- **Uncertainty (Phase 9):** conformal quantiles for every model (split conformal and CQR),
  scaled per series and grouped by horizon, calibrated only on earlier windows.
- **Final comparison (Phase 10):** a plan frozen before any test run; the test window scored
  once under guards; paired bootstrap over series. Tuned LightGBM is better across the hierarchy
  (WRMSSE 0.687 vs 0.847), zero-shot TimesFM 3.0 for item-level quantiles (WSPL 0.244 vs 0.255).
- **Production (Phase 11):** `make forecast` (validated, cached, gated, with a forecast card),
  `make monitor` (input-drift PSI and a replay of the scored windows), and a Docker image built
  from `uv.lock`. The forecast trained locally and in the image is bit-for-bit identical.
- **Release (Phase 12):** CI with coverage, model card, documentation, version 1.0.0.

### Fixed along the way

- M5 scores of the linear models and TimesFM without covariates had used unit instead of dollar
  weights; every model is now scored by one scorer that refuses M5 data without prices (D-057).

### Known limitations

- One spring test window, a 5% sample, one seed; the M5 licence check is still open (D-011).
- Not done, and not added after the test window was spent: ETS/Theta and a yearly-seasonal
  baseline, a level-aware LightGBM + TimesFM combination, the full 30,490 series, a Kaggle late
  submission (see D-068).
