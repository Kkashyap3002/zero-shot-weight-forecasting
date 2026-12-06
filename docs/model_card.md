# Model card: production demand forecast (v1.0.0)

Produced by `make forecast` (D-065). Every number here comes from `reports/`; the reasoning is in
`docs/decisions.md`.

## What it is

- **Model:** a global LightGBM model (one model for all series), trained directly for all 28
  days ahead, with the settings found by hyperparameter tuning on the validation windows
  (`configs/lightgbm_tuned.yaml`, D-041). Retrained on all history at each run; never re-tuned.
- **Output:** for each item x store series and each of the next 28 days, a point forecast of unit
  sales and 9 quantiles (0.5% to 99.5%), from split conformal prediction: past forecast errors,
  scaled by the square root of each series' recent mean demand, with separate offsets per
  forecast day, calibrated on four scored windows (D-058, D-065).
- **Inputs:** daily unit sales, sell prices and the calendar (events, SNAP days), all up to the
  forecast origin.

## Intended use

- Planning at store, department, category and state level, where it was clearly the most
  accurate model tested.
- Item-level stock levels from the upper quantiles, accepting the item-level caveat below.

**Not intended for:** new products with little history (it learns from each series' past),
periods unlike the training data (a pandemic, a new store format), or other retailers without
re-evaluation.

## How good it is (locked test window, 2016-04-25 to 2016-05-22, scored once)

| Measure | Value |
|---|---|
| WRMSSE, all 12 levels | 0.6869 (TimesFM 3.0: 0.8468; best baseline: 0.8238) |
| RMSSE at total / store / item x store level | 0.499 / 0.686 / 0.836 |
| Bias (mean of forecast minus actual, units per item-day) | -0.062, a slight under-forecast |
| WSPL, item x store | 0.2551 |
| Coverage of the 50% / 67% / 95% / 99% intervals | 50.5% / 67.5% / 95.8% / 99.2% |

Accuracy was stable across all four scored windows (WRMSSE 0.677 to 0.768), with no monitoring
alerts in the replay (D-066).

## Known limitations

- **Item level:** TimesFM 3.0 with conformalized quantiles was better there (WSPL 0.2440 against
  0.2551; RMSSE 0.822 against 0.836). It is not used in production because of its non-commercial
  weight licence and cost (about 25 minutes per run against 1-3); it is the documented upgrade
  path.
- **Zero-heavy demand:** about half of item-days have no sales, so the lower quantiles are often
  exactly 0 and say little; use the upper quantiles.
- **Quantiles do not add up:** the 95% quantile of a store's total is not the sum of its items'
  95% quantiles; the forecast card sums only point forecasts.
- **Scope:** evaluated on a 5% sample of M5 (1,520 series), one spring test window, one seed.
- **Drift:** demand in the latest weeks is about 16% above the same weeks a year earlier and
  zero-sales days are rarer (PSI warning, D-066). Accuracy held on test, but coverage and bias
  should be watched with `make monitor` as actuals arrive.

## Safeguards

- Input data must pass the Phase 2 validation rules, and the calendar must cover the horizon.
- Publish gate: complete, finite, non-negative, ordered quantiles, and a forecast total within
  0.5x to 2x of the last 28 days' sales; otherwise nothing is published.
- Every forecast records its commit, config hash and dataset version; the run in Docker
  reproduced the local forecast bit for bit (D-067).

## Data and licences

M5 competition data (Walmart), used for this study and not redistributed; the terms of use are
still to be confirmed (D-011). Code: MIT.
