# linear_ridge: electricity (daily)

Validation windows only; the test window stays locked until Phase 10.

- chosen setting: L=364, weighting=level, alpha=1 (best mean WRMSSE on val_3, val_2)
- held-out window(s), not used to choose: val_1
- note: lookback 364 is at the edge of the grid (56, 112, 224, 364)
- note: alpha 1 is at the edge of the grid (0.001, 0.01, 0.1, 1.0)
- dataset_version: `electricity-raw-dd81e1381728`
- config_hash: `742df50c9bac`

## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| linear_ridge | 1.4532 | 1.1325 | 1.5292 | 1.6980 | 1236.8726 | 222.7355 |
| lightgbm | 1.5165 | 1.5595 | 1.8853 | 1.1046 | 1293.8271 | 190.4560 |
| croston_sba | 1.7842 | 2.0416 | 1.7093 | 1.6016 | 1532.1139 | 697.9563 |
| naive | 1.9370 | 2.3808 | 2.4017 | 1.0284 | 1459.6253 | 716.4780 |
| ses | 1.9530 | 2.7380 | 1.9651 | 1.1560 | 1470.0451 | 979.8456 |
| seasonal_naive | 2.3729 | 2.8134 | 2.1829 | 2.1222 | 1664.7404 | 1200.7036 |
| tsb | 2.5424 | 2.9538 | 2.2237 | 2.4497 | 1838.4998 | 1464.0238 |
| seasonal_mean | 2.7626 | 2.9792 | 2.3635 | 2.9451 | 1972.9542 | 1638.8364 |
| moving_average | 2.7769 | 2.9523 | 2.4372 | 2.9412 | 2015.5310 | 1638.8364 |
| empirical_quantiles | 3.3983 | 2.8828 | 3.5100 | 3.8021 | 2443.7644 | 2131.2877 |

Other rows come from saved reports (Phase 5 baselines, Phase 6 LightGBM): same windows, same scorer.

## RMSSE per aggregation level (mean over validation windows)

| model | total | unique_id |
|---|---|---|
| linear_ridge | 1.6069 | 1.2996 |
| lightgbm | 1.5895 | 1.4435 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=11) | intermittent (n=2) | smooth (n=357) |
|---|---|---|---|
| linear_ridge | 0.8636 | 0.6479 | 0.9775 |

## Grid on val_3, val_2 (top 10 of 32; all rows in the CSV)

| lookback | weighting | alpha | wrmsse_val_3 | wrmsse_val_2 | wrmsse_mean |
|---|---|---|---|---|---|
| 364 | level | 1.0000 | 1.1325 | 1.5292 | 1.3309 |
| 364 | level | 0.1000 | 1.1819 | 1.5451 | 1.3635 |
| 364 | level | 0.0100 | 1.1735 | 1.6892 | 1.4313 |
| 364 | level | 0.0010 | 1.1256 | 1.7577 | 1.4416 |
| 224 | level | 0.0010 | 1.8881 | 1.6351 | 1.7616 |
| 224 | level | 0.0100 | 2.1231 | 1.5775 | 1.8503 |
| 112 | none | 0.1000 | 1.7318 | 2.1428 | 1.9373 |
| 224 | none | 0.1000 | 1.6715 | 2.2165 | 1.9440 |
| 112 | none | 0.0100 | 1.3933 | 2.5349 | 1.9641 |
| 112 | level | 0.0010 | 2.3379 | 1.6668 | 2.0023 |

## Weight on each input week (sum of weights, mean over the 28 forecast days)

Inputs are divided by their mean, so a week whose weights sum to 0.5 contributes about
half of the forecast level. Week 1 is the week just before the origin.

| input | val_3 | val_2 | val_1 |
|---|---|---|---|
| week 1 | 0.0773 | 0.0773 | 0.0713 |
| week 2 | 0.0633 | 0.0657 | 0.0600 |
| week 3 | 0.0525 | 0.0560 | 0.0511 |
| week 4 | 0.0414 | 0.0451 | 0.0428 |
| week 5 | 0.0295 | 0.0338 | 0.0336 |
| week 6 | 0.0183 | 0.0231 | 0.0250 |
| week 7 | 0.0094 | 0.0133 | 0.0169 |
| week 8 | 0.0023 | 0.0044 | 0.0088 |
| older | -0.2940 | -0.3185 | -0.3096 |
| intercept | 0.9755 | 0.9822 | 0.9875 |

Fit time per window: 11.1s.
