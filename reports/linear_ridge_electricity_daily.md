# linear_ridge: electricity (daily)

Validation windows only; the test window stays locked until Phase 10.

- chosen setting: L=546, weighting=level, alpha=1 (best mean WRMSSE on val_3, val_2)
- held-out window(s), not used to choose: val_1
- dataset_version: `electricity-raw-dd81e1381728`
- config_hash: `cac2da6e487a`

## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| linear_ridge | 1.3652 | 1.1079 | 1.5351 | 1.4527 | 1210.1074 | 276.5088 |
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
| linear_ridge | 1.4544 | 1.2761 |
| lightgbm | 1.5895 | 1.4435 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=11) | intermittent (n=2) | smooth (n=357) |
|---|---|---|---|
| linear_ridge | 0.9227 | 0.6034 | 0.9768 |

## Grid on val_3, val_2 (top 10 of 28; all rows in the CSV)

| lookback | weighting | alpha | wrmsse_val_3 | wrmsse_val_2 | wrmsse_mean |
|---|---|---|---|---|---|
| 546 | level | 1.0000 | 1.1079 | 1.5351 | 1.3215 |
| 364 | level | 1.0000 | 1.1325 | 1.5292 | 1.3309 |
| 546 | level | 0.1000 | 1.0925 | 1.6139 | 1.3532 |
| 364 | level | 0.1000 | 1.1819 | 1.5451 | 1.3635 |
| 728 | level | 0.1000 | 1.1921 | 1.5657 | 1.3789 |
| 728 | level | 1.0000 | 1.2174 | 1.5438 | 1.3806 |
| 728 | level | 0.0100 | 1.0803 | 1.7369 | 1.4086 |
| 364 | level | 0.0100 | 1.1735 | 1.6892 | 1.4313 |
| 546 | level | 0.0100 | 1.0367 | 1.8336 | 1.4351 |
| 364 | level | 0.0010 | 1.1256 | 1.7577 | 1.4416 |

## Weight on each input week (sum of weights, mean over the 28 forecast days)

Inputs are divided by their mean, so a week whose weights sum to 0.5 contributes about
half of the forecast level. Week 1 is the week just before the origin.

| input | val_3 | val_2 | val_1 |
|---|---|---|---|
| week 1 | 0.0732 | 0.0729 | 0.0681 |
| week 2 | 0.0597 | 0.0616 | 0.0572 |
| week 3 | 0.0493 | 0.0525 | 0.0489 |
| week 4 | 0.0390 | 0.0422 | 0.0413 |
| week 5 | 0.0282 | 0.0321 | 0.0331 |
| week 6 | 0.0183 | 0.0227 | 0.0260 |
| week 7 | 0.0105 | 0.0143 | 0.0193 |
| week 8 | 0.0044 | 0.0067 | 0.0125 |
| older | -0.2826 | -0.3049 | -0.3063 |
| intercept | 0.9745 | 0.9799 | 0.9854 |

Fit time per window: 14.2s.
