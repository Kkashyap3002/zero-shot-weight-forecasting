# LightGBM (untuned, step 6a): electricity (daily)

Validation windows only; the test window stays locked until Phase 10.

- val_3: 252,673 training rows
- val_2: 253,776 training rows
- val_1: 254,868 training rows
- dataset_version: `electricity-raw-dd81e1381728`
- config_hash: `9dc2160a57fc`

## Against the baselines (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| lightgbm | 1.5165 | 1.5595 | 1.8853 | 1.1046 | 1293.8271 | 190.4560 |
| croston_sba | 1.7842 | 2.0416 | 1.7093 | 1.6016 | 1532.1139 | 697.9563 |
| naive | 1.9370 | 2.3808 | 2.4017 | 1.0284 | 1459.6253 | 716.4780 |
| ses | 1.9530 | 2.7380 | 1.9651 | 1.1560 | 1470.0451 | 979.8456 |
| seasonal_naive | 2.3729 | 2.8134 | 2.1829 | 2.1222 | 1664.7404 | 1200.7036 |
| tsb | 2.5424 | 2.9538 | 2.2237 | 2.4497 | 1838.4998 | 1464.0238 |
| seasonal_mean | 2.7626 | 2.9792 | 2.3635 | 2.9451 | 1972.9542 | 1638.8364 |
| moving_average | 2.7769 | 2.9523 | 2.4372 | 2.9412 | 2015.5310 | 1638.8364 |
| empirical_quantiles | 3.3983 | 2.8828 | 3.5100 | 3.8021 | 2443.7644 | 2131.2877 |

Baseline rows come from the saved Phase 5 report: same windows, same scorer.

## RMSSE per aggregation level (mean over validation windows)

| model | total | unique_id |
|---|---|---|
| lightgbm | 1.5895 | 1.4435 |
| croston_sba | 1.9573 | 1.6110 |
| naive | 2.2937 | 1.5803 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=11) | intermittent (n=2) | smooth (n=357) |
|---|---|---|---|
| lightgbm | 0.8292 | 0.6947 | 1.0108 |

## Feature importance (share of total split gain, mean over windows)

| feature | mean gain share |
|---|---|
| log_level | 0.3136 |
| age_days | 0.1719 |
| lag_364 | 0.0875 |
| yoy_ratio | 0.0745 |
| wd_mean_4w | 0.0532 |
| roll_std_7 | 0.0517 |
| roll_mean_28 | 0.0455 |
| lag_28 | 0.0451 |
| doy | 0.0337 |
| roll_std_56 | 0.0245 |
| lag_42 | 0.0220 |
| lag_35 | 0.0195 |
| roll_std_28 | 0.0127 |
| lag_56 | 0.0088 |
| roll_mean_7 | 0.0086 |

Time per window: features 0.7s, fit 50.4s.
