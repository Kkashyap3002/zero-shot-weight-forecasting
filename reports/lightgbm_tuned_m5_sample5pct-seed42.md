# lightgbm_tuned: m5 (sample5pct-seed42)

Validation windows only; the test window stays locked until Phase 10.

- val_3: 1,064,287 training rows
- val_2: 1,069,642 training rows
- val_1: 1,074,178 training rows
- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `6f3b560c5e85`

## Against the baselines (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| lightgbm_tuned | 0.7201 | 0.7149 | 0.7684 | 0.6769 | 1.0286 | -0.0176 |
| lightgbm | 0.7321 | 0.7320 | 0.7778 | 0.6866 | 1.0310 | -0.0241 |
| seasonal_mean | 0.8347 | 0.8524 | 0.8511 | 0.8006 | 1.0542 | -0.0316 |
| seasonal_naive | 1.0424 | 1.0496 | 1.0093 | 1.0683 | 1.2073 | -0.0849 |
| tsb | 1.0691 | 1.0477 | 1.0617 | 1.0978 | 1.0190 | -0.0249 |
| croston_sba | 1.0759 | 1.0650 | 1.0513 | 1.1115 | 1.0666 | -0.0368 |
| moving_average | 1.0780 | 1.0664 | 1.0652 | 1.1026 | 1.0216 | -0.0316 |
| ses | 1.0786 | 1.0413 | 1.0773 | 1.1174 | 1.0335 | -0.0069 |
| empirical_quantiles | 1.0876 | 1.1056 | 1.0660 | 1.0913 | 1.0289 | -0.0519 |
| naive | 1.5732 | 1.5802 | 1.7812 | 1.3581 | 1.3616 | 0.2337 |

Other rows come from saved reports (Phase 5 baselines, and step 6a LightGBM for variants): same windows, same scorer.

## RMSSE per aggregation level (mean over validation windows)

| model | total | state_id | store_id | cat_id | dept_id | state_id+cat_id | state_id+dept_id | store_id+cat_id | store_id+dept_id | item_id | item_id+state_id | unique_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm_tuned | 0.4767 | 0.5825 | 0.7559 | 0.5561 | 0.6432 | 0.6639 | 0.7217 | 0.8061 | 0.8427 | 0.8616 | 0.8651 | 0.8651 |
| lightgbm | 0.4957 | 0.6059 | 0.7710 | 0.5744 | 0.6491 | 0.6870 | 0.7351 | 0.8205 | 0.8533 | 0.8623 | 0.8660 | 0.8652 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=37) | intermittent (n=1,134) | lumpy (n=260) | smooth (n=89) |
|---|---|---|---|---|
| lightgbm_tuned | 0.6324 | 0.7092 | 0.6416 | 0.6992 |

## Feature importance (share of total split gain, mean over windows)

| feature | mean gain share |
|---|---|
| roll_mean_56 | 0.6782 |
| roll_mean_28 | 0.1026 |
| roll_std_56 | 0.0499 |
| roll_mean_7 | 0.0208 |
| store_id | 0.0159 |
| price | 0.0158 |
| wd_mean_4w | 0.0151 |
| lag_364 | 0.0133 |
| dept_id | 0.0124 |
| age_days | 0.0110 |
| doy | 0.0107 |
| days_since_sale | 0.0100 |
| yoy_ratio | 0.0092 |
| dow | 0.0065 |
| roll_zero_56 | 0.0054 |

Time per window: features 40.1s, fit 86.7s.
