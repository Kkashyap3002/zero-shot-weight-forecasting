# LightGBM (untuned, step 6a): m5 (sample5pct-seed42)

Validation windows only; the test window stays locked until Phase 10.

- val_3: 1,064,287 training rows
- val_2: 1,069,642 training rows
- val_1: 1,074,178 training rows
- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `9dc2160a57fc`

## Against the baselines (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| lightgbm | 0.7321 | 0.7320 | 0.7778 | 0.6866 | 1.0310 | -0.0241 |
| seasonal_mean | 0.8347 | 0.8524 | 0.8511 | 0.8006 | 1.0542 | -0.0316 |
| seasonal_naive | 1.0424 | 1.0496 | 1.0093 | 1.0683 | 1.2073 | -0.0849 |
| tsb | 1.0691 | 1.0477 | 1.0617 | 1.0978 | 1.0190 | -0.0249 |
| croston_sba | 1.0759 | 1.0650 | 1.0513 | 1.1115 | 1.0666 | -0.0368 |
| moving_average | 1.0780 | 1.0664 | 1.0652 | 1.1026 | 1.0216 | -0.0316 |
| ses | 1.0786 | 1.0413 | 1.0773 | 1.1174 | 1.0335 | -0.0069 |
| empirical_quantiles | 1.0876 | 1.1056 | 1.0660 | 1.0913 | 1.0289 | -0.0519 |
| naive | 1.5732 | 1.5802 | 1.7812 | 1.3581 | 1.3616 | 0.2337 |

Baseline rows come from the saved Phase 5 report: same windows, same scorer.

## RMSSE per aggregation level (mean over validation windows)

| model | total | state_id | store_id | cat_id | dept_id | state_id+cat_id | state_id+dept_id | store_id+cat_id | store_id+dept_id | item_id | item_id+state_id | unique_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm | 0.4957 | 0.6059 | 0.7710 | 0.5744 | 0.6491 | 0.6870 | 0.7351 | 0.8205 | 0.8533 | 0.8623 | 0.8660 | 0.8652 |
| seasonal_mean | 0.6584 | 0.7365 | 0.8463 | 0.7158 | 0.8036 | 0.7978 | 0.8441 | 0.8960 | 0.9244 | 0.9254 | 0.9333 | 0.9344 |
| tsb | 1.2312 | 1.1947 | 1.1383 | 1.1726 | 1.1528 | 1.1314 | 1.0871 | 1.0645 | 1.0210 | 0.8780 | 0.8793 | 0.8781 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=37) | intermittent (n=1,134) | lumpy (n=260) | smooth (n=89) |
|---|---|---|---|---|
| lightgbm | 0.6451 | 0.7082 | 0.6440 | 0.6964 |

## Feature importance (share of total split gain, mean over windows)

| feature | mean gain share |
|---|---|
| roll_mean_56 | 0.5827 |
| roll_mean_28 | 0.1639 |
| roll_std_56 | 0.0859 |
| roll_mean_7 | 0.0255 |
| wd_mean_4w | 0.0182 |
| price | 0.0148 |
| lag_364 | 0.0133 |
| store_id | 0.0112 |
| dept_id | 0.0108 |
| days_since_sale | 0.0106 |
| age_days | 0.0104 |
| doy | 0.0098 |
| yoy_ratio | 0.0081 |
| dow | 0.0064 |
| roll_std_28 | 0.0053 |

Time per window: features 49.1s, fit 228.0s.
