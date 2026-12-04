# linear_ridge: m5 (sample5pct-seed42)

Validation windows only; the test window stays locked until Phase 10.

- chosen setting: L=728, weighting=level, alpha=1e-05 (best mean WRMSSE on val_3, val_2)
- held-out window(s), not used to choose: val_1
- note: lookback 728 is at the edge of the grid (224, 364, 546, 728)
- note: alpha 1e-05 is at the edge of the grid (1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `cac2da6e487a`

## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| lightgbm_tuned | 0.7201 | 0.7149 | 0.7684 | 0.6769 | 1.0286 | -0.0176 |
| lightgbm | 0.7321 | 0.7320 | 0.7778 | 0.6866 | 1.0310 | -0.0241 |
| linear_ridge | 0.8242 | 0.8469 | 0.8152 | 0.8106 | 0.9968 | -0.0582 |
| seasonal_mean | 0.8347 | 0.8524 | 0.8511 | 0.8006 | 1.0542 | -0.0316 |
| seasonal_naive | 1.0424 | 1.0496 | 1.0093 | 1.0683 | 1.2073 | -0.0849 |
| tsb | 1.0691 | 1.0477 | 1.0617 | 1.0978 | 1.0190 | -0.0249 |
| croston_sba | 1.0759 | 1.0650 | 1.0513 | 1.1115 | 1.0666 | -0.0368 |
| moving_average | 1.0780 | 1.0664 | 1.0652 | 1.1026 | 1.0216 | -0.0316 |
| ses | 1.0786 | 1.0413 | 1.0773 | 1.1174 | 1.0335 | -0.0069 |
| empirical_quantiles | 1.0876 | 1.1056 | 1.0660 | 1.0913 | 1.0289 | -0.0519 |
| naive | 1.5732 | 1.5802 | 1.7812 | 1.3581 | 1.3616 | 0.2337 |

Other rows come from saved reports (Phase 5 baselines, Phase 6 LightGBM): same windows, same scorer.

## RMSSE per aggregation level (mean over validation windows)

| model | total | state_id | store_id | cat_id | dept_id | state_id+cat_id | state_id+dept_id | store_id+cat_id | store_id+dept_id | item_id | item_id+state_id | unique_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear_ridge | 0.7384 | 0.7881 | 0.8656 | 0.7701 | 0.7995 | 0.8231 | 0.8330 | 0.8767 | 0.8791 | 0.8361 | 0.8402 | 0.8408 |
| lightgbm_tuned | 0.4767 | 0.5825 | 0.7559 | 0.5561 | 0.6432 | 0.6639 | 0.7217 | 0.8061 | 0.8427 | 0.8616 | 0.8651 | 0.8651 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=37) | intermittent (n=1,134) | lumpy (n=260) | smooth (n=89) |
|---|---|---|---|---|
| linear_ridge | 0.5998 | 0.7088 | 0.6364 | 0.6865 |

## Grid on val_3, val_2 (top 10 of 28; all rows in the CSV)

| lookback | weighting | alpha | wrmsse_val_3 | wrmsse_val_2 | wrmsse_mean |
|---|---|---|---|---|---|
| 728 | level | 0.0000 | 0.8469 | 0.8152 | 0.8311 |
| 728 | level | 0.0001 | 0.8469 | 0.8152 | 0.8311 |
| 728 | level | 0.0010 | 0.8469 | 0.8152 | 0.8311 |
| 728 | level | 0.0100 | 0.8473 | 0.8155 | 0.8314 |
| 728 | level | 0.1000 | 0.8506 | 0.8178 | 0.8342 |
| 546 | level | 0.0000 | 0.8512 | 0.8194 | 0.8353 |
| 546 | level | 0.0001 | 0.8512 | 0.8194 | 0.8353 |
| 546 | level | 0.0010 | 0.8513 | 0.8195 | 0.8354 |
| 546 | level | 0.0100 | 0.8516 | 0.8197 | 0.8357 |
| 546 | level | 0.1000 | 0.8552 | 0.8224 | 0.8388 |

## Weight on each input week (sum of weights, mean over the 28 forecast days)

Inputs are divided by their mean, so a week whose weights sum to 0.5 contributes about
half of the forecast level. Week 1 is the week just before the origin.

| input | val_3 | val_2 | val_1 |
|---|---|---|---|
| week 1 | 0.3047 | 0.3054 | 0.3069 |
| week 2 | 0.1420 | 0.1417 | 0.1420 |
| week 3 | 0.0817 | 0.0824 | 0.0806 |
| week 4 | 0.0463 | 0.0469 | 0.0469 |
| week 5 | 0.0244 | 0.0260 | 0.0256 |
| week 6 | 0.0189 | 0.0200 | 0.0184 |
| week 7 | 0.0128 | 0.0128 | 0.0126 |
| week 8 | 0.0086 | 0.0070 | 0.0075 |
| older | -0.6394 | -0.6422 | -0.6405 |
| intercept | 1.0006 | 1.0017 | 1.0038 |

Fit time per window: 82.6s.
