# linear_ridge: m5 (sample5pct-seed42)

Validation windows only; the test window stays locked until Phase 10.

- chosen setting: L=364, weighting=level, alpha=0.001 (best mean WRMSSE on val_3, val_2)
- held-out window(s), not used to choose: val_1
- note: lookback 364 is at the edge of the grid (56, 112, 224, 364)
- note: alpha 0.001 is at the edge of the grid (0.001, 0.01, 0.1, 1.0)
- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `742df50c9bac`

## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| lightgbm_tuned | 0.7201 | 0.7149 | 0.7684 | 0.6769 | 1.0286 | -0.0176 |
| lightgbm | 0.7321 | 0.7320 | 0.7778 | 0.6866 | 1.0310 | -0.0241 |
| seasonal_mean | 0.8347 | 0.8524 | 0.8511 | 0.8006 | 1.0542 | -0.0316 |
| linear_ridge | 0.8428 | 0.8550 | 0.8329 | 0.8405 | 0.9961 | -0.0522 |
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
| linear_ridge | 0.7747 | 0.8154 | 0.8832 | 0.8060 | 0.8333 | 0.8481 | 0.8552 | 0.8905 | 0.8885 | 0.8367 | 0.8405 | 0.8412 |
| lightgbm_tuned | 0.4767 | 0.5825 | 0.7559 | 0.5561 | 0.6432 | 0.6639 | 0.7217 | 0.8061 | 0.8427 | 0.8616 | 0.8651 | 0.8651 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=37) | intermittent (n=1,134) | lumpy (n=260) | smooth (n=89) |
|---|---|---|---|---|
| linear_ridge | 0.6143 | 0.7104 | 0.6354 | 0.6859 |

## Grid on val_3, val_2 (top 10 of 32; all rows in the CSV)

| lookback | weighting | alpha | wrmsse_val_3 | wrmsse_val_2 | wrmsse_mean |
|---|---|---|---|---|---|
| 364 | level | 0.0010 | 0.8550 | 0.8329 | 0.8439 |
| 364 | level | 0.0100 | 0.8554 | 0.8332 | 0.8443 |
| 364 | level | 0.1000 | 0.8594 | 0.8363 | 0.8478 |
| 224 | level | 0.0010 | 0.8689 | 0.8565 | 0.8627 |
| 224 | level | 0.0100 | 0.8694 | 0.8569 | 0.8631 |
| 224 | level | 0.1000 | 0.8737 | 0.8605 | 0.8671 |
| 364 | level | 1.0000 | 0.8929 | 0.8640 | 0.8785 |
| 224 | level | 1.0000 | 0.9093 | 0.8917 | 0.9005 |
| 112 | level | 0.0010 | 0.8987 | 0.9090 | 0.9038 |
| 112 | level | 0.0100 | 0.8992 | 0.9095 | 0.9044 |

## Weight on each input week (sum of weights, mean over the 28 forecast days)

Inputs are divided by their mean, so a week whose weights sum to 0.5 contributes about
half of the forecast level. Week 1 is the week just before the origin.

| input | val_3 | val_2 | val_1 |
|---|---|---|---|
| week 1 | 0.3383 | 0.3360 | 0.3427 |
| week 2 | 0.1378 | 0.1382 | 0.1362 |
| week 3 | 0.0714 | 0.0726 | 0.0706 |
| week 4 | 0.0353 | 0.0361 | 0.0364 |
| week 5 | 0.0112 | 0.0126 | 0.0122 |
| week 6 | 0.0069 | 0.0081 | 0.0060 |
| week 7 | 0.0025 | 0.0026 | 0.0018 |
| week 8 | -0.0013 | -0.0038 | -0.0038 |
| older | -0.6022 | -0.6025 | -0.6020 |
| intercept | 1.0049 | 1.0054 | 1.0071 |

Fit time per window: 34.9s.
