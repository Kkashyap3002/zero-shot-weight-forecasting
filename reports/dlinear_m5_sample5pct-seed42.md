# dlinear: m5 (sample5pct-seed42)

Validation windows only; the test window stays locked until Phase 10.
Settings were fixed before this run (no tuning on these windows).

- settings: lookback 728, weighting level, kernel 25, batch 1024, lr 0.001 halved every epoch, at most 10 epochs, patience 3, refit True, seed 42
- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `b3a842961203`

## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| lightgbm_tuned | 0.7201 | 0.7149 | 0.7684 | 0.6769 | 1.0286 | -0.0176 |
| lightgbm | 0.7321 | 0.7320 | 0.7778 | 0.6866 | 1.0310 | -0.0241 |
| linear_ridge | 0.8242 | 0.8469 | 0.8152 | 0.8106 | 0.9968 | -0.0582 |
| seasonal_mean | 0.8347 | 0.8524 | 0.8511 | 0.8006 | 1.0542 | -0.0316 |
| dlinear | 0.8494 | 0.8626 | 0.8392 | 0.8464 | 0.9950 | -0.0761 |
| seasonal_naive | 1.0424 | 1.0496 | 1.0093 | 1.0683 | 1.2073 | -0.0849 |
| tsb | 1.0691 | 1.0477 | 1.0617 | 1.0978 | 1.0190 | -0.0249 |
| croston_sba | 1.0759 | 1.0650 | 1.0513 | 1.1115 | 1.0666 | -0.0368 |
| moving_average | 1.0780 | 1.0664 | 1.0652 | 1.1026 | 1.0216 | -0.0316 |
| ses | 1.0786 | 1.0413 | 1.0773 | 1.1174 | 1.0335 | -0.0069 |
| empirical_quantiles | 1.0876 | 1.1056 | 1.0660 | 1.0913 | 1.0289 | -0.0519 |
| naive | 1.5732 | 1.5802 | 1.7812 | 1.3581 | 1.3616 | 0.2337 |

Other rows come from saved reports (Phase 5 baselines, Phase 6 LightGBM, step 7a linear_ridge): same windows, same scorer.

## Training, and the gap to the closed-form optimum

Losses are the weighted mean squared error on the mean-scaled scale over the training
windows. The closed-form loss is the lowest any linear map (so any DLinear) can reach
on those windows; the gap is how far above it training ended.

| window | training windows | holdout windows | epochs run | best epoch | best holdout loss | train loss (DLinear) | train loss (closed form) | gap % | seconds |
|---|---|---|---|---|---|---|---|---|---|
| val_3 | 1017273.0000 | 1517.0000 | 9.0000 | 6.0000 | 1.9628 | 1.6691 | 1.6686 | 0.0333 | 624.4609 |
| val_2 | 1023117.0000 | 1518.0000 | 8.0000 | 5.0000 | 1.8245 | 1.6724 | 1.6706 | 0.1030 | 655.1604 |
| val_1 | 1028568.0000 | 1520.0000 | 7.0000 | 4.0000 | 2.0826 | 1.6889 | 1.6866 | 0.1405 | 472.0411 |

## RMSSE per aggregation level (mean over validation windows)

| model | total | state_id | store_id | cat_id | dept_id | state_id+cat_id | state_id+dept_id | store_id+cat_id | store_id+dept_id | item_id | item_id+state_id | unique_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dlinear | 0.8009 | 0.8284 | 0.8913 | 0.8207 | 0.8402 | 0.8529 | 0.8541 | 0.8930 | 0.8888 | 0.8381 | 0.8418 | 0.8424 |
| lightgbm_tuned | 0.4767 | 0.5825 | 0.7559 | 0.5561 | 0.6432 | 0.6639 | 0.7217 | 0.8061 | 0.8427 | 0.8616 | 0.8651 | 0.8651 |
| linear_ridge | 0.7384 | 0.7881 | 0.8656 | 0.7701 | 0.7995 | 0.8231 | 0.8330 | 0.8767 | 0.8791 | 0.8361 | 0.8402 | 0.8408 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=37) | intermittent (n=1,134) | lumpy (n=260) | smooth (n=89) |
|---|---|---|---|---|
| dlinear | 0.6053 | 0.7083 | 0.6372 | 0.6899 |

## Weight on each input week (DLinear collapsed to one linear map)

| input | val_3 | val_2 | val_1 |
|---|---|---|---|
| week 1 | 0.3135 | 0.3172 | 0.3162 |
| week 2 | 0.1510 | 0.1516 | 0.1512 |
| week 3 | 0.0905 | 0.0931 | 0.0893 |
| week 4 | 0.0552 | 0.0579 | 0.0554 |
| week 5 | 0.0333 | 0.0364 | 0.0343 |
| week 6 | 0.0267 | 0.0305 | 0.0255 |
| week 7 | 0.0216 | 0.0216 | 0.0206 |
| week 8 | 0.0177 | 0.0160 | 0.0148 |
| older | 0.2745 | 0.2446 | 0.2800 |
| intercept | 0.0071 | 0.0071 | 0.0071 |
