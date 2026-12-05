# timesfm_3p0_cov: m5 (sample5pct-seed42)

Validation windows only; the test window stays locked until Phase 10.
Zero-shot: nothing was trained or tuned on these windows.

- checkpoint: `google/timesfm-3.0-pytorch` (TimesFM Non-Commercial License v1.0 (benchmarking allowed, production use not))
- context: last 1024 days per series; forecasts clipped at 0
- `timesfm_3p0_cov` = mean forecast (scored); `timesfm_3p0_cov_median` = the model's own point forecast (median)
- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `eec2ec77ec86`

## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| lightgbm_tuned | 0.7201 | 0.7149 | 0.7684 | 0.6769 | 1.0286 | -0.0176 |
| lightgbm | 0.7321 | 0.7320 | 0.7778 | 0.6866 | 1.0310 | -0.0241 |
| linear_ridge | 0.8242 | 0.8469 | 0.8152 | 0.8106 | 0.9968 | -0.0582 |
| seasonal_mean | 0.8347 | 0.8524 | 0.8511 | 0.8006 | 1.0542 | -0.0316 |
| dlinear | 0.8494 | 0.8626 | 0.8392 | 0.8464 | 0.9950 | -0.0761 |
| timesfm_3p0 | 0.8956 | 0.9367 | 0.8568 | 0.8935 | 0.9701 | -0.1160 |
| timesfm_2p5 | 0.8976 | 0.9326 | 0.8606 | 0.8997 | 0.9676 | -0.1199 |
| timesfm_3p0_cov | 0.9073 | 0.9561 | 0.8420 | 0.9238 | 0.9596 | -0.1337 |
| seasonal_naive | 1.0424 | 1.0496 | 1.0093 | 1.0683 | 1.2073 | -0.0849 |
| tsb | 1.0691 | 1.0477 | 1.0617 | 1.0978 | 1.0190 | -0.0249 |
| croston_sba | 1.0759 | 1.0650 | 1.0513 | 1.1115 | 1.0666 | -0.0368 |
| moving_average | 1.0780 | 1.0664 | 1.0652 | 1.1026 | 1.0216 | -0.0316 |
| ses | 1.0786 | 1.0413 | 1.0773 | 1.1174 | 1.0335 | -0.0069 |
| empirical_quantiles | 1.0876 | 1.1056 | 1.0660 | 1.0913 | 1.0289 | -0.0519 |
| timesfm_3p0_median | 1.3855 | 1.4762 | 1.2859 | 1.3942 | 0.9112 | -0.3568 |
| timesfm_3p0_cov_median | 1.4488 | 1.5281 | 1.3320 | 1.4864 | 0.9075 | -0.3796 |
| timesfm_2p5_median | 1.5506 | 1.6454 | 1.4424 | 1.5641 | 0.9065 | -0.4194 |
| naive | 1.5732 | 1.5802 | 1.7812 | 1.3581 | 1.3616 | 0.2337 |

## RMSSE per aggregation level (mean over validation windows)

| model | total | state_id | store_id | cat_id | dept_id | state_id+cat_id | state_id+dept_id | store_id+cat_id | store_id+dept_id | item_id | item_id+state_id | unique_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| timesfm_3p0_cov | 0.9738 | 0.9454 | 0.9501 | 0.9464 | 0.9309 | 0.9212 | 0.8953 | 0.9117 | 0.8931 | 0.8380 | 0.8409 | 0.8409 |
| lightgbm_tuned | 0.4767 | 0.5825 | 0.7559 | 0.5561 | 0.6432 | 0.6639 | 0.7217 | 0.8061 | 0.8427 | 0.8616 | 0.8651 | 0.8651 |
| timesfm_2p5 | 0.9352 | 0.9248 | 0.9465 | 0.9262 | 0.9117 | 0.9184 | 0.8936 | 0.9244 | 0.9037 | 0.8267 | 0.8298 | 0.8306 |

## 80% interval (quantiles 0.1 to 0.9) on item x store rows, nominal coverage 0.80

| forecast | coverage val_3 | width val_3 | coverage val_2 | width val_2 | coverage val_1 | width val_1 |
|---|---|---|---|---|---|---|
| timesfm_3p0_cov | 0.8679 | 2.8320 | 0.8726 | 2.8971 | 0.8653 | 2.9447 |
| timesfm_3p0_cov_median | 0.8679 | 2.8320 | 0.8726 | 2.8971 | 0.8653 | 2.9447 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=37) | intermittent (n=1,134) | lumpy (n=260) | smooth (n=89) |
|---|---|---|---|---|
| timesfm_3p0_cov | 0.5929 | 0.7070 | 0.6281 | 0.6766 |
| timesfm_3p0_cov_median | 0.6043 | 0.7580 | 0.6524 | 0.6870 |

Forecast minutes per window: val_3 165.3, val_2 139.5, val_1 66.0 (0 or old values mean the window came from the cache).
