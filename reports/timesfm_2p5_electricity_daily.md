# timesfm_2p5: electricity (daily)

Validation windows only; the test window stays locked until Phase 10.
Zero-shot: nothing was trained or tuned on these windows.

**Possibly memorised (D-051):** TimesFM's pretraining data includes an hourly version of the UCI electricity data, so these scores support no claim.

- checkpoint: `google/timesfm-2.5-200m-pytorch` (Apache-2.0 weights)
- context: last 1024 days per series; forecasts clipped at 0
- `timesfm_2p5` = mean forecast (scored); `timesfm_2p5_median` = the model's own point forecast (median)
- dataset_version: `electricity-raw-dd81e1381728`
- config_hash: `eec2ec77ec86`

## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
| timesfm_3p0 | 1.1911 | 1.2013 | 1.6913 | 0.6807 | 962.8305 | 75.4638 |
| timesfm_3p0_median | 1.1913 | 1.1927 | 1.7082 | 0.6728 | 961.9772 | 61.8884 |
| timesfm_2p5_median | 1.1954 | 1.2540 | 1.6579 | 0.6744 | 961.8486 | 138.0586 |
| timesfm_2p5 | 1.2040 | 1.2528 | 1.6470 | 0.7123 | 966.9026 | 160.0599 |
| dlinear | 1.3160 | 1.1609 | 1.7445 | 1.0426 | 1117.0579 | 157.7994 |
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

## RMSSE per aggregation level (mean over validation windows)

| model | total | unique_id |
|---|---|---|
| timesfm_2p5 | 1.3059 | 1.1022 |
| timesfm_3p0 | 1.2928 | 1.0894 |
| timesfm_3p0_median | 1.2923 | 1.0902 |

## 80% interval (quantiles 0.1 to 0.9) on item x store rows, nominal coverage 0.80

| forecast | coverage val_3 | width val_3 | coverage val_2 | width val_2 | coverage val_1 | width val_1 |
|---|---|---|---|---|---|---|
| timesfm_2p5 | 0.8448 | 3057.4666 | 0.7383 | 2753.0008 | 0.8277 | 2650.0915 |
| timesfm_2p5_median | 0.8448 | 3057.4666 | 0.7383 | 2753.0008 | 0.8277 | 2650.0915 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=11) | intermittent (n=2) | smooth (n=357) |
|---|---|---|---|
| timesfm_2p5 | 0.3674 | 0.2211 | 0.7823 |
| timesfm_2p5_median | 0.2960 | 0.0120 | 0.7757 |

Forecast minutes per window: val_3 5.7, val_2 5.1, val_1 4.3 (0 or old values mean the window came from the cache).
