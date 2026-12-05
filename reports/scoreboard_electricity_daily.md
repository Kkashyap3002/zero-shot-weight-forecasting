# Validation scoreboard: electricity (daily)

Every saved validation forecast, scored with the same scales and weights (M5: recent dollar sales). This table supersedes the per-model reports for comparisons (D-057).

- dataset_version: `electricity-raw-dd81e1381728`
- config_hash: `a3d5504abfa8`

## Mean over the validation windows

| model | wrmsse | bias | mae | rmsse_total | rmsse_unique_id | wrmsse_val_1 | wrmsse_val_2 | wrmsse_val_3 |
|---|---|---|---|---|---|---|---|---|
| timesfm_3p0 | 1.1911 | 75.4638 | 962.8305 | 1.2928 | 1.0894 | 0.6807 | 1.6913 | 1.2013 |
| timesfm_3p0_median | 1.1913 | 61.8884 | 961.9772 | 1.2923 | 1.0902 | 0.6728 | 1.7082 | 1.1927 |
| timesfm_2p5_median | 1.1954 | 138.0586 | 961.8486 | 1.2936 | 1.0972 | 0.6744 | 1.6579 | 1.2540 |
| timesfm_2p5 | 1.2040 | 160.0599 | 966.9026 | 1.3059 | 1.1022 | 0.7123 | 1.6470 | 1.2528 |
| dlinear | 1.3160 | 157.7994 | 1117.0579 | 1.3861 | 1.2459 | 1.0426 | 1.7445 | 1.1609 |
| linear_ridge | 1.3652 | 276.5088 | 1210.1074 | 1.4544 | 1.2761 | 1.4527 | 1.5351 | 1.1079 |
| lightgbm | 1.5165 | 190.4560 | 1293.8271 | 1.5895 | 1.4435 | 1.1046 | 1.8853 | 1.5595 |
| croston_sba | 1.7842 | 697.9563 | 1532.1139 | 1.9573 | 1.6110 | 1.6016 | 1.7093 | 2.0416 |
| naive | 1.9370 | 716.4780 | 1459.6253 | 2.2937 | 1.5803 | 1.0284 | 2.4017 | 2.3808 |
| ses | 1.9530 | 979.8456 | 1470.0451 | 2.2913 | 1.6148 | 1.1560 | 1.9651 | 2.7380 |
| seasonal_naive | 2.3729 | 1200.7036 | 1664.7404 | 2.8825 | 1.8632 | 2.1222 | 2.1829 | 2.8134 |
| tsb | 2.5424 | 1464.0238 | 1838.4998 | 3.0881 | 1.9967 | 2.4497 | 2.2237 | 2.9538 |
| seasonal_mean | 2.7626 | 1638.8364 | 1972.9542 | 3.3794 | 2.1457 | 2.9451 | 2.3635 | 2.9792 |
| moving_average | 2.7769 | 1638.8364 | 2015.5310 | 3.3832 | 2.1706 | 2.9412 | 2.4372 | 2.9523 |
| empirical_quantiles | 3.3983 | 2131.2877 | 2443.7644 | 4.2260 | 2.5705 | 3.8021 | 3.5100 | 2.8828 |

## RMSSE by aggregation level (mean over windows)

| model | total | unique_id |
|---|---|---|
| timesfm_3p0 | 1.2928 | 1.0894 |
| timesfm_3p0_median | 1.2923 | 1.0902 |
| timesfm_2p5_median | 1.2936 | 1.0972 |
| timesfm_2p5 | 1.3059 | 1.1022 |
| dlinear | 1.3861 | 1.2459 |
| linear_ridge | 1.4544 | 1.2761 |
| lightgbm | 1.5895 | 1.4435 |
| croston_sba | 1.9573 | 1.6110 |
| naive | 2.2937 | 1.5803 |
| ses | 2.2913 | 1.6148 |
| seasonal_naive | 2.8825 | 1.8632 |
| tsb | 3.0881 | 1.9967 |
| seasonal_mean | 3.3794 | 2.1457 |
| moving_average | 3.3832 | 2.1706 |
| empirical_quantiles | 4.2260 | 2.5705 |
