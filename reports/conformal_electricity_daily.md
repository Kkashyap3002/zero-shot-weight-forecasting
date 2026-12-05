# Conformal quantiles: electricity (daily)

Saved validation forecasts turned into the 9 M5 quantiles with offsets learned from earlier windows' residuals, scored on val_1, val_2 (val_3 has no earlier window). Each entry shows its lowest-WSPL combination (D-058); `native` is the model's own quantiles, unchanged. Lower WSPL is better; coverage should match the nominal level.

- dataset_version: `electricity-raw-dd81e1381728`
- config_hash: `fb257af02884`

## Chosen combinations (mean over windows)

| entry | scale | grouping | calibration | wspl | coverage_50 | width_50 | coverage_67 | width_67 | coverage_95 | width_95 | coverage_99 | width_99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| timesfm_2p5 / cqr | mean | none | all | 0.3456 | 0.4586 | 1309.1263 | 0.6277 | 1931.2632 | 0.9355 | 4302.1677 | 0.9846 | 8826.4210 |
| timesfm_3p0 / cqr | mean | none | all | 0.3609 | 0.4453 | 1225.8339 | 0.6173 | 1821.8647 | 0.9322 | 4042.2273 | 0.9847 | 8368.8500 |
| timesfm_2p5 / point | mean | none | all | 0.3652 | 0.4438 | 1232.3756 | 0.6127 | 1878.0233 | 0.9370 | 6444.4368 | 0.9862 | 16580.4982 |
| timesfm_3p0 / point | mean | none | all | 0.3755 | 0.4408 | 1164.9317 | 0.6118 | 1785.8405 | 0.9398 | 6278.5301 | 0.9863 | 17573.7989 |
| dlinear / point | mean | none | all | 0.4309 | 0.4347 | 1500.8895 | 0.6147 | 2295.8493 | 0.9542 | 10279.8252 | 0.9873 | 24899.0874 |
| linear_ridge / point | mean | none | last | 0.4703 | 0.4705 | 1791.5657 | 0.6440 | 2781.8285 | 0.9535 | 13852.1968 | 0.9871 | 26449.9704 |
| lightgbm / point | mean | none | all | 0.4828 | 0.4492 | 1660.9626 | 0.6233 | 2550.6196 | 0.9477 | 10218.0776 | 0.9862 | 24086.5757 |
| seasonal_mean / point | mean | none | all | 0.6198 | 0.4347 | 1661.2389 | 0.6194 | 2573.9075 | 0.9621 | 10943.8202 | 0.9923 | 29144.0138 |
| empirical_quantiles / cqr | mean | none | last | 0.7463 | 0.3847 | 2565.8345 | 0.5533 | 3678.6339 | 0.9201 | 7884.0805 | 0.9874 | 12944.3166 |
| empirical_quantiles / point | mean | none | last | 0.7983 | 0.4134 | 2025.6069 | 0.5936 | 3195.4619 | 0.9484 | 14195.6060 | 0.9894 | 32439.5095 |
| empirical_quantiles / native | - | - | - | 1.0249 | 0.2429 | 2073.4066 | 0.3372 | 2891.9887 | 0.6485 | 5591.4052 | 0.7539 | 6549.8444 |

## WSPL per window

| entry | val_1 | val_2 |
|---|---|---|
| dlinear / point | 0.3827 | 0.4792 |
| empirical_quantiles / cqr | 0.8056 | 0.6870 |
| empirical_quantiles / native | 1.0980 | 0.9518 |
| empirical_quantiles / point | 0.8306 | 0.7661 |
| lightgbm / point | 0.4465 | 0.5192 |
| linear_ridge / point | 0.4758 | 0.4649 |
| seasonal_mean / point | 0.7037 | 0.5360 |
| timesfm_2p5 / cqr | 0.2405 | 0.4507 |
| timesfm_2p5 / point | 0.2677 | 0.4627 |
| timesfm_3p0 / cqr | 0.2385 | 0.4834 |
| timesfm_3p0 / point | 0.2623 | 0.4886 |

## Share of actuals at or below each quantile (ideal: the level)

| entry | 0.005 | 0.025 | 0.165 | 0.25 | 0.5 | 0.75 | 0.835 | 0.975 | 0.995 |
|---|---|---|---|---|---|---|---|---|---|
| timesfm_2p5 / cqr | 0.0082 | 0.0213 | 0.1632 | 0.2438 | 0.4762 | 0.6990 | 0.7863 | 0.9522 | 0.9881 |
| timesfm_3p0 / cqr | 0.0086 | 0.0231 | 0.1684 | 0.2546 | 0.4843 | 0.6985 | 0.7825 | 0.9506 | 0.9885 |
| timesfm_2p5 / point | 0.0069 | 0.0231 | 0.1682 | 0.2490 | 0.4792 | 0.6919 | 0.7800 | 0.9585 | 0.9913 |
| timesfm_3p0 / point | 0.0060 | 0.0204 | 0.1683 | 0.2554 | 0.4802 | 0.6955 | 0.7794 | 0.9588 | 0.9910 |
| dlinear / point | 0.0089 | 0.0228 | 0.1931 | 0.2962 | 0.5317 | 0.7280 | 0.8050 | 0.9742 | 0.9924 |
| linear_ridge / point | 0.0112 | 0.0261 | 0.1846 | 0.2882 | 0.5541 | 0.7559 | 0.8259 | 0.9765 | 0.9939 |
| lightgbm / point | 0.0103 | 0.0259 | 0.1538 | 0.2329 | 0.4583 | 0.6794 | 0.7744 | 0.9704 | 0.9923 |
| seasonal_mean / point | 0.0066 | 0.0212 | 0.1761 | 0.2869 | 0.5371 | 0.7183 | 0.7921 | 0.9799 | 0.9949 |
| empirical_quantiles / cqr | 0.0102 | 0.0228 | 0.2413 | 0.3510 | 0.5678 | 0.7309 | 0.7899 | 0.9382 | 0.9929 |
| empirical_quantiles / point | 0.0079 | 0.0277 | 0.1910 | 0.3068 | 0.5608 | 0.7175 | 0.7819 | 0.9734 | 0.9941 |
| empirical_quantiles / native | 0.1771 | 0.2581 | 0.4827 | 0.5411 | 0.6811 | 0.7787 | 0.8145 | 0.9013 | 0.9255 |

## What scaling and grouping add (point base, mean WSPL over all models)

| scale | day | none | week |
|---|---|---|---|
| mean | 0.5527 | 0.5101 | 0.5329 |
| none | 0.8398 | 0.8442 | 0.8550 |
| sqrt_mean | 0.7390 | 0.7499 | 0.7597 |
