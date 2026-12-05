# Conformal quantiles: m5 (sample5pct-seed42)

Saved validation forecasts turned into the 9 M5 quantiles with offsets learned from earlier windows' residuals, scored on val_1, val_2 (val_3 has no earlier window). Each entry shows its lowest-WSPL combination (D-058); `native` is the model's own quantiles, unchanged. Lower WSPL is better; coverage should match the nominal level.

- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `fb257af02884`

## Chosen combinations (mean over windows)

| entry | scale | grouping | calibration | wspl | coverage_50 | width_50 | coverage_67 | width_67 | coverage_95 | width_95 | coverage_99 | width_99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| timesfm_3p0_cov / cqr | none | none | last | 0.2504 | 0.5452 | 1.4877 | 0.7362 | 2.2242 | 0.9502 | 4.4392 | 0.9890 | 7.3207 |
| timesfm_2p5 / cqr | none | day | all | 0.2509 | 0.5761 | 1.4426 | 0.7028 | 2.1499 | 0.9476 | 4.4114 | 0.9885 | 7.7023 |
| timesfm_3p0 / cqr | none | none | last | 0.2509 | 0.5461 | 1.5225 | 0.7253 | 2.2650 | 0.9504 | 4.4769 | 0.9893 | 7.3794 |
| empirical_quantiles / cqr | none | week | all | 0.2609 | 0.7875 | 1.3724 | 0.8463 | 1.9979 | 0.9806 | 5.1724 | 0.9943 | 8.0229 |
| ens_lgbm_tfm3 / point | sqrt_mean | day | all | 0.2610 | 0.5013 | 1.1031 | 0.6729 | 1.8037 | 0.9518 | 5.0941 | 0.9910 | 11.1131 |
| linear_ridge / point | sqrt_mean | day | all | 0.2613 | 0.5065 | 1.0920 | 0.6817 | 1.8203 | 0.9494 | 5.1537 | 0.9906 | 11.0996 |
| empirical_quantiles / native | - | - | - | 0.2617 | 0.7875 | 1.3724 | 0.8463 | 1.9979 | 0.9583 | 4.1724 | 0.9723 | 5.2729 |
| timesfm_2p5 / point | sqrt_mean | day | all | 0.2617 | 0.4995 | 1.0652 | 0.6756 | 1.7863 | 0.9497 | 5.1149 | 0.9905 | 11.0663 |
| dlinear / point | sqrt_mean | day | all | 0.2618 | 0.5075 | 1.0933 | 0.6823 | 1.8188 | 0.9498 | 5.1534 | 0.9905 | 11.0890 |
| timesfm_3p0 / point | sqrt_mean | day | all | 0.2648 | 0.5013 | 1.0568 | 0.6714 | 1.7681 | 0.9510 | 5.1937 | 0.9898 | 11.3680 |
| timesfm_3p0_cov / point | sqrt_mean | day | all | 0.2649 | 0.5000 | 1.0277 | 0.6750 | 1.7561 | 0.9518 | 5.2081 | 0.9902 | 11.3294 |
| lightgbm_tuned / point | sqrt_mean | day | all | 0.2656 | 0.5073 | 1.1470 | 0.6750 | 1.8477 | 0.9538 | 5.0788 | 0.9922 | 10.9014 |
| lightgbm / point | sqrt_mean | none | all | 0.2674 | 0.5084 | 1.1471 | 0.6741 | 1.8445 | 0.9548 | 5.1199 | 0.9920 | 10.4490 |
| empirical_quantiles / point | sqrt_mean | day | all | 0.2775 | 0.4894 | 1.0795 | 0.6626 | 1.8132 | 0.9486 | 5.3395 | 0.9919 | 11.5965 |
| seasonal_mean / point | sqrt_mean | none | last | 0.2952 | 0.4950 | 0.9946 | 0.6704 | 1.8234 | 0.9544 | 5.5882 | 0.9914 | 11.1000 |

## WSPL per window

| entry | val_1 | val_2 |
|---|---|---|
| dlinear / point | 0.2556 | 0.2680 |
| empirical_quantiles / cqr | 0.2521 | 0.2696 |
| empirical_quantiles / native | 0.2529 | 0.2705 |
| empirical_quantiles / point | 0.2656 | 0.2894 |
| ens_lgbm_tfm3 / point | 0.2544 | 0.2676 |
| lightgbm / point | 0.2639 | 0.2708 |
| lightgbm_tuned / point | 0.2607 | 0.2704 |
| linear_ridge / point | 0.2546 | 0.2679 |
| seasonal_mean / point | 0.2808 | 0.3096 |
| timesfm_2p5 / cqr | 0.2451 | 0.2567 |
| timesfm_2p5 / point | 0.2549 | 0.2686 |
| timesfm_3p0 / cqr | 0.2451 | 0.2567 |
| timesfm_3p0 / point | 0.2568 | 0.2729 |
| timesfm_3p0_cov / cqr | 0.2447 | 0.2560 |
| timesfm_3p0_cov / point | 0.2566 | 0.2732 |

## Share of actuals at or below each quantile (ideal: the level)

| entry | 0.005 | 0.025 | 0.165 | 0.25 | 0.5 | 0.75 | 0.835 | 0.975 | 0.995 |
|---|---|---|---|---|---|---|---|---|---|
| timesfm_3p0_cov / cqr | 0.5650 | 0.5664 | 0.5718 | 0.5818 | 0.6540 | 0.7920 | 0.8617 | 0.9760 | 0.9950 |
| timesfm_2p5 / cqr | 0.5648 | 0.5657 | 0.5704 | 0.5796 | 0.6458 | 0.7708 | 0.8456 | 0.9757 | 0.9951 |
| timesfm_3p0 / cqr | 0.5648 | 0.5661 | 0.5713 | 0.5811 | 0.6551 | 0.7949 | 0.8641 | 0.9763 | 0.9950 |
| empirical_quantiles / cqr | 0.5642 | 0.5658 | 0.5871 | 0.6053 | 0.6991 | 0.8309 | 0.8710 | 0.9838 | 0.9961 |
| ens_lgbm_tfm3 / point | 0.5633 | 0.5685 | 0.5875 | 0.5970 | 0.6244 | 0.7563 | 0.8409 | 0.9776 | 0.9958 |
| linear_ridge / point | 0.5631 | 0.5684 | 0.5881 | 0.5984 | 0.6307 | 0.7537 | 0.8415 | 0.9775 | 0.9957 |
| empirical_quantiles / native | 0.5642 | 0.5658 | 0.5871 | 0.6053 | 0.6991 | 0.8309 | 0.8710 | 0.9614 | 0.9741 |
| timesfm_2p5 / point | 0.5640 | 0.5694 | 0.5877 | 0.5988 | 0.6325 | 0.7545 | 0.8410 | 0.9778 | 0.9959 |
| dlinear / point | 0.5631 | 0.5684 | 0.5872 | 0.5972 | 0.6294 | 0.7531 | 0.8409 | 0.9775 | 0.9957 |
| timesfm_3p0 / point | 0.5644 | 0.5701 | 0.5891 | 0.5992 | 0.6355 | 0.7558 | 0.8413 | 0.9777 | 0.9959 |
| timesfm_3p0_cov / point | 0.5645 | 0.5704 | 0.5919 | 0.6043 | 0.6401 | 0.7555 | 0.8416 | 0.9780 | 0.9959 |
| lightgbm_tuned / point | 0.5629 | 0.5672 | 0.5875 | 0.5966 | 0.6225 | 0.7558 | 0.8404 | 0.9777 | 0.9958 |
| lightgbm / point | 0.5630 | 0.5670 | 0.5882 | 0.5972 | 0.6228 | 0.7573 | 0.8413 | 0.9779 | 0.9956 |
| empirical_quantiles / point | 0.5634 | 0.5703 | 0.5948 | 0.6072 | 0.6416 | 0.7611 | 0.8450 | 0.9788 | 0.9961 |
| seasonal_mean / point | 0.5647 | 0.5701 | 0.5988 | 0.6168 | 0.7048 | 0.7497 | 0.8371 | 0.9803 | 0.9963 |

## What scaling and grouping add (point base, mean WSPL over all models)

| scale | day | none | week |
|---|---|---|---|
| mean | 0.3793 | 0.3733 | 0.3710 |
| none | 0.3021 | 0.3027 | 0.3027 |
| sqrt_mean | 0.2684 | 0.2686 | 0.2688 |
