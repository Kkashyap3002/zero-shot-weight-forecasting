# dlinear: electricity (daily)

Validation windows only; the test window stays locked until Phase 10.
Settings were fixed before this run (no tuning on these windows).

- settings: lookback 546, weighting level, kernel 25, batch 1024, lr 0.001 halved every epoch, at most 10 epochs, patience 3, refit True, seed 42
- dataset_version: `electricity-raw-dd81e1381728`
- config_hash: `b3a842961203`

## Against the earlier models (lower WRMSSE is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias |
|---|---|---|---|---|---|---|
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

Other rows come from saved reports (Phase 5 baselines, Phase 6 LightGBM, step 7a linear_ridge): same windows, same scorer.

## Training, and the gap to the closed-form optimum

Losses are the weighted mean squared error on the mean-scaled scale over the training
windows. The closed-form loss is the lowest any linear map (so any DLinear) can reach
on those windows; the gap is how far above it training ended.

| window | training windows | holdout windows | epochs run | best epoch | best holdout loss | train loss (DLinear) | train loss (closed form) | gap % | seconds |
|---|---|---|---|---|---|---|---|---|---|
| val_3 | 243655.0000 | 368.0000 | 7.0000 | 4.0000 | 0.0120 | 0.0124 | 0.0101 | 22.6888 | 102.3384 |
| val_2 | 244758.0000 | 369.0000 | 8.0000 | 5.0000 | 0.0099 | 0.0115 | 0.0096 | 20.4011 | 134.8057 |
| val_1 | 245850.0000 | 369.0000 | 9.0000 | 6.0000 | 0.0125 | 0.0112 | 0.0095 | 18.1028 | 125.4056 |

## RMSSE per aggregation level (mean over validation windows)

| model | total | unique_id |
|---|---|---|
| dlinear | 1.3861 | 1.2459 |
| linear_ridge | 1.4544 | 1.2761 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=11) | intermittent (n=2) | smooth (n=357) |
|---|---|---|---|
| dlinear | 0.8023 | 0.8940 | 0.9259 |

## Weight on each input week (DLinear collapsed to one linear map)

| input | val_3 | val_2 | val_1 |
|---|---|---|---|
| week 1 | 0.3168 | 0.2976 | 0.2775 |
| week 2 | 0.0578 | 0.0744 | 0.0597 |
| week 3 | 0.1075 | 0.1264 | 0.0954 |
| week 4 | 0.1046 | 0.1163 | 0.1249 |
| week 5 | 0.0498 | 0.0620 | 0.0526 |
| week 6 | 0.0206 | 0.0446 | 0.0580 |
| week 7 | 0.0120 | 0.0116 | 0.0376 |
| week 8 | 0.0306 | 0.0151 | 0.0395 |
| older | 0.2756 | 0.2351 | 0.2471 |
| intercept | 0.0092 | 0.0092 | 0.0095 |
