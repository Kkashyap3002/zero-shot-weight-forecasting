# Baselines: electricity (daily)

Validation windows only; the test window stays locked until Phase 10.

- val_3: trained to 2014-09-10, scored 2014-09-11 to 2014-10-08
- val_2: trained to 2014-10-08, scored 2014-10-09 to 2014-11-05
- val_1: trained to 2014-11-05, scored 2014-11-06 to 2014-12-03
- dataset_version: `electricity-raw-dd81e1381728`
- config_hash: `774111f01e91`
- models: `naive, seasonal_naive, moving_average, seasonal_mean, ses, croston_sba, tsb, empirical_quantiles`

## Headline (lower WRMSSE / WSPL is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias | WSPL | coverage 95% | seconds |
|---|---|---|---|---|---|---|---|---|---|
| croston_sba | 1.7842 | 2.0416 | 1.7093 | 1.6016 | 1532.1139 | 697.9563 |  |  | 0.2908 |
| naive | 1.9370 | 2.3808 | 2.4017 | 1.0284 | 1459.6253 | 716.4780 |  |  | 0.0272 |
| ses | 1.9530 | 2.7380 | 1.9651 | 1.1560 | 1470.0451 | 979.8456 |  |  | 0.2153 |
| seasonal_naive | 2.3729 | 2.8134 | 2.1829 | 2.1222 | 1664.7404 | 1200.7036 |  |  | 0.0351 |
| tsb | 2.5424 | 2.9538 | 2.2237 | 2.4497 | 1838.4998 | 1464.0238 |  |  | 0.2777 |
| seasonal_mean | 2.7626 | 2.9792 | 2.3635 | 2.9451 | 1972.9542 | 1638.8364 |  |  | 0.0307 |
| moving_average | 2.7769 | 2.9523 | 2.4372 | 2.9412 | 2015.5310 | 1638.8364 |  |  | 0.0295 |
| empirical_quantiles | 3.3983 | 2.8828 | 3.5100 | 3.8021 | 2443.7644 | 2131.2877 | 0.9882 | 0.6736 | 0.2534 |

WSPL and coverage exist only for `empirical_quantiles`; the point baselines get intervals in Phase 9.

## RMSSE per aggregation level (mean over validation windows)

| model | total | unique_id |
|---|---|---|
| croston_sba | 1.9573 | 1.6110 |
| naive | 2.2937 | 1.5803 |
| ses | 2.2913 | 1.6148 |
| seasonal_naive | 2.8825 | 1.8632 |
| tsb | 3.0881 | 1.9967 |
| seasonal_mean | 3.3794 | 2.1457 |
| moving_average | 3.3832 | 2.1706 |
| empirical_quantiles | 4.2260 | 2.5705 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=11) | intermittent (n=2) | smooth (n=357) |
|---|---|---|---|
| naive | 0.8766 | 0.0000 | 1.0130 |
| seasonal_naive | 0.5101 | 0.0000 | 1.0949 |
| moving_average | 1.0269 | 1.0140 | 1.1598 |
| seasonal_mean | 0.5589 | 1.0631 | 1.1278 |
| ses | 0.7933 | 0.0059 | 0.9783 |
| croston_sba | 0.8967 | 14.0633 | 1.0423 |
| tsb | 0.9511 | 0.4285 | 1.1113 |
| empirical_quantiles | 0.9933 | 1.4611 | 1.3339 |
