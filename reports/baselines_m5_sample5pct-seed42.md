# Baselines: m5 (sample5pct-seed42)

Validation windows only; the test window stays locked until Phase 10.

- val_3: trained to 2016-01-31, scored 2016-02-01 to 2016-02-28
- val_2: trained to 2016-02-28, scored 2016-02-29 to 2016-03-27
- val_1: trained to 2016-03-27, scored 2016-03-28 to 2016-04-24
- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `774111f01e91`
- models: `naive, seasonal_naive, moving_average, seasonal_mean, ses, croston_sba, tsb, empirical_quantiles`

## Headline (lower WRMSSE / WSPL is better; bias > 0 = forecasts too high)

| model | WRMSSE (mean) | WRMSSE val_3 | WRMSSE val_2 | WRMSSE val_1 | MAE | bias | WSPL | coverage 95% | seconds |
|---|---|---|---|---|---|---|---|---|---|
| seasonal_mean | 0.8347 | 0.8524 | 0.8511 | 0.8006 | 1.0542 | -0.0316 |  |  | 0.1629 |
| seasonal_naive | 1.0424 | 1.0496 | 1.0093 | 1.0683 | 1.2073 | -0.0849 |  |  | 0.0969 |
| tsb | 1.0691 | 1.0477 | 1.0617 | 1.0978 | 1.0190 | -0.0249 |  |  | 0.9197 |
| croston_sba | 1.0759 | 1.0650 | 1.0513 | 1.1115 | 1.0666 | -0.0368 |  |  | 1.1662 |
| moving_average | 1.0780 | 1.0664 | 1.0652 | 1.1026 | 1.0216 | -0.0316 |  |  | 0.1769 |
| ses | 1.0786 | 1.0413 | 1.0773 | 1.1174 | 1.0335 | -0.0069 |  |  | 1.8899 |
| empirical_quantiles | 1.0876 | 1.1056 | 1.0660 | 1.0913 | 1.0289 | -0.0519 | 0.2632 | 0.9570 | 0.6871 |
| naive | 1.5732 | 1.5802 | 1.7812 | 1.3581 | 1.3616 | 0.2337 |  |  | 0.1161 |

WSPL and coverage exist only for `empirical_quantiles`; the point baselines get intervals in Phase 9.

## RMSSE per aggregation level (mean over validation windows)

| model | total | state_id | store_id | cat_id | dept_id | state_id+cat_id | state_id+dept_id | store_id+cat_id | store_id+dept_id | item_id | item_id+state_id | unique_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seasonal_mean | 0.6584 | 0.7365 | 0.8463 | 0.7158 | 0.8036 | 0.7978 | 0.8441 | 0.8960 | 0.9244 | 0.9254 | 0.9333 | 0.9344 |
| seasonal_naive | 0.8783 | 0.9474 | 1.0667 | 0.9254 | 1.0023 | 1.0248 | 1.0595 | 1.1023 | 1.1175 | 1.1214 | 1.1315 | 1.1317 |
| tsb | 1.2312 | 1.1947 | 1.1383 | 1.1726 | 1.1528 | 1.1314 | 1.0871 | 1.0645 | 1.0210 | 0.8780 | 0.8793 | 0.8781 |
| croston_sba | 1.2435 | 1.1992 | 1.1486 | 1.1814 | 1.1635 | 1.1363 | 1.0935 | 1.0722 | 1.0312 | 0.8816 | 0.8810 | 0.8790 |
| moving_average | 1.2447 | 1.2009 | 1.1411 | 1.1825 | 1.1725 | 1.1371 | 1.0975 | 1.0681 | 1.0331 | 0.8864 | 0.8870 | 0.8853 |
| ses | 1.2232 | 1.2093 | 1.1557 | 1.1657 | 1.1539 | 1.1414 | 1.0962 | 1.0808 | 1.0338 | 0.8936 | 0.8960 | 0.8942 |
| empirical_quantiles | 1.2626 | 1.2113 | 1.1530 | 1.2005 | 1.1893 | 1.1483 | 1.1089 | 1.0752 | 1.0372 | 0.8889 | 0.8887 | 0.8877 |
| naive | 1.8220 | 1.8862 | 1.7429 | 1.6965 | 1.6898 | 1.7406 | 1.6428 | 1.5457 | 1.4691 | 1.2110 | 1.2165 | 1.2153 |

## Median item x store RMSSE by demand class (validation windows pooled)

| model | erratic (n=37) | intermittent (n=1,134) | lumpy (n=260) | smooth (n=89) |
|---|---|---|---|---|
| naive | 0.8143 | 0.8863 | 0.7796 | 0.8608 |
| seasonal_naive | 0.8246 | 0.9666 | 0.8543 | 0.9122 |
| moving_average | 0.6305 | 0.7216 | 0.6486 | 0.7014 |
| seasonal_mean | 0.6623 | 0.7905 | 0.7081 | 0.7615 |
| ses | 0.6466 | 0.7193 | 0.6492 | 0.7102 |
| croston_sba | 0.6475 | 0.7266 | 0.6480 | 0.7118 |
| tsb | 0.6300 | 0.7236 | 0.6454 | 0.7066 |
| empirical_quantiles | 0.6284 | 0.7179 | 0.6522 | 0.7066 |
