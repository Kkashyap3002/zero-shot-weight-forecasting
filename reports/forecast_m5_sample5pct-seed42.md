# Forecast card: m5 (sample5pct-seed42)

Daily unit sales for 1,520 item x store series, 2016-05-23 to 2016-06-19 (28 days), made from data up to 2016-05-22. No actuals exist for these days in this dataset.

## Provenance

- git_commit: `8398c71bd1e6908f33329dc5eef97366bbe1fe62`
- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `117f98379c46`
- model: `lightgbm_tuned`, retrained on all history with the tuned settings (D-064)
- quantiles: `lightgbm_tuned / point` (sqrt_mean scale, day offsets), calibrated on val_3, val_2, val_1, test

## Checks passed

- 42,560 rows, one per series and day, all finite and >= 0, quantiles in order
- forecast total is 1.01x the actual total of the last 28 days (allowed 0.5-2.0)

## How far to trust it

On the locked test window this model scored WRMSSE 0.6869, and conformal intervals of the same kind covered 95.8% (95% interval) and 99.2% (99% interval) of actuals (`reports/final_*.md`). Weakest at item level, where TimesFM 3.0's quantiles were better (D-064).

Mean interval width per item-day, in units:

- 99%: 10.75
- 95%: 5.19
- 67%: 1.93
- 50%: 1.20

## Point forecast by store and week (units)

Sums of point forecasts; quantiles do not add up across series, so none are summed.

| store | week 1 | week 2 | week 3 | week 4 |
|---|---|---|---|---|
| CA_1 | 1525 | 1667 | 1671 | 1548 |
| CA_2 | 1592 | 1673 | 1708 | 1658 |
| CA_3 | 2262 | 2562 | 2616 | 2368 |
| CA_4 | 963 | 1031 | 1045 | 1054 |
| TX_1 | 1106 | 1199 | 1260 | 1248 |
| TX_2 | 1109 | 1185 | 1224 | 1200 |
| TX_3 | 1789 | 1987 | 2018 | 1959 |
| WI_1 | 1337 | 1448 | 1436 | 1390 |
| WI_2 | 1393 | 1643 | 1619 | 1526 |
| WI_3 | 1303 | 1538 | 1558 | 1512 |
