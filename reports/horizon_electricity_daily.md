# Error by forecast week: electricity (daily)

Saved validation forecasts, scored on each week of the 28-day horizon separately, with the scales and weights of the full window. Mean over the validation windows.

- dataset_version: `electricity-raw-dd81e1381728`
- config_hash: `a3d5504abfa8`

## WRMSSE (all 12 levels)

| model | week 1 (days 1-7) | week 2 (days 8-14) | week 3 (days 15-21) | week 4 (days 22-28) |
|---|---|---|---|---|
| timesfm_3p0 | 0.9636 | 1.4077 | 1.1552 | 1.0732 |
| timesfm_2p5 | 1.1173 | 1.3624 | 1.1209 | 1.0586 |
| dlinear | 1.1593 | 1.4436 | 1.2688 | 1.2125 |
| lightgbm | 1.2448 | 1.7702 | 1.4581 | 1.3254 |
| linear_ridge | 1.5534 | 1.3107 | 1.0312 | 1.3823 |
| seasonal_naive | 1.8857 | 2.2207 | 2.0714 | 2.9419 |
| tsb | 2.0944 | 2.1062 | 2.3250 | 3.1576 |
| seasonal_mean | 2.3443 | 2.4084 | 2.5031 | 3.3870 |

## RMSSE, total level

| model | week 1 (days 1-7) | week 2 (days 8-14) | week 3 (days 15-21) | week 4 (days 22-28) |
|---|---|---|---|---|
| timesfm_3p0 | 1.0290 | 1.6068 | 1.2533 | 1.1707 |
| dlinear | 1.1740 | 1.5733 | 1.3470 | 1.2975 |
| timesfm_2p5 | 1.2294 | 1.5326 | 1.1992 | 1.1547 |
| lightgbm | 1.2437 | 1.9412 | 1.5123 | 1.4364 |
| linear_ridge | 1.7824 | 1.3875 | 0.9694 | 1.5153 |
| seasonal_naive | 2.2456 | 2.6969 | 2.4764 | 3.6373 |
| tsb | 2.5130 | 2.4960 | 2.7934 | 3.9117 |
| seasonal_mean | 2.8379 | 2.9013 | 3.0423 | 4.2145 |

## RMSSE, item x store level

| model | week 1 (days 1-7) | week 2 (days 8-14) | week 3 (days 15-21) | week 4 (days 22-28) |
|---|---|---|---|---|
| timesfm_3p0 | 0.8981 | 1.2086 | 1.0571 | 0.9758 |
| timesfm_2p5 | 1.0053 | 1.1922 | 1.0427 | 0.9625 |
| dlinear | 1.1447 | 1.3138 | 1.1907 | 1.1275 |
| lightgbm | 1.2460 | 1.5991 | 1.4039 | 1.2145 |
| linear_ridge | 1.3245 | 1.2338 | 1.0931 | 1.2493 |
| seasonal_naive | 1.5259 | 1.7446 | 1.6665 | 2.2465 |
| tsb | 1.6757 | 1.7164 | 1.8565 | 2.4036 |
| seasonal_mean | 1.8508 | 1.9156 | 1.9638 | 2.5595 |
