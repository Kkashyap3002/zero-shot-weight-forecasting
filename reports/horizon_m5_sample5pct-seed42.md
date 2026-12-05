# Error by forecast week: m5 (sample5pct-seed42)

Saved validation forecasts, scored on each week of the 28-day horizon separately, with the scales and weights of the full window. Mean over the validation windows.

- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `a3d5504abfa8`

## WRMSSE (all 12 levels)

| model | week 1 (days 1-7) | week 2 (days 8-14) | week 3 (days 15-21) | week 4 (days 22-28) |
|---|---|---|---|---|
| lightgbm_tuned | 0.7139 | 0.6863 | 0.6843 | 0.6870 |
| lightgbm | 0.7181 | 0.7064 | 0.7018 | 0.6938 |
| seasonal_mean | 0.8464 | 0.8152 | 0.7863 | 0.7483 |
| linear_ridge | 0.8544 | 0.7904 | 0.7480 | 0.7556 |
| dlinear | 0.9049 | 0.8252 | 0.7569 | 0.7434 |
| timesfm_3p0_cov | 0.9260 | 0.8947 | 0.8506 | 0.8302 |
| timesfm_2p5 | 0.9289 | 0.8923 | 0.8255 | 0.7971 |
| timesfm_3p0 | 0.9394 | 0.8838 | 0.8171 | 0.8001 |
| seasonal_naive | 1.0208 | 1.0493 | 1.0340 | 0.9269 |
| tsb | 1.1295 | 1.0289 | 0.9684 | 1.0356 |

## RMSSE, total level

| model | week 1 (days 1-7) | week 2 (days 8-14) | week 3 (days 15-21) | week 4 (days 22-28) |
|---|---|---|---|---|
| lightgbm | 0.4642 | 0.5172 | 0.4338 | 0.5070 |
| lightgbm_tuned | 0.4816 | 0.4704 | 0.4037 | 0.4959 |
| seasonal_mean | 0.7333 | 0.6759 | 0.6073 | 0.4959 |
| linear_ridge | 0.8397 | 0.7374 | 0.5790 | 0.6764 |
| seasonal_naive | 0.8598 | 0.9531 | 0.9041 | 0.6805 |
| dlinear | 0.9524 | 0.8246 | 0.6136 | 0.6505 |
| timesfm_3p0_cov | 1.0359 | 1.0128 | 0.8561 | 0.9026 |
| timesfm_2p5 | 1.0419 | 0.9890 | 0.7803 | 0.8275 |
| timesfm_3p0 | 1.0618 | 0.9810 | 0.7628 | 0.7832 |
| tsb | 1.3980 | 1.2061 | 1.0294 | 1.2245 |

## RMSSE, item x store level

| model | week 1 (days 1-7) | week 2 (days 8-14) | week 3 (days 15-21) | week 4 (days 22-28) |
|---|---|---|---|---|
| timesfm_2p5 | 0.8046 | 0.8100 | 0.7991 | 0.7796 |
| timesfm_3p0_cov | 0.8047 | 0.8116 | 0.7984 | 0.7831 |
| timesfm_3p0 | 0.8062 | 0.8107 | 0.8010 | 0.7846 |
| linear_ridge | 0.8172 | 0.8129 | 0.8046 | 0.7932 |
| dlinear | 0.8199 | 0.8142 | 0.8043 | 0.7937 |
| lightgbm_tuned | 0.8426 | 0.8425 | 0.8260 | 0.7960 |
| lightgbm | 0.8433 | 0.8409 | 0.8242 | 0.8000 |
| tsb | 0.8464 | 0.8434 | 0.8416 | 0.8377 |
| seasonal_mean | 0.8913 | 0.9083 | 0.9064 | 0.8917 |
| seasonal_naive | 1.0875 | 1.1079 | 1.0998 | 1.0887 |
