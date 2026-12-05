# Pre-declared ensemble on validation: m5 (sample5pct-seed42)

`ens_lgbm_tfm3` = equal-weight mean of `lightgbm_tuned`, `timesfm_3p0`, built from the saved validation forecasts and scored with the scoreboard's scorer. Rule (D-060): lower mean WRMSSE than `lightgbm_tuned` and lower in at least 2 of the windows.

- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `6090e1b5964c`

**Outcome:** ens_lgbm_tfm3 fails: mean WRMSSE 0.7724 vs lightgbm_tuned 0.7201, lower in 0 of 3 windows (needs lower mean and >= 2)

## Scores

| model | wrmsse | bias | mae | rmsse_total | rmsse_unique_id | wrmsse_val_1 | wrmsse_val_2 | wrmsse_val_3 |
|---|---|---|---|---|---|---|---|---|
| lightgbm_tuned | 0.7201 | -0.0176 | 1.0286 | 0.4767 | 0.8651 | 0.6769 | 0.7684 | 0.7149 |
| ens_lgbm_tfm3 | 0.7724 | -0.0668 | 0.9892 | 0.6471 | 0.8418 | 0.7505 | 0.7727 | 0.7941 |
| timesfm_3p0 | 0.8940 | -0.1160 | 0.9701 | 0.9258 | 0.8415 | 0.9067 | 0.8458 | 0.9294 |

## RMSSE by aggregation level

| model | total | state_id | store_id | cat_id | dept_id | state_id+cat_id | state_id+dept_id | store_id+cat_id | store_id+dept_id | item_id | item_id+state_id | unique_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm_tuned | 0.4767 | 0.5825 | 0.7559 | 0.5561 | 0.6432 | 0.6639 | 0.7217 | 0.8061 | 0.8427 | 0.8616 | 0.8651 | 0.8651 |
| ens_lgbm_tfm3 | 0.6471 | 0.7039 | 0.8051 | 0.6791 | 0.7285 | 0.7422 | 0.7706 | 0.8267 | 0.8451 | 0.8378 | 0.8414 | 0.8418 |
| timesfm_3p0 | 0.9258 | 0.9199 | 0.9371 | 0.9080 | 0.9146 | 0.9033 | 0.8924 | 0.9076 | 0.8975 | 0.8385 | 0.8417 | 0.8415 |
