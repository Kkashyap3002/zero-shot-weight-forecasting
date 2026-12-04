# Backtest plan: electricity (daily)

- Horizon 28 days; 3 validation windows, 28 days apart, then the locked test window.
- Never scored (month-day): 12-25
- Point metric: WRMSSE over levels: total, unique_id
- Quantiles: 0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995

| window | role | train_end | test_start | test_end | train_rows | scored_series | scored_rows | excluded_rows | series_launched_in_window |
|---|---|---|---|---|---|---|---|---|---|
| val_3 | validation | 2014-09-10 | 2014-09-11 | 2014-10-08 | 395,407 | 370 | 10,360 | 0 | 0 |
| val_2 | validation | 2014-10-08 | 2014-10-09 | 2014-11-05 | 405,767 | 370 | 10,360 | 0 | 0 |
| val_1 | validation | 2014-11-05 | 2014-11-06 | 2014-12-03 | 416,127 | 370 | 10,360 | 0 | 0 |
| test | test | 2014-12-03 | 2014-12-04 | 2014-12-31 | 426,487 | 370 | 9,990 | 370 | 0 |
