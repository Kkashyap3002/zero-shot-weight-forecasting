# Backtest plan: m5 (sample5pct-seed42)

- Horizon 28 days; 3 validation windows, 28 days apart, then the locked test window.
- Never scored (month-day): 12-25
- Point metric: WRMSSE over levels: total, state_id, store_id, cat_id, dept_id, state_id+cat_id, state_id+dept_id, store_id+cat_id, store_id+dept_id, item_id, item_id+state_id, unique_id
- Quantiles: 0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995

| window | role | train_end | test_start | test_end | train_rows | scored_series | scored_rows | excluded_rows | series_launched_in_window |
|---|---|---|---|---|---|---|---|---|---|
| val_3 | validation | 2016-01-31 | 2016-02-01 | 2016-02-28 | 2,160,132 | 1,520 | 42,560 | 0 | 0 |
| val_2 | validation | 2016-02-28 | 2016-02-29 | 2016-03-27 | 2,202,692 | 1,520 | 42,560 | 0 | 0 |
| val_1 | validation | 2016-03-27 | 2016-03-28 | 2016-04-24 | 2,245,252 | 1,520 | 42,560 | 0 | 0 |
| test | test | 2016-04-24 | 2016-04-25 | 2016-05-22 | 2,287,812 | 1,520 | 42,560 | 0 | 0 |
