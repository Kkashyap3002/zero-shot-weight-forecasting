# Drift monitoring: m5 (sample5pct-seed42)

Production model: tuned LightGBM with conformal quantiles (D-065). **Performance rows are a replay** of the four scored windows, as if they arrived one after another: each window's quantiles are calibrated only on earlier windows and its accuracy is compared only with earlier windows. The latest block is the input of the production forecast; its actuals do not exist in this dataset.

- dataset_version: `m5-raw-838f4674ff33`
- config_hash: `ad8bf9aacebc`
- thresholds (D-066): PSI warn 0.1, alert 0.25; WRMSSE alert above 1.10x the worst earlier window; |bias| above 10% of mean demand; coverage below 0.92 (95%) or 0.97 (99%)

## Input drift (28 days before each origin vs the year before)

| block | origin | psi_mean_demand | psi_zero_share | psi_price_change | silent_series | new_series | input_status |
|---|---|---|---|---|---|---|---|
| val_3 | 2016-01-31 | 0.0089 | 0.0050 | 0.0089 | 147.0000 | 1.0000 | ok |
| val_2 | 2016-02-28 | 0.0169 | 0.0205 | 0.0024 | 108.0000 | 0.0000 | ok |
| val_1 | 2016-03-27 | 0.0186 | 0.0171 | 0.0171 | 101.0000 | 0.0000 | ok |
| test | 2016-04-24 | 0.0517 | 0.0498 | 0.0002 | 69.0000 | 0.0000 | ok |
| latest (2016-05-22) | 2016-05-22 | 0.1446 | 0.1045 | 0.0009 | 26.0000 | 0.0000 | warn |

## Performance replay

| window | wrmsse | rmsse_total | bias | bias_share | coverage_95 | coverage_99 | calibrated_on | performance_status |
|---|---|---|---|---|---|---|---|---|
| val_3 | 0.7149 | 0.4898 | -0.0597 | 0.0425 |  |  | - | ok |
| val_2 | 0.7684 | 0.5469 | 0.0059 | 0.0043 | 0.9575 | 0.9921 | val_3 | ok |
| val_1 | 0.6769 | 0.3935 | 0.0011 | 0.0008 | 0.9501 | 0.9922 | val_3, val_2 | ok |
| test | 0.6869 | 0.4992 | -0.0620 | 0.0428 | 0.9578 | 0.9918 | val_3, val_2, val_1 | ok |
