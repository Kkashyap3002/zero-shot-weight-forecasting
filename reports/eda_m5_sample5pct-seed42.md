# EDA: m5 (sample5pct-seed42)

Numbers only. Interpretation and modelling decisions: `docs/eda_findings.md`.
Data: `data/processed/m5/sample5pct-seed42`. All statistics are descriptive (association, not cause).

## Overview

- Series: 1,520; series-days: 2,330,372
- Dates: 2011-01-29 to 2016-05-22
- Closure days (units per series on sale < 10% of median): 2011-12-25, 2012-12-25, 2013-12-25, 2014-12-25, 2015-12-25

![daily total](figures/eda_m5_sample5pct-seed42/daily_total.png)

## Yearly level (is growth more demand, or more series on sale?)

| year | days | mean_daily_total | mean_live_series | units_per_series |
|---|---|---|---|---|
| 2011 | 337 | 1,259 | 748.905 | 1.691 |
| 2012 | 366 | 1,515 | 979.158 | 1.554 |
| 2013 | 365 | 1,647 | 1,210 | 1.365 |
| 2014 | 365 | 1,743 | 1,405 | 1.242 |
| 2015 | 365 | 1,867 | 1,501 | 1.243 |
| 2016 | 143 | 2,109 | 1,520 | 1.387 |

![category trend](figures/eda_m5_sample5pct-seed42/category_trend.png)

## Weekday profile (index, 1.0 = category's average day)

| weekday | FOODS | HOBBIES | HOUSEHOLD |
|---|---|---|---|
| Monday | 0.971 | 0.912 | 0.935 |
| Tuesday | 0.891 | 0.892 | 0.846 |
| Wednesday | 0.882 | 0.910 | 0.849 |
| Thursday | 0.884 | 0.913 | 0.863 |
| Friday | 0.987 | 1.051 | 1.022 |
| Saturday | 1.191 | 1.214 | 1.272 |
| Sunday | 1.194 | 1.108 | 1.214 |

![weekday profile](figures/eda_m5_sample5pct-seed42/weekday_profile.png)

## Autocorrelation of daily totals (closure days removed)

| lag | all | FOODS | HOBBIES | HOUSEHOLD |
|---|---|---|---|---|
| 1 | 0.722 | 0.684 | 0.533 | 0.788 |
| 7 | 0.843 | 0.760 | 0.631 | 0.877 |
| 14 | 0.798 | 0.661 | 0.637 | 0.875 |
| 28 | 0.855 | 0.796 | 0.604 | 0.869 |
| 364 | 0.838 | 0.706 | 0.426 | 0.826 |

## SNAP: mean units per series-day

| state / cat | non_snap | snap | ratio |
|---|---|---|---|
| CA / FOODS | 2.178 | 2.400 | 1.102 |
| CA / HOBBIES | 0.820 | 0.865 | 1.054 |
| CA / HOUSEHOLD | 0.886 | 0.934 | 1.055 |
| TX / FOODS | 1.869 | 2.131 | 1.140 |
| TX / HOBBIES | 0.624 | 0.648 | 1.038 |
| TX / HOUSEHOLD | 0.787 | 0.812 | 1.033 |
| WI / FOODS | 1.601 | 1.994 | 1.245 |
| WI / HOBBIES | 0.678 | 0.691 | 1.019 |
| WI / HOUSEHOLD | 0.895 | 0.933 | 1.042 |

## Events: mean units per series-day by event type

| event | days | mean_units | ratio_to_no_event |
|---|---|---|---|
| Cultural | 37 | 1.382 | 1.003 |
| National | 51 | 1.156 | 0.840 |
| Religious | 54 | 1.388 | 1.007 |
| Sporting | 16 | 1.488 | 1.080 |
| none | 1,783 | 1.377 | 1.000 |

## Price relative to the series' median price -> sales relative to its mean

- Share of series whose price changes at least once: 73.7%

| band | mean FOODS | mean HOBBIES | mean HOUSEHOLD | rows FOODS | rows HOBBIES | rows HOUSEHOLD |
|---|---|---|---|---|---|---|
| <0.90 | 1.345 | 1.190 | 1.089 | 52,847 | 26,022 | 14,071 |
| 0.90-0.98 | 1.142 | 1.074 | 1.143 | 106,999 | 37,158 | 43,642 |
| 0.98-1.02 | 0.968 | 0.986 | 1.010 | 770,311 | 338,526 | 667,179 |
| 1.02-1.10 | 0.976 | 0.913 | 0.891 | 102,515 | 25,481 | 50,814 |
| >1.10 | 0.884 | 0.889 | 0.718 | 56,890 | 7,611 | 30,306 |

## Zero days after launch, by category

| cat_id | zero_share |
|---|---|
| FOODS | 0.509 |
| HOBBIES | 0.709 |
| HOUSEHOLD | 0.648 |

## Demand classes by category (share of series)

| cat_id | erratic | intermittent | lumpy | smooth |
|---|---|---|---|---|
| FOODS | 0.039 | 0.637 | 0.250 | 0.074 |
| HOBBIES | 0.007 | 0.804 | 0.179 | 0.011 |
| HOUSEHOLD | 0.013 | 0.865 | 0.058 | 0.063 |

![demand classes](figures/eda_m5_sample5pct-seed42/demand_classes.png)
