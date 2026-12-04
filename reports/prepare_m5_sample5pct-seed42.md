# Prepared data: m5

## subset

| field | value |
|---|---|
| tag | sample5pct-seed42 |
| mode | sample |
| sample_frac | 0.0500 |
| stores | ['CA_1'] |
| seed | 42 |

## output

| field | value |
|---|---|
| series | 1,520 |
| rows | 2,330,372 |
| stores | 10 |
| first_date | 2011-01-29 |
| last_date | 2016-05-22 |
| calendar_last_date | 2016-06-19 |

## launch trimming

| field | value |
|---|---|
| series_in | 1,520 |
| series_dropped_never_launched | 0 |
| rows_in | 2,950,320 |
| rows_dropped_pre_launch | 619,948 |
| zero_days_between_launch_and_first_sale | 5,099 |
| rows_after_launch_without_price | 0 |
| rows_with_sales_but_no_price | 0 |

## intermittency window

| field | value |
|---|---|
| excludes_last_days | 28 |
| window_end | 2016-04-24 |
| adi_cutoff | 1.3200 |
| cv2_cutoff | 0.4900 |

## demand class counts

| field | value |
|---|---|
| erratic | 37 |
| intermittent | 1,134 |
| lumpy | 260 |
| smooth | 89 |

## demand class by category

| field | value |
|---|---|
| FOODS | erratic: 3.9%, intermittent: 63.7%, lumpy: 25.0%, smooth: 7.4% |
| HOBBIES | erratic: 0.7%, intermittent: 80.4%, lumpy: 17.9%, smooth: 1.1% |
| HOUSEHOLD | erratic: 1.3%, intermittent: 86.5%, lumpy: 5.8%, smooth: 6.3% |

## dataset version

m5-raw-838f4674ff33
