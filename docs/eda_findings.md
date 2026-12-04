# EDA findings and modelling decisions (Phase 3)

Source: `reports/eda_m5_sample5pct-seed42.md`. That's 1,520 series (a 5% sample from every
store x category), with dates from 2011-01-29 to 2016-05-22.
All numbers are descriptive and show association, not cause. Re-check them on the full
dataset (`make prepare SUBSET=full && make eda SUBSET=full`) before quoting them as final.

| # | Finding (from the report) | Decision for later phases |
|---|---|---|
| 1 | **Stores are closed on Christmas.** Dec 25 is the only closure day, and it appears every year from 2011 to 2015. | Add a `closed` flag. Backtest windows (Phase 4) must not score a model on Dec 25 as if it were a normal day. The final 28-day test window (May 23 to Jun 19, 2016) contains no Christmas. |
| 2 | **There is a strong weekly cycle.** Saturday and Sunday are 1.11 to 1.27 times the category average, and Tuesday to Thursday are 0.85 to 0.91. Lag-7 autocorrelation (0.84) is higher than lag-1 (0.72). | Season length 7 is confirmed. Seasonal naive ("same day last week") becomes the main baseline to beat (Phase 5). Day of week becomes a feature (Phase 6). |
| 3 | **Growth comes from more items, not more demand per item.** The mean number of series on sale doubles from 749 (2011) to 1,520 (2016), while units per series fall from 1.69 to 1.24 to 1.39. | No model should extrapolate a global upward trend per item. Item-level models should rely on each series' recent level (rolling means). Aggregate totals grow mainly because the product range grows. |
| 4 | **SNAP lifts FOODS, and barely moves the other categories.** The FOODS ratio is 1.10 (CA), 1.14 (TX) and 1.25 (WI). HOBBIES and HOUSEHOLD sit between 1.02 and 1.06. | Use the row's own-state `snap` flag as a feature. Expect most of its value to come from FOODS. Caveat: SNAP days fall on fixed days of the month, so their effect is mixed with payday timing. |
| 5 | **Events have small effects on average.** Sporting events show 1.08, and Cultural and Religious show about 1.00. National events show 0.84, but that group includes Christmas, when stores are closed. | Keep event type as a feature, with low expectations. To do: recompute the National effect without Dec 25 before claiming anything about it. |
| 6 | **Sales move with price.** At more than 10% below a series' usual price, sales are 1.09 to 1.35 times normal. At more than 10% above, they are 0.72 to 0.89 times normal. 73.7% of series change price at least once. | Add a relative-price feature (Phase 6). **Leakage rule:** the "usual price" must be computed from past weeks only, using a rolling or expanding median, never the full-history median used for this report. M5 gives prices for the forecast weeks, so price is treated as known in advance. Caveat: discounts may coincide with promotions we can't see. |
| 7 | **Autocorrelation is high at lags 7, 14 and 28.** For all series combined it is 0.84, 0.80 and 0.86. HOBBIES is the weakest, at 0.43 to 0.64. | Candidate lag features are 7, 14 and 28, plus rolling means. **Horizon rule:** for a direct 28-day forecast, only lags of 28 or more are available on every horizon day, so shorter lags need a recursive set-up. Phase 6 decides between the two. Caveat: the growing number of series inflates autocorrelation of totals at every lag, lag 364 especially. |
| 8 | **Demand is mostly zeros.** Zero days after launch make up 51% (FOODS), 71% (HOBBIES) and 65% (HOUSEHOLD). 92% of series are intermittent or lumpy, and only 6% are smooth. | **Phase 4 metrics must handle zeros.** That rules out MAPE. Use scaled errors such as RMSSE/MASE (the M5 approach) for point forecasts and quantile (pinball) loss for intervals. Consider intermittent-demand baselines (Croston/TSB) in Phase 5. For LightGBM, test a count-friendly objective such as Tweedie or Poisson in Phase 6. |

## Open items
- Recompute the National event effect with Dec 25 excluded.
- Confirm every finding on the full dataset.
