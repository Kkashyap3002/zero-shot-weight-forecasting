# Pre-registered test plan (Phase 10)

**Status: DRAFT.** It becomes FROZEN once the pre-declared ensemble check (`make ensemble`) has
run and its outcome is written in section 2. The test-window runs (Phase 10b) refuse to start
unless this file says FROZEN and the git tree is clean. After that, nothing in this file
changes; anything decided after seeing test results is labelled post hoc and never replaces the
headline result.

## 1. The test window

| Dataset | Origin (last training day) | Scored days |
|---|---|---|
| M5 (5% sample, 1,520 series) | 2016-04-24 | 2016-04-25 to 2016-05-22 (28 days) |
| Electricity (debug only, no claims) | 2014-12-03 | 2014-12-04 to 2014-12-31 (28 days) |

It is scored once. A rerun is allowed only for a technical failure (crash, missing file), never
because of a result.

## 2. Models and frozen settings

Every model is refit at the test origin with its validation settings, unchanged:

| Entry | Settings |
|---|---|
| `lightgbm_tuned` | `configs/lightgbm_tuned.yaml` (D-041) |
| `lightgbm` | `configs/models.yaml`, untuned reference |
| `linear_ridge` | lookback and ridge strength chosen in Phase 7a (D-045) |
| `dlinear` | `configs/models.yaml` (D-046, D-047); its holdout uses only data before the origin |
| `timesfm_3p0` | zero-shot, settings of D-052; **the foundation-model entry** |
| `timesfm_2p5` | zero-shot, D-052; reported, **no claims** (M5 is likely in its pretraining data) |
| baselines | the 8 baselines of Phase 5 |
| `ens_lgbm_tfm3` | equal-weight mean of `lightgbm_tuned` and `timesfm_3p0`, **only if** it passes the rule below |

Not run on test: `timesfm_3p0_cov` (negative result, D-056; 8 hours of CPU).

**Ensemble rule (decided before it was scored):** included only if its mean validation WRMSSE is
lower than `lightgbm_tuned`'s and it is lower in at least 2 of the 3 validation windows.
Outcome: *pending (`make ensemble`)*.

## 3. Metrics

- **Headline:** WRMSSE over the 12 M5 levels, dollar weights (D-057).
- RMSSE per level, bias, error by forecast week, per demand class.
- **Uncertainty:** WSPL at item x store with conformal quantiles, and coverage and width of the
  50/67/95/99% intervals. Each entry uses the combination chosen in Phase 9
  (`reports/conformal_m5_sample5pct-seed42.json`), calibrated on val_3 + val_2 + val_1
  (`all`) or val_1 only (`last`). TimesFM uses CQR where that was chosen.

## 4. When a difference counts

The primary comparison is **`timesfm_3p0` against `lightgbm_tuned`**, on WRMSSE and on WSPL.
A model is called better only if both hold:

1. **Paired bootstrap over series:** resample the 1,520 item x store series with replacement,
   rebuild every aggregation level from the resampled series, and score both models on the
   same resample (WRMSSE: 500 resamples; WSPL and item x store RMSSE: 2,000; seed 42). The 95%
   interval of the difference must exclude 0.
2. **Consistency:** it wins at least 3 of the 4 windows (val_3, val_2, val_1, test).

Otherwise the result is reported as "no clear difference". Other pairs are reported with the
same statistics but no claims.

## 5. Business translation

Each upper conformal quantile is treated as an order-up-to level (0.835, 0.975, 0.995). On the
test window, per model: the share of item-days with demand above it (stockout rate), mean
excess units below it, and both in dollars at the item's sell price. Point-forecast errors are
also given in units and dollars.

## 6. Caveats written in advance

- One 28-day window in spring 2016; results may not carry over to other seasons.
- A 5% sample (1,520 of 30,490 series), seed 42.
- TimesFM 2.5 likely saw M5 during pretraining (GIFT-Eval pretraining set); TimesFM 3.0's card
  excludes datasets overlapping fev-bench, which includes M5, so 3.0 probably did not
  (inferred from the two documents, not confirmed).
- Electricity overlaps TimesFM's pretraining (D-051): reported for completeness, no claims.
