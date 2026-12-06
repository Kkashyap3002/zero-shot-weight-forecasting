# Decision log

Short entries: what we decided, why, and what would make us revisit it.
This is useful in interviews, where "why X over Y?" is the usual follow-up question.

## Phase 0: Setup (2026-12-03)

**D-001: `uv` + `pyproject.toml` + `uv.lock` for environments.**
Ranges in `pyproject.toml`, exact pins in the lockfile, `uv sync --locked` in CI. It's faster than
pip-tools and works cross-platform. *Revisit if:* a library ships only conda builds.

**D-002: Python 3.11, capped `<3.13`.**
TimesFM's PyTorch build needs ≥3.11. The cap avoids resolution failures with numba-based libraries
(statsforecast). *Revisit in Phase 5* once statsforecast's current Python support is checked.

**D-003: MLflow with a local SQLite backend, not the `./mlruns` file store.**
The build spec said a file store was fine, but MLflow's current docs say SQLite became the default in
3.7, and the file store is in maintenance mode: 3.13+ raises unless `MLFLOW_ALLOW_FILE_STORE=true`.
SQLite is still a single local file with no server.

**D-004: `src/forecast_lab/` package instead of top-level `src/data`, `src/features`, ...**
Top-level packages named `data` or `features` collide with other installed packages and with
each other's imports. A single named package (`from forecast_lab.features import ...`) avoids
that and installs cleanly with `pip install -e .`.

**D-005: Model libraries added per phase, not up front.**
lightgbm, statsforecast, torch, timesfm and optuna are installed in the phase that uses them, after
checking their current docs (working agreement #6). This keeps Phase 0's environment light, and
each dependency gets added with a reason.

**D-006: Stage `make` targets fail until implemented.**
A stub that exits 0 could make an unbuilt pipeline look like it ran. Note that `make clean` means
*data cleaning* (per the spec), and cache cleanup is `make clean-cache`.

## Phase 1: Problem framing and data (2026-12-03)

**D-007: Forecasting task = 28 days ahead, daily, per store-item.**
The business decision: how many units of each item each store should stock for the next four weeks
(replenishment and safety stock). Daily frequency gives a 7-day season. Under- and over-forecasting
cost different amounts, which is why Phase 9 adds intervals rather than point forecasts alone.

**D-008: Use `sales_train_evaluation.csv` (d_1..d_1941), not `_validation`.**
It contains the 28-day validation window, so our rolling backtest folds can use the latest data
instead of leaving it unused. The competition's hidden final 28 days are not in any file we have.

**D-009: UCI electricity as the debug dataset.**
370 series, long history, a clear weekly cycle once aggregated to daily, and CC BY 4.0. After daily
aggregation it has the same shape of problem as M5 (horizon 28, season 7) but runs in seconds.

**D-010: Checksums are trust-on-first-use, manifests committed.**
I could not fetch the files in the build environment (network allowlist), so no real SHA-256 is
recorded in the repo yet. The first `make data` on your machine writes the manifests; committing them
pins your raw data from then on. Dataset facts (row counts, dates) come from `make data-card`, not
from memory or papers.

**D-011: M5 license left open on purpose.**
UCI states CC BY 4.0. For M5 only a third-party Zenodo mirror states a license, and the official
Kaggle rules page could not be read. Record the real terms in `data/README.md` before publishing.

**D-012: Kaggle CLI is an optional dependency group (`data`).**
Only the download step needs it, and `make data` uses `uv run --group data`. Competition name is
passed positionally (`kaggle competitions download m5-forecasting-accuracy -p ... --unzip`), as in
the current Kaggle CLI docs.

## Phase 2: Cleaning and reshaping (2026-12-04)

**D-013: Long format with `unique_id`, `ds`, `y`.**
One row per series per day. These are the column names statsforecast, neuralforecast and the
TimesFM wrappers expect, so later phases need no renaming. M5 hierarchy columns, `sell_price`
and the row's own state SNAP flag (`snap`) are kept beside them. Date-level information
(events, weekday, all three SNAP columns) lives in `calendar.parquet`, which also keeps the 28
future dates, because those features are known in advance.

**D-014: A series starts on its launch date: first price or first sale, whichever is earlier.**
Zeros before launch mean "not on sale yet" and are dropped. Zeros after launch are real
zero-demand days and are kept. Using the earlier of the two signals means a sale recorded
before the first price row is never thrown away. Anything odd (sales on a day without a price,
priced days before the first sale) is counted in the prepare report, not silently fixed.

**D-015: Hard validation rules stop the pipeline; soft findings are reported.**
Hard: no missing ids/dates/targets, unique (series, date), no negative sales, no date gaps,
all series end on the same date. These are plain pandas checks in `validate_long` rather than
a schema library, to keep dependencies small; each rule has a test with a broken example.

**D-016: Default subset = 5% of series from every store x category cell (seed 42).**
About 1,500 series keep the real mix of stores, states and categories while running in
seconds. `make prepare SUBSET=full` runs all 30,490 series (processed one store at a time so
memory stays flat). Each subset writes to its own folder, so results never mix.

**D-017: Intermittency uses Syntetos-Boylan (ADI 1.32, CV2 0.49) on history before the last 28 days.**
The final horizon is excluded so the class of a series never depends on days we will later
forecast. ADI is computed as days in the window divided by non-zero days.

**D-018: Every prepare run checks the raw files against their manifest first.**
The MLflow `dataset_version` tag is a hash of the manifest, so it changes only if the raw
data changes.

## Phase 3: EDA (2026-12-04)

**D-019: The EDA report holds numbers only; conclusions are written after reading them.**
`make eda` writes `reports/eda_m5_<subset>.md` plus figures and logs headline numbers to
MLflow. The modelling decisions they lead to go in `docs/eda_findings.md`, written once the
real numbers have been reviewed, so no conclusion is assumed in code.

**D-020: Closure days are detected from units per series on sale, not raw totals.**
Raw totals are low in early years simply because fewer items had launched.

## Phase 4: Evaluation framework (2026-12-04)

Fixed before any model exists, so no model choice can shape how models are judged.

**D-021: Rolling-origin backtest: 3 validation windows + 1 locked test window, 28 days each.**
On M5 the test window is 2016-04-25 to 2016-05-22, trained on data up to 2016-04-24. The
validation windows are the three 28-day blocks before it. Validation windows are for choosing
and tuning models. The test window is scored once, in Phase 10, after every choice is frozen.
`step = horizon`, so no day is scored twice.

**D-022: WRMSSE (the M5 accuracy metric) is the headline point metric.**
Errors are scaled by each series' own day-to-day variation, so zeros don't break it (unlike
MAPE) and big and small series can be averaged. Series are weighted by dollar sales over the
last 28 training days and scored at all 12 M5 aggregation levels, which are then averaged.
Totals and big sellers count most, as they do for a planner. MAE, RMSE and bias are logged as
diagnostics only.

**D-023: WSPL plus interval coverage and width for uncertainty.**
The weighted scaled pinball loss is scored on the 9 M5 quantiles at item x store level only,
because quantiles cannot be summed up the hierarchy. Coverage is reported for every central
interval (50/67/95/99%) next to its width. Intervals are judged on both: right coverage first,
then narrowest.

**D-024: Christmas is never scored; series launched inside a window are not scored.**
Stores are closed on Dec 25 (EDA finding 1). A series with no history at the origin cannot be
forecast from data. It is counted in the backtest plan instead.

**D-025: Scales and weights come from each window's training part only.**
`WindowStats` computes them once per window. Every model is then scored against the same
numbers through `WindowScorer`, which also rejects forecasts that skip or duplicate rows.

**Known limitation.** Phase 2 demand classes use history up to 2016-04-24, which overlaps the
validation windows. Classes are used only to group results for reporting, never as a model
input, so this does not leak into forecasts.

## Phase 5: Baselines (2026-12-04)

**D-026: Christmas is excluded from scoring for M5 only.**
Walmart stores close on Dec 25; electricity clients still use power that day. Phase 4 applied
the rule to both datasets, which dropped 370 real electricity rows from the test window.
`exclude_mmdd` is now set per dataset in `configs/backtest.yaml`.

**D-027: Eight baselines, all from a series' own history.**
`naive`, `seasonal_naive` (same weekday last week), `moving_average` (28 days),
`seasonal_mean` (same weekday over 4 weeks), `ses` (alpha picked per series from
0.05/0.1/0.2/0.3 by one-step squared error), `croston_sba` and `tsb` (alpha 0.1, beta 0.1; for
the 92% of M5 series that are intermittent or lumpy) and `empirical_quantiles` (the 9 M5
quantiles of the last 56 days). Settings are fixed in `configs/models.yaml`, not tuned. They
are written in numpy, so each forecast can be checked by hand in `tests/test_baselines.py`.

**D-028: Baselines run on the 3 validation windows only.**
`validation_windows()` drops the test window, and a test checks no forecast reaches it.
One MLflow run per model and dataset logs the mean over windows plus every window's score.
Every validation forecast is saved to `data/interim/forecasts/` for Phase 9.

**D-029: Point baselines get prediction intervals in Phase 9, not here.**
Only `empirical_quantiles` has quantiles now. Every point model (baselines, LightGBM, DLinear)
will get conformal intervals the same way, so the interval comparison is fair.

**Open: ETS and Theta.** Planned through `statsforecast` (AutoETS, AutoTheta) as a follow-up
step, after checking its current API.

**D-030: Electricity baseline errors come from the yearly cycle, not from bad data (finding).**
In all three validation windows (Sep to Dec 2014) usage is 8 to 13% below the 28 days before,
on the autumn decline (Aug 6,674 to Dec 4,669 MWh/day). Every baseline looks back at most 56
days, so all over-forecast. Only one client stopped (MT_223, Sep 2012; weight 0). One client,
MT_362 (about 28% of all usage), causes about half the error in each window. No Phase 2 change
is needed. This makes electricity a test of whether a model can see the yearly cycle.

## Phase 6a: Global LightGBM, untuned (2026-12-04)

**D-031: One global model, direct forecasting, every feature at least 28 days before its target.**
For a target day *t* all features come from days up to *t* - 28 (the anchor day). One model then
serves every day of the 28-day horizon and never feeds on its own predictions (EDA finding 7).
Cost: the newest information behind a forecast is 28 days old, while a baseline such as
`seasonal_mean` uses the most recent same weekdays (7 to 28 days back for the first week).
**Hypothesis to test, not a result:** this may hurt LightGBM on the first days of the horizon.
If so, step 6b considers a horizon-aware variant (features measured from the origin plus the
horizon as a feature).

**D-032: Leakage is prevented by construction and checked by test.**
History sits in a dense matrix with the forecast days as NaN; every rolling statistic is a
cumulative sum along the day axis, so the value at column *e* only depends on columns up to *e*.
`tests/test_features.py` overwrites everything after the anchor day with random numbers and
requires every feature to stay identical, and `Panel.from_long` raises `LeakageError` for history
past the origin. A runner test poisons the whole test window and requires unchanged forecasts.

**D-033: Features.**
Same-weekday lags (28/35/42/49/56 days) and a 364-day lag; the 4-week same-weekday mean
(the input of the best baseline); trailing mean, std and zero-share over 7/28/56 days; days
since last sale; series age; recent level versus a year earlier (full 28-day windows only);
weekday, day of month, month, day of year; own-state SNAP; event type and flag; price on the
anchor day and relative to its 56-day mean; store, state, category, department. No item id (too
many levels, easy to overfit). Every group can be switched off in `configs/features.yaml`, so
Phase 10 ablations are config changes.

**D-034: Price uses past information only.**
EDA finding 5 asked for past prices. The model sees the price as it was on the anchor day, not
the planned price of the target day. A "known future price" variant is a candidate ablation.

**D-035: Tweedie loss, fixed starting parameters, no tuning in step 6a.**
`tweedie` with variance power 1.2, 400 rounds, learning rate 0.05, 63 leaves, 100 minimum rows
per leaf, 80% feature and row sampling, L2 = 1, seed 42, `deterministic` and `force_row_wise` on.
Training uses the last 730 target days of each window and drops Christmas targets for M5.
These are sensible defaults chosen before seeing any result. Optuna tuning (step 6b) will search
on the validation windows only.

**D-036: Electricity is modelled on a relative scale.**
Clients differ by orders of magnitude (MT_362 alone is about 28% of the total). For datasets with
`scale_by_level: true` the target and all level-dependent features are divided by the series'
trailing 56-day mean at the anchor day, and forecasts are multiplied back. M5 stays on raw counts.

**D-037: LightGBM predictions are checked for being on the unit scale.**
The LightGBM docs do not state whether `predict` returns raw or transformed values for Tweedie.
The wrapper asks for `raw_score=False` and raises if a log-link objective returns negatives.

## Phase 6b: Tuning and error by forecast week (2026-12-04)

**D-038: LightGBM uses 4 threads, the number of physical cores.**
Measured on the dev machine (4 cores, 2 threads each): 100 rounds took 32 s with 4 threads and
61 s with 8. Memory was not the cause (peak 1.5 GB of 7.8 GB, swap unchanged). Feature building
time varied between runs (15 s to 95 s for the same window) without swapping, which points to
other load on the machine; it matters little because features are built once per window.

**D-039: Optuna tunes on val_3 and val_2; val_1 is a held-out check.**
Each trial trains on both tuning windows and is scored by their mean WRMSSE. Trial 0 is the
untuned 6a settings. TPE sampler (seed 42, 6 random start trials), median pruning after the
first window once 5 trials have finished, 20 trials in total. The study lives in `optuna.db`
and resumes when `make tune` is rerun. The best settings go to `configs/lightgbm_tuned.yaml`
and run on all three windows as `lightgbm_tuned`. If the tuned model does not also beat the
untuned one on val_1, the search fitted noise in two windows and the untuned settings stay.
Search space: learning rate 0.02-0.2 (log), 200-600 rounds, 15-255 leaves (log), 20-1000
minimum rows per leaf (log), feature and row sampling 0.5-1.0, L2 0.001-10 (log), Tweedie
power 1.05-1.6. Every range contains the untuned value. Electricity is not tuned: it is the
debug dataset, and its windows sit on one seasonal decline that tuning could easily overfit.

**D-040: Error by forecast week tests the 28-day-old-information hypothesis (D-031).**
`make horizon` rescores the saved validation forecasts on days 1-7, 8-14, 15-21 and 22-28 with
the full window's scales and weights. No model is retrained. A horizon-aware LightGBM variant
is built only if LightGBM loses its lead over `seasonal_mean` in the first week.


**D-041: `lightgbm_tuned` is the LightGBM entry in the Phase 10 comparison.**
Tuning improved the held-out val_1 from 0.6866 to 0.6769 WRMSSE (val_1 was not used by the
search), and the mean over the three validation windows from 0.7321 to 0.7201. The gain is
small but was measured on a window the search could not fit, so the tuned settings stay. The
untuned 6a run is kept in the reports as the reference.

## Phase 7a: Closed-form linear model (2026-12-04)

**D-042: Fit DLinear's best case in closed form before training DLinear.**
DLinear's trend branch is a moving average, which is a linear map, so DLinear as a whole is
one linear map from the last L days to the next 28 (`models/linear.py` proves this with
`dlinear_as_linear` and a test). Under squared error the best such map is a ridge regression.
Fitting it directly takes seconds, has no randomness, and gives step 7b a reference: if
gradient-trained DLinear scores worse than `linear_ridge`, the training procedure is the
problem, not the architecture. Weights are shared by all series (one global model), like
LightGBM; one set of weights per series would mean 1,520 separate models with little data each.

**D-043: Each input window is divided by its own mean; Christmas is filled in the history.**
Scaling lets one set of weights serve series that sell 0.2 or 40 units a day (the same idea as
D-036, applied to both datasets). A window whose mean is 0 is forecast as 0. Days before a
series launched are filled with the window's mean, and training windows need at least 28 live
input days. For M5, Dec 25 (stores closed) is replaced in the history by the value 7 days
earlier so the closure does not pull input means down; it is still never scored (D-026).
Negative forecasts are clipped to 0. Unlike LightGBM, this model sees past values only: no
calendar, SNAP, events or prices.

**D-044: Grid over lookback, sample weighting and ridge strength, chosen on val_3 + val_2.**
Lookback 56/112/224/364 days (multiples of 7), weighting `none` (every window counts the same
on the scaled scale) or `level` (windows weighted by their mean, closer to WRMSSE's weighting
by dollar sales), ridge strength 0.001/0.01/0.1/1. The normal equations are built once per
window, lookback and weighting and solved for every strength. val_1 is held out as in D-039.
If the chosen value sits at the edge of the grid, the report says so, and the grid is widened
before the result is used.

**D-045: The widened grid is final: L=728 for M5, L=546 for electricity, level weighting.**
The first grid chose the largest lookback and the smallest ridge strength, so it was widened
(D-044): lookbacks 224-728, strengths 0.00001-10, `none` weighting dropped (it lost at 7 of 8
lookbacks across both datasets). M5 chose L=728 and 0.00001, again at both edges, and is kept:
each lookback step gained less (364 to 546: 0.0086; 546 to 728: 0.0042), L=728 is two full years,
and the score is flat in the ridge strength from 0.00001 to 0.001 (within 0.00004). With about a
million training windows for 729 weights per forecast day, the penalty has nothing to fix.
Electricity chose L=546 and strength 1, both inside the grid. Results: M5 0.8242 (held-out val_1
0.8106, against 0.8006 for seasonal_mean), electricity 1.3652.

## Phase 7b: DLinear in PyTorch (2026-12-05)

**D-046: DLinear is trained the reference way, with one change: batch 1024 instead of 32.**
Own implementation (about 40 lines) of the reference model: 25-day moving-average trend with the
ends padded by repetition, one shared `nn.Linear` per branch, outputs added. Training follows
the reference defaults (Adam, squared error, learning rate halved after every epoch, at most 10
epochs, early stopping patience 3) except the batch: M5 has about a million training windows, and
batch 32 would mean about 33,000 steps per epoch on a CPU. With batch 1024 an epoch is about
1,000 steps; the learning rate is 0.001 (the reference default of 0.0001 was set for batch 32).
Inputs, scaling, weighting and lookbacks are those of `linear_ridge` (D-043, D-045), so the two
models differ only in how the weights are found. Nothing is tuned on the validation windows.
PyTorch is the CPU build (2.15 supports Python 3.11-3.15), installed from PyTorch's own index
through a uv `explicit` index so all other packages still come from PyPI.

**D-047: Early stopping uses the last 28 known days; then DLinear is refitted on everything.**
Stage 1 trains on windows whose targets end before the last 28 days before the origin and scores
the window whose targets are exactly those 28 days (one per series) after every epoch. The best
epoch count is kept, and stage 2 retrains from the same seed on all windows (targets up to the
origin) for that many epochs, so DLinear sees the same data as `linear_ridge`. The scored
validation window is never used for stopping.

**D-048: The report measures how close Adam got to the least-squares optimum.**
DLinear is collapsed to one linear map and its training loss is computed on exactly the windows
`linear_ridge` uses, through the normal equations (`NormalEquations.mean_loss`, no extra pass
over the data), next to the closed-form loss at strength 0.00001. A gap near 0 means Adam found
the optimum; a clear gap means the training procedure limits DLinear. The gap can be very
slightly negative, because the reference carries a tiny ridge penalty.

**D-049: Phase 7 result: on M5, gradient training adds nothing over the closed form.**
DLinear's training loss ended 0.03-0.14% above the least-squares optimum, but its WRMSSE was
0.8494 against 0.8242 for `linear_ridge` (worse on all three windows), at 6-8x the fit time.
The difference is a level error that adds up across series: DLinear is worse by 0.063 at the
total level, 0.040-0.051 at state, category and department, 0.010-0.026 at the store levels and
only 0.002 at item and item x store, and its bias is more negative (-0.076 against -0.058). A
per-series squared-error loss barely notices a small shared under-forecast; the aggregated
levels of WRMSSE punish it. `linear_ridge` is therefore the linear entry for Phase 10.
On electricity DLinear stopped 18-23% above the (alpha 0.00001) optimum and had the best mean
(1.3160), all of it from val_1; with three windows on one autumn decline this is not a ranking.
Observation for Phase 10, not yet explained: both linear models beat tuned LightGBM at the
bottom levels (item x store 0.8408 against 0.8651, item 0.8361 against 0.8616) while LightGBM
wins clearly at the aggregated ones (total 0.4767 against 0.7384).

## Phase 8a: TimesFM probe (2026-12-05)

**D-050: TimesFM runs zero-shot on CPU from the `timesfm` package; probe before building.**
`timesfm>=3.0.2` (3.0.2, September 2026) ships TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`,
200M parameters, Apache-2.0 weights) and TimesFM 3.0 (`google/timesfm-3.0-pytorch`, 330M
parameters, weights under the TimesFM Non-Commercial License v1.0: benchmarking is allowed,
production use is not). Both run on the CPU PyTorch of D-046. The docs show CUDA only and
say nothing about CPU speed or memory, so `make probe-timesfm` first loads each model on CPU,
prints the real call signatures and output shapes, and times 24 M5 series from `val_1`; the
backtest code is written against what the probe shows. Neither model is tuned, so all three
validation windows stay fair checks. Neither returns quantiles beyond 0.1-0.9, so M5 WSPL
waits for the conformal intervals of Phase 9; Phase 8 reports 80% interval coverage.

**D-051: Pretraining overlap: M5 not listed; electricity is very likely contaminated.**
The TimesFM 1.0 pretraining corpus (paper, Table 1) lists synthetic data, Wiki pageviews,
Google Trends, M4, Traffic, Weather, LibCity, Favorita Sales (daily retail, 111,840 series)
and an hourly Electricity set of 321 series. TimesFM 2.0 adds 20 listed LOTSA datasets.
Neither list contains M5 or Walmart. The 321-series Electricity set is, as far as known here,
the common hourly version of the same UCI ElectricityLoadDiagrams 2011-2014 data our
electricity dataset comes from, so TimesFM's electricity scores may include memorised data:
they are reported for debugging only and support no claim. The corpora of 2.5 and 3.0 are not
itemised in the documentation checked so far; whether they contain M5 is open and is checked
again before Phase 10. Favorita is a different retailer, so it gives familiarity with daily
retail demand, not with our series.

**D-052: TimesFM settings for the backtest, fixed from the probe before any scoring.**
The probe (24 M5 series from val_1) showed:
- Both models' point forecast is the median. On intermittent series it is near 0
  (FOODS_1_071_TX_1: 0.010/day against a recent 0.393/day), and over the 24 series it was about
  27% below recent sales, while the mean forecast stayed near them.
- Both models are deterministic, return no negative values and no crossing quantiles.
- On CPU, 3.0 needs about 0.9 s per series with 1,024 days of context and 1.7 s with full
  history; timings varied up to 2x between identical calls.
Settings:
- **Scored forecast = the mean**, because WRMSSE is a squared error and the mean minimises it.
  2.5 outputs a mean; for 3.0 it is the average of its nine quantiles (0.1-0.9), an
  approximation. Each model's own point forecast (median) is reported as a second row
  (`timesfm_<v>_median`) from the same run.
- **Context = the last 1,024 days**, for both models, with M5 Christmas filled (D-043); 2.5 also
  gets `max_context=1024`, since it appears to pad every input to that length. 1,024 days
  covers more than two years, and `linear_ridge` gained little beyond 728. This choice is made
  for runtime and was not tested for accuracy; if TimesFM ends up close to LightGBM, 3.0 is
  rerun with full history as a sensitivity check.
- 3.0 runs with `univariate=True` (each series on its own) and its other defaults. Covariates
  come later (8c).
- Forecasts are clipped at 0. The deciles are saved for Phase 9 and give the 80% interval
  coverage now.
- Each finished window is cached, keyed by model, settings, dataset version and window, so a
  multi-hour run survives a crash and a rerun is free.

**D-053: Phase 8b result: zero-shot TimesFM is the best model per series and the weakest at the
aggregated levels.**
With the settings of D-052, M5 WRMSSE is 0.8956 for 3.0 and 0.8976 for 2.5 (tied: 3.0 wins two
windows, 2.5 one, all by less than 0.007), against 0.7201 for tuned LightGBM, 0.8242 for
`linear_ridge` and 0.8347 for `seasonal_mean`; both beat the other classical baselines. Their
median forecasts score 1.3855 and 1.5506, confirming the choice of the mean.
- **By level:** TimesFM is the best of all models at item x store (2.5: 0.831, 3.0: 0.833,
  against 0.841 for `linear_ridge` and 0.865 for tuned LightGBM) and at item level, but 0.91-0.95
  at every aggregated level, where LightGBM reaches 0.48-0.84. The whole WRMSSE gap comes from
  the aggregated levels.
- **Bias:** both under-forecast by about 12% (-0.116, -0.120), the most of any mean forecast.
  2.5 has a true mean output and is as biased as 3.0, so the bias is the models', not an effect
  of averaging 3.0's deciles (that hypothesis was rejected).
- **By week:** worst in week 1 (0.93-0.94), improving to 0.80 in week 4; LightGBM is flat.
- **Intervals:** 2.5's 80% interval covers 78-79% (width 2.56-2.65); 3.0's covers 86-87% (width
  2.87-3.00). Zero-sales days with a 0.1 quantile of 0 count as covered, which inflates both.
- Working explanation (not yet tested): each series is forecast alone, so effects that hit all
  series at once (SNAP, events, prices) are missing; errors then point the same way and add up
  when series are summed. Phase 8c tests this.
- Electricity (possibly memorised, D-051): 3.0 1.1911, 2.5 1.2040; no claim.

## Phase 8c: TimesFM 3.0 with covariates (2026-12-05)

**D-054: TimesFM 3.0 gets the same calendar and price information as LightGBM.**
- **Past and future** (scheduled in advance): own-state SNAP flag and a flag for days with any
  event, read from the M5 calendar for the context and the 28 forecast days.
- **Past only:** the item's price divided by its mean over the context (gaps filled forward,
  then backward). LightGBM uses past prices only (EDA finding 5), so the published future
  prices are not used here either.
- Covariates are numeric, channels first, cut to each series' own context length. Unlike
  LightGBM, TimesFM gets no event type and no explicit day-of-week or month features; it learns
  weekly patterns from the history itself.
- The docs do not say how `univariate` interacts with covariates, so a probe runs four variants
  on 24 series (with and without covariates, `univariate` true and false) and shows whether the
  covariates change the forecast. The setting it shows to use them goes into
  `covariate_univariate` before the backtest; nothing is tuned on validation scores.
- M5 only (electricity has no calendar here). Cached separately (`timesfm_3p0_cov`); the
  settings of D-052 (mean scored, median second row, 1,024 days) are unchanged.

**D-055: The covariate probe: `univariate=False` is required; covariates make 3.0 about 6x slower.**
On 24 M5 series (val_1, 1,024 days), TimesFM 3.0 gave identical forecasts without covariates
whether `univariate` was true or false, and with covariates and `univariate=True` it gave
exactly the forecasts it gives without them: that setting silently ignores covariates. With
`univariate=False` the covariates changed the forecasts (largest difference 0.84 units/day;
average level 1.164 against 1.191/day). `covariate_univariate` therefore stays `false`.
Speed: 6.5 s per series with covariates against about 1 s without, so the M5 backtest is
estimated at about 8 hours (each window about 2.7 hours), with the usual +-50% timing noise.
Windows are cached one by one, so the run can be split across several sittings.

**D-056: Phase 8c result: covariates help TimesFM 3.0 in the first forecast week and hurt it
afterwards.**
The full run (1,520 series, `univariate=False`, about 8 hours on CPU) finished on 2026-12-06.
- **Same-scorer comparison** (`make horizon`, every model with dollar weights), WRMSSE by
  forecast week, mean of the three validation windows: with covariates 0.926 / 0.895 / 0.851 /
  0.830, without 0.939 / 0.884 / 0.817 / 0.800. Week 1 improves by 0.013, weeks 3-4 get worse
  by about 0.03.
- **Window scores** (`make scoreboard`, same weights): 0.9073 with covariates (val_3 0.9561,
  val_2 0.8420, val_1 0.9238) against 0.8940 without (0.9294, 0.8458, 0.9067): worse by 0.013,
  better only on val_2. Bias -0.134 against -0.116. At item x store the two are level (0.8409,
  0.8415); at the total level covariates are worse (0.9738 against 0.9258). Median forecasts:
  1.4488 against 1.3953.
- SNAP hypothesis of D-053: covariates close about 6% of week 1's gap to tuned LightGBM (0.926
  against 0.714), so missing SNAP and event information explains little of TimesFM's weak
  first week. Why weeks 3-4 get worse is not known.
- Covariates make 3.0 about 6x slower. **Decision:** `timesfm_3p0` without covariates stays the
  TimesFM entry for Phase 10; `timesfm_3p0_cov` stays in the tables as a negative result.

## Phase 9: conformal quantiles (2026-12-06)

**D-057: Fix: every M5 score uses dollar weights; `make scoreboard` rescores all saved
forecasts.**
While building Phase 9 it turned out that `linear_ridge`, `dlinear`, TimesFM 2.5 and 3.0 without
covariates, and the TimesFM probe loaded M5 without `sell_price`. The scorer then silently
weighted series by units sold instead of dollar sales (`recent_value`), while the baselines,
LightGBM and the TimesFM covariate run used dollars. Their per-model WRMSSE (0.8242, 0.8494,
0.8976, 0.8956) and level tables are therefore not comparable with the others. The level
comparisons of D-049 and D-053 (e.g. TimesFM best at item x store) rest on those tables and are
re-checked on the scoreboard before they are quoted. The error by week
(`make horizon`) always used dollars and is unaffected.
- **Result of the rescoring:** `linear_ridge` 0.8242 -> 0.8189, `dlinear` 0.8494 -> 0.8427,
  `timesfm_2p5` 0.8976 -> 0.8938, `timesfm_3p0` 0.8956 -> 0.8940 (medians 1.5506 -> 1.5597 and
  1.3855 -> 1.3953). Changes of 0.002-0.007; the ranking is unchanged, except that the two
  TimesFM versions are now tied (0.8938 against 0.8940). At item x store TimesFM is still the
  most accurate (2.5: 0.8390, 3.0: 0.8415, against 0.8456 `linear_ridge`, 0.8471 `dlinear`,
  0.8651 tuned LightGBM), and at the total level still far behind (0.926-0.935 against 0.4767),
  so the conclusions of D-049 and D-053 hold with these numbers. Electricity has no prices and
  was always scored in units; its numbers do not change.
- Every backtest now loads columns through one helper (`sales_columns`), and `WindowScorer`
  refuses M5 data without `sell_price`, so it cannot happen again.
- `make scoreboard` rescores every saved validation forecast with one scorer in seconds. Its table
  replaces the per-model reports for comparisons; nothing needs retraining.
- `linear_ridge`'s lookback and ridge strength were chosen on unit-weighted scores; rerunning
  `make linear` repeats that choice with dollar weights (optional; D-045's choice is kept unless
  it changes). DLinear and TimesFM choose nothing on scores, so rescoring is enough for them.

**D-058: Conformal quantiles from saved forecasts: scaled, grouped by horizon, calibrated on
earlier windows only.**
Every model gets the 9 M5 quantiles the same way, so WSPL compares models, not interval methods.
- **Calibration windows:** val_2 learns from val_3's residuals; val_1 from val_3 and val_2
  (`all`) or val_2 only (`last`); the test window (Phase 10) from all three. val_3 has no earlier
  window and gets no quantiles; generating one would mean rerunning every model.
- **Per quantile, signed:** each quantile's offset is the finite-sample conformal order
  statistic of the signed residuals (`ceil((n+1)q)`-th for upper, `floor((n+1)q)`-th for lower
  levels), so intervals can be asymmetric. Results are clipped at 0 and sorted per row.
- **Scale:** residuals are divided by a per-series scale from the 28 days before each window's
  origin: none, mean daily demand, or its square root (Poisson errors grow with the root), with
  a floor of 1/28. **Grouping:** one set of offsets for the whole horizon, per week or per day.
- **Base:** the point forecast (`point`, split conformal) for every model; for models with their
  own quantiles also `cqr` (their quantiles, interpolated between levels and held flat beyond,
  shifted by calibrated offsets); `empirical_quantiles` is also scored unchanged (`native`).
- **Choice:** all 18 combinations (3 scales x 3 groupings x 2 calibrations) are scored on val_2
  and val_1; the lowest mean WSPL per model and base is what Phase 10 applies. Choosing on the
  same windows makes the validation WSPL slightly optimistic; the test window is the honest check.
- **Adaptive conformal** is not built: it needs feedback inside the horizon, and actuals arrive
  only when a 28-day window ends, so with 2-3 windows it can barely adapt.
- Conformal fixes calibration, not sharpness: a model with poor point forecasts gets honest but
  wide intervals. Coverage is reported, not assumed, since errors across time are not strictly
  exchangeable.

**D-059: Phase 9 result: with conformal quantiles, TimesFM has the best WSPL; tuned LightGBM is
sixth.**
`make conformal`, M5, mean of val_2 and val_1, each entry at its lowest-WSPL combination of 18:
- **WSPL:** TimesFM with CQR 0.2504 (3.0 with covariates), 0.2509 (2.5), 0.2509 (3.0); then
  `empirical_quantiles` with CQR 0.2609, `linear_ridge` 0.2613, TimesFM 2.5 on its point
  forecast 0.2617, `empirical_quantiles` unchanged 0.2617, `dlinear` 0.2618, TimesFM 3.0 point
  0.2648, tuned LightGBM 0.2656, LightGBM 0.2674, `seasonal_mean` 0.2952.
- **Why the ranking differs from WRMSSE:** WSPL is scored at item x store only (D-023), where
  TimesFM already has the best point accuracy (D-057). LightGBM's advantage lies at the
  aggregated levels, which WSPL does not see. Quantiles for aggregated levels would need their
  own forecasts per level (they cannot be summed), which is outside this project's scope.
- **CQR beats conformal on the point forecast** for every TimesFM model (by 0.011-0.015), and
  its 99% intervals are narrower (7.3-7.7 units against 11.1-11.4) at the same coverage: TimesFM's
  own quantile shape carries information its mean does not.
- **Coverage:** conformal on point forecasts lands on the nominal level for every model (50%:
  0.49-0.51, 67%: 0.66-0.68, 95%: 0.949-0.955, 99%: 0.990-0.992). CQR is on target at 95% and
  99% but over-covers the inner intervals (50%: 0.545-0.576, 67%: 0.70-0.74); why is not yet
  examined. The unchanged empirical quantiles under-cover the 99% interval (0.972).
- **Chosen settings:** every point-based entry chose the square-root scale (as for Poisson-like
  errors), mostly with per-day offsets; CQR chose no extra scaling, since TimesFM's quantiles
  already scale with the series.
- The top three differ by less than 0.001, and each was picked from 18 combinations on the
  windows it is scored on, so they are not distinguishable here; the test window decides.
- Electricity (possibly memorised, D-051): TimesFM with CQR also best (2.5: 0.3456); no claim.

## Phase 10: final comparison (2026-12-06)

**D-060: The test plan is pre-registered in `docs/test_plan.md` before any test-window run.**
- It fixes the test window, every model's settings, the metrics, the conformal settings from
  Phase 9, when a difference counts (paired bootstrap over series and at least 3 of 4 window
  wins), and the business translation. The test runs refuse to start unless it says FROZEN and
  the git tree is clean.
- **One ensemble, decided before it is scored:** equal-weight mean of `lightgbm_tuned` (best at
  aggregated levels) and `timesfm_3p0` (best per series). It joins the plan only if it beats
  `lightgbm_tuned` on mean validation WRMSSE and in at least 2 of the 3 windows. No weights are
  tuned and no other combination is tried, so the check cannot overfit the validation windows.
- **Pretraining overlap (updates D-051):** TimesFM 2.5's model card lists GiftEvalPretrain, whose
  dataset table includes M5 (GluonTS, 30,490 daily series); the dates it covers are not stated,
  so the test window may be included. TimesFM 3.0's card lists GiftEvalPretrain excluding the
  datasets that overlap fev-bench, and fev-bench includes the M5 competition data, so 3.0 most
  likely did not see M5 (an inference, not a statement by Google). TimesFM 3.0 is therefore the
  foundation-model entry; 2.5 is reported without claims.
- **M5 licence (D-011):** still unverified; the Kaggle rules page cannot be read without a
  login. Raw data stays out of the repository.

**D-061: The pre-declared ensemble fails its rule and stays out of the test; the plan is frozen.**
`make ensemble`: `ens_lgbm_tfm3` (equal-weight `lightgbm_tuned` + `timesfm_3p0`) scores mean
validation WRMSSE 0.7724 (val_3 0.7941, val_2 0.7727, val_1 0.7505) against 0.7201 for
`lightgbm_tuned`, lower in 0 of 3 windows, so it fails.
- By level it does what the two members suggest: at item x store it matches TimesFM (0.8418
  against 0.8415; LightGBM 0.8651), but at the total level it is far worse than LightGBM (0.6471
  against 0.4767). A plain average gives up LightGBM's main strength.
- With conformal quantiles its WSPL is 0.2610 (point base), between tuned LightGBM (0.2656) and
  TimesFM 3.0 with CQR (0.2509).
- A combination that uses each model where it is strong (TimesFM per series, LightGBM for
  aggregates, reconciled across the hierarchy) is plausible from these numbers, but it was not
  pre-declared; it is noted as future work and not added now.
- `docs/test_plan.md` is set to FROZEN.


**D-062: The test window is run by one guarded module, once per model.**
`make final-run` (`pipeline/final_run.py`) is the only code that asks for the test window.
- **Guards:** it refuses to start unless `docs/test_plan.md` says FROZEN and no tracked file has
  uncommitted changes, so every test result points to a clean commit. The manifest
  (`reports/test_run_<dataset>_<tag>.json`) records the commit and the SHA-256 of the plan for
  every run. Untracked files (new reports) do not block, so the run can be resumed.
- **Settings are read, not chosen:** `lightgbm_tuned` from `configs/lightgbm_tuned.yaml`,
  `linear_ridge` from the setting in its validation report (the grid is not rerun), DLinear and
  TimesFM from `configs/models.yaml`. Each model is refit at the test origin on history up to
  that day; the training code of every model reads only up to the origin.
- **Scored once:** a model with a saved test forecast is skipped. `--redo NAME` exists for
  technical failures only and shows up in the manifest as `redone`.
- **Separate storage:** test forecasts go to `data/interim/test_forecasts/`, never next to the
  validation forecasts, so `make scoreboard` and `make conformal` cannot pick them up.
- Not run: `timesfm_3p0_cov` (D-056) and `ens_lgbm_tfm3` (D-061). `lightgbm_tuned` is run on M5
  only (it was tuned there).
- Tests: a baseline forecast of the test window does not move when the test days' actuals are
  changed (only its score does); the plan check, the dirty-tree check, skip, redo and manifest
  are covered.
- Runtime estimate (about 1 to 1.5 hours, +-50%): TimesFM about 25 min per model for one window
  (the 1.3 h of 8b was three windows), DLinear about 10 min, LightGBM two runs of a few minutes,
  the rest minutes.

**D-063: How the final report applies the frozen plan (written before the bootstrap ran).**
Written after `make final-run` printed the test WRMSSE of every model, but before any bootstrap,
test-window WSPL or business number was computed. It only settles details the plan leaves
implicit; it changes none of the plan's rules.
- **Bootstrap:** item x store series are drawn with replacement; every aggregation level is
  rebuilt from the drawn series (a series drawn twice counts twice in its store, state and the
  total), with scales and weights recomputed exactly as the scorer does. Implemented as
  count-weighted sums of per-series panels (`evaluation/bootstrap.py`): with every count 1 it
  equals the scorer to machine precision, and for other counts it equals the scorer run on
  physically duplicated series (both tested). WRMSSE: 500 resamples; WSPL and item x store
  RMSSE: 2,000; each with its own generator seeded 42. Intervals are 95% percentile intervals.
- **WSPL entries:** each model's entry is its method with the lowest validation WSPL in Phase 9
  (`timesfm_3p0 / cqr`, `lightgbm_tuned / point`). Calibration on test: `all` = val_3 + val_2 +
  val_1, `last` = val_1.
- **WSPL window wins:** WSPL exists for val_2, val_1 and test only (val_3 has no earlier window
  to calibrate on), so the plan's "at least 3 window wins" means all three.
- **Item x store RMSSE** gets an interval but no verdict: the plan names WRMSSE and WSPL as the
  primary comparison.
- **Business table:** each entry's conformal 0.835 / 0.975 / 0.995 quantiles are the stock levels;
  dollars use each item's sell price on the day, totals over the 28 days and 1,520 series.
- Electricity is not part of the final run or report (debug set, D-051).
- Already visible when this was written: `lightgbm_tuned` has lower WRMSSE than `timesfm_3p0` in
  all 4 windows (test 0.6869 against 0.8468), and tuned and untuned LightGBM are level on test
  (0.6869 against 0.6870) although tuning gained 0.012 on validation.

**D-064: Phase 10 result: LightGBM is better across the hierarchy, TimesFM 3.0 for item-level
probabilistic forecasts.**
`make final` on the test window (2016-04-25 to 2016-05-22), scored once on commit 4a3429a under
the frozen plan (SHA-256 a3c94cbf...).
- **Primary comparison, by the plan's rule** (95% bootstrap interval excludes 0 *and* enough
  window wins):
  - WRMSSE: `lightgbm_tuned` 0.6869 against `timesfm_3p0` 0.8468; interval of the gap +0.083 to
    +0.160; LightGBM lower in 4 of 4 windows and in every resample. **LightGBM better.**
  - WSPL (item x store, conformal quantiles): `timesfm_3p0 / cqr` 0.2440 against
    `lightgbm_tuned / point` 0.2551; interval -0.0155 to -0.0066; TimesFM lower in 3 of 3
    windows. **TimesFM 3.0 better.**
  - Item x store RMSSE (no rule): 0.8222 against 0.8360, interval -0.025 to -0.003.
- **The WRMSSE interval is shifted toward 0, so it is conservative.** The observed gap (0.160)
  sits at the interval's top. Checked after the run: bootstrap means are 0.7278 for LightGBM
  (full sample 0.6869, +0.041), 0.8502 for TimesFM 3.0 (+0.003), 0.7905 for `linear_ridge`
  (+0.019); the mean gap is 0.122. Explanation: LightGBM's accuracy at aggregated levels relies
  on errors cancelling across series, and drawing series with replacement breaks part of that;
  TimesFM's aggregate error is mostly a steady under-forecast, which resampling does not change.
  The interval method is kept as pre-registered; a bias-corrected interval would only move it
  away from 0.
- **By level:** TimesFM 3.0 is ahead from item x state down (item 0.830 against 0.844, item x
  state 0.824 against 0.839) and behind from store x department up (0.850 against 0.788; total
  0.900 against 0.499). Bias -0.119 against -0.062.
- **Same order as validation, all models lower on test** (LightGBM -0.033, TimesFM 3.0 -0.047
  against their validation means): an easier window, not a change in ranking.
- **Tuning did not carry over:** `lightgbm_tuned` 0.6869 against untuned 0.6870 (interval
  -0.012 to +0.010), after a 0.012 gain on validation.
- **Other models (no claims):** `linear_ridge` 0.7714 and DLinear 0.7728 are behind LightGBM but
  ahead of every baseline and of TimesFM; TimesFM 2.5 0.8426 (likely saw M5, D-060). All
  forecast weeks: week 3 is the hardest for every model.
- **Calibration on test:** conformal intervals stay close to nominal (95%: 0.948-0.958; 99%:
  0.990-0.993; point-based 50%: 0.48-0.51); CQR over-covers the 50% interval again (0.53-0.56).
  The unchanged empirical quantiles under-cover at 99% (0.971). The lower quantiles' hit rates
  are about 0.54 for every model because demand is 0 on about half the item-days and every lower
  quantile is clipped at 0, so `y <= q` holds there: zero-heavy data, not miscalibration.
- **Business translation** (order-up-to levels from the conformal quantiles; dollars are totals
  over 1,520 series and 28 days; each day is scored on its own, without carrying stock over, so
  this compares forecasts, not a full inventory policy): at 97.5%, TimesFM 3.0 with CQR holds
  12.8% less excess (\$554k against \$636k) at a similar stockout rate (2.51% against 2.42%) and
  similar shortfall (\$8.5k against \$8.4k); at 99.5%, 22.9% less (\$1.16M against \$1.50M) with
  stockouts 0.48% against 0.49%. At 83.5% the stockout rates differ (14.5% against 17.4%), so the
  two are not compared there.
- **Point errors in units and dollars** favour TimesFM (MAE 1.01 against 1.04; its median 0.95),
  as MAE rewards forecasts near the median on intermittent data (D-021); WRMSSE is the headline.
- **What this supports:** for hierarchy-wide planning (stores, departments, totals) a tuned global
  LightGBM is clearly better than zero-shot TimesFM 3.0 on this data; for item-level safety stock,
  TimesFM 3.0's own quantile shape, conformalized, is better calibrated per unit of width. One
  spring window, a 5% sample, one seed (plan, section 6).
- **Future work, not pre-registered:** a level-aware combination (TimesFM at item level,
  LightGBM for aggregates, reconciled), bias correction from pre-origin data, the full 30,490
  series.

## Phase 11: pipeline, Docker, monitoring (2026-12-06)

**D-065: The production forecast is tuned LightGBM with conformal quantiles, run by a small
in-project stage runner.**
`make forecast` forecasts the 28 days after the last day of data (2016-05-23 to 2016-06-19).
- **Model:** `lightgbm_tuned`, retrained on all history with its frozen settings; nothing is
  re-tuned. TimesFM 3.0 had the better item-level quantiles (D-064) but is not the production
  model: its weights are licensed for non-commercial use, it needs about 25 minutes and a model
  download per run against about a minute for LightGBM, and mixing LightGBM points with TimesFM
  quantiles could put a point forecast outside its own interval. Its item-level gain stays
  documented as the upgrade path.
- **Quantiles:** the Phase 9 combination of `lightgbm_tuned / point` (square-root scale, per-day
  offsets), calibrated on the residuals of all four scored windows (val_3, val_2, val_1, test).
  The evaluation is finished, so the test window can now serve as calibration data; it can no
  longer serve as an unseen check.
- **Stages** (`pipeline/orchestrator.py`): validate (Phase 2 rules, calendar covers the horizon),
  train, calibrate, publish. A stage's key hashes its parameters, its upstream keys and the git
  commit; a finished stage with the same key is reused, so changing only the conformal setting
  recalibrates without retraining. With uncommitted changes nothing is reused. Stages write into
  a temporary folder renamed into place only when finished, so a crash never leaves a result
  that looks complete.
- **Publish gate:** one row per series and day, finite, non-negative, quantiles in order, and a
  forecast total within 0.5x to 2x of the last 28 days' actual total. The bound is a wide guard
  against broken inputs (a unit or join error), set by judgement, not tuned on any result.
- **Outputs:** `data/outputs/forecast_<dataset>_<tag>_<start>.parquet` (not committed, like all
  data) and `reports/forecast_<dataset>_<tag>.md`, a forecast card with provenance (commit,
  dataset version, config hash), the checks passed, test-window accuracy and coverage of this
  kind of model, and point totals per store and week. Quantiles are not summed across series.
- **Why not Airflow or Prefect:** they add scheduling, retries and a UI but need a server or a
  heavy dependency; each stage here is a function with explicit inputs and outputs, so moving
  to one of them is mostly wrapping.

**D-066: Drift monitoring: input-drift PSI on 28-day blocks, and a labelled replay of the scored
windows; thresholds fixed before the first run.**
`make monitor` (`pipeline/monitor.py`, `monitoring/drift.py`).
- **Input drift** (known at once): per series, mean demand, share of zero days and price change
  over the 28 days before an origin, compared with the same statistics over the 13 blocks (one
  year) before, using PSI with the reference's deciles as bins. Block against block keeps like
  with like; a one-year mean varies less than a 28-day mean and would raise alarms on ordinary
  noise. Also counted: series that sold before but not at all in the latest block, and series
  that started inside it.
- **Performance** (known when actuals arrive): there are none after the last day of data, so the
  report **replays** val_3, val_2, val_1 and test as if they arrived one after another. Each
  window's quantiles are calibrated only on earlier windows and its accuracy is compared only
  with earlier windows; a test checks that changing a later window's actuals leaves earlier rows
  unchanged. val_3 has nothing earlier, so its accuracy and coverage alerts are `n/a`.
- **Thresholds** (`configs/models.yaml`, `monitoring`), set by judgement before the first run,
  not fitted to any result: PSI warn 0.10, alert 0.25 (the usual rule of thumb); WRMSSE alert
  above 1.10x the worst earlier window; |bias| alert above 10% of mean demand (tuned LightGBM
  was about 5% on test); coverage alert below 0.92 (95% interval) or 0.97 (99% interval), which
  leaves room for noise between windows.
- The latest block (the input of the production forecast) gets input drift only; its
  performance reads "awaiting actuals".
- The forecast card now reads the test-window accuracy and coverage from the final report
  instead of having them typed in.
- **Addendum (after the first run):** the latest block (2016-04-25 to 05-22) shows PSI 0.145 on
  mean demand and 0.105 on zero share (warn). Direction, checked afterwards: mean demand per
  series-day 1.447 against 1.294 over the year before and 1.250 in the same weeks a year earlier
  (+16% year on year, so not only the season); median share of zero days 0.571 against 0.643.
  The cause is not known from these numbers. The same days are the test window, where the model
  scored 0.6869 with coverage on target, so this input shift did not hurt accuracy: an input
  warning is a prompt to look, and only the performance checks can show damage.

**D-067: One Docker image, built from the lockfile; data and results are mounted, not copied.**
`Dockerfile` (root), `.dockerignore`, `make docker-build`, `make docker-forecast`,
`make docker-test`; details in `docker/README.md`.
- **Stages:** `builder` (uv installs dependencies from `uv.lock` first, cached, then the project
  non-editable, no dev tools), `runtime` (slim Python, the virtualenv, `configs/` and `docs/`,
  `libgomp1` for LightGBM, non-root user), `test` (builder plus dev tools and git; runs pytest).
  Patterns follow uv's Docker guide (lockfile sync in two layers, cache mount, bytecode, the
  image's own Python). The uv version defaults to the one installed locally.
- **No data in the image:** `data/`, `reports/`, `mlflow.db` and `mlartifacts/` are excluded
  from the build context and mounted at run time. This keeps the image small and shareable while
  the M5 licence check is open (D-011), and results land in the working copy. The container runs
  as the calling user so mounted files keep their owner.
- **Provenance inside the image:** with no `.git` folder, the build passes the commit and the
  number of changed tracked files; `tracking.get_git_commit` and `is_git_dirty` fall back to them
  only when git cannot answer, so local runs are unchanged. An unknown commit turns pipeline
  caching off.
- `make docker-forecast` forces every stage to rerun, so the container really trains and does
  not reuse stages computed outside it.
- Static tests check the stages, the non-root user, the ignored paths and the commit fallback;
  the image itself is tested by `make docker-test` on a machine with Docker (the development
  sandbox has none).
- **Addendum (after the first image build):** the production forecast trained locally (commit
  8398c71) and inside the image (commit 9064808, which changed only provenance code) are
  bit-for-bit identical: 42,560 rows, maximum absolute difference 0.0 for the point forecast and
  all nine quantiles. The full suite (282 tests) passes inside the test image as locally. The
  first build took about 30 minutes, mostly copying the virtualenv and exporting layers, not
  downloading; the runtime image is 2.63 GB on disk (575 MB compressed). MLflow's warning that
  it cannot find git inside the image is silenced (`GIT_PYTHON_REFRESH=quiet`): the image has
  no git on purpose, and provenance comes from the baked-in commit.

## Phase 12: release (2026-12-06)

**D-068: Release 1.0.0; nothing new is evaluated after the test window was spent.**
- **No new models now.** Phase 5's open items (ETS/Theta, a yearly-seasonal baseline) and the
  level-aware LightGBM + TimesFM combination of D-061 are listed as future work, not added: any
  model built after the test results are known cannot be judged fairly on that window, because
  it would be chosen knowing what it had to beat. A fair check for them would need new unseen
  data, such as the competition's later 28 days (a Kaggle late submission, or the organisers'
  released actuals, scored under a plan frozen first).
- **CI** (green on every recent commit, about a minute per run) now also reports test coverage.
  A coverage floor is set from a measured value, a few points below it, so coverage cannot drop
  unnoticed; it is a signal of untested code, not a target.
- **Version** 1.0.0 in `pyproject.toml` and `forecast_lab.__version__` (a test keeps them equal),
  `CHANGELOG.md`, and a git tag `v1.0.0` as the fixed snapshot the write-up points to.
- **Addendum (12b):** measured coverage at v1.0.0 is 73% (lines and branches, 282 tests); the
  floor is 70% in CI, `make cov` and `pyproject.toml`. The core is near fully covered (metrics
  100%, drift 99%, bootstrap 98%, conformal 95%, orchestrator 96%); most uncovered lines are
  command-line `main()` functions and one-off TimesFM probes that need the real data. The README
  is rewritten for three readers (results, how it works, where every number comes from), with a
  model card (`docs/model_card.md`); `tests/test_docs.py` fails if their headline numbers stop
  matching `reports/final_*.json`.
- **Addendum (12c):** a fresh clone of the repository, pointed at the same data, regenerated every
  committed report exactly (`git diff` empty) except the validation scoreboard, which gained the
  two `ens_lgbm_tfm3` rows: it had been committed in Phase 9, before the ensemble's forecasts
  existed; every other number in it was unchanged. It was refreshed, and v1.0.0 was tagged.
- **Fix (after v1.0.0):** the MLflow experiment stores its artifact folder as an absolute host
  path, but `make docker-forecast` mounted it at `/app/mlartifacts`, so that run's metrics and
  tags reached `mlflow.db` while its artifact files stayed inside the container and were lost.
  The folder is now mounted at its host path. The README is rewritten in plain language, with a
  glossary and a section on checking every number in the reports and in MLflow.
