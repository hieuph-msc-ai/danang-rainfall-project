# Rainfall ML project audit

## What the current validation numbers say

The table supplied in the conversation matches the saved 2025 validation
results for the legacy eight-location pipeline. Random Forest tuned has the
best MAE/RMSE/R² among the listed learned regressors, but persistence was
omitted from that table. The saved baseline results show:

| Model | MAE | RMSE | R² | Wet MAE | Wet RMSE |
|---|---:|---:|---:|---:|---:|
| Persistence (`rain[t]` → `rain[t+1]`) | **0.2525** | 1.0242 | 0.3966 | 0.6576 | 1.6888 |
| Random Forest tuned | 0.2622 | **0.9519** | **0.4788** | **0.6056** | **1.5773** |
| XGBoost | 0.2650 | 0.9668 | 0.4623 | 0.6117 | 1.6024 |

Metric choice changes the winner: persistence has the lowest overall MAE, while
RF tuned has the lowest RMSE and best R²/wet-period errors. The repeated Median
row in the pasted table appears to be a formatting duplicate.

## Data and evaluation findings

1. **The old ML data has eight rows per hour but only six distinct model grids.**
   Hai Chau/Son Tra and Cam Le/Ngu Hanh Son have exactly identical validation
   targets and weather features at every timestamp. Only the input `longitude`
   differs because it is the administrative point coordinate. That duplicates
   two grid time series and gives them double weight in fitting and scoring.
   The legacy validation has 70,080 rows; the unique-grid validation has 52,560.
   The new `ml.training.xgboost_unique_grids` path collapses the duplicates and
   records the grid mapping.

   A full database comparison found 43,344 common timestamps per duplicate
   pair. `rain`, temperature, humidity, precipitation, wind speed/direction,
   and cloud cover match exactly. `surface_pressure` does not: the absolute
   difference averages 2.43 hPa for Cam Le/Ngu Hanh Son and 0.41 hPa for Hai
   Chau/Son Tra. Stored elevations differ by 21 m and 4 m respectively, so this
   is consistent with an elevation-related pressure adjustment. The unique-grid
   script currently averages repeated numeric fields; for pressure, a future
   version should explicitly choose a representative grid value or derive a
   consistent elevation-adjusted value instead of silently treating the mean
   as a direct grid observation.

2. **Lag/rolling features previously crossed timestamp gaps.** The target
   builder already rejected a next row unless it was exactly one hour later,
   but lag and rolling builders used row offsets without checking elapsed time.
   `ml/feature_engineering.py` now starts a new history segment after a gap.
   The currently frozen train/validation rows appear hourly and complete, so
   this is primarily a protection against future collection gaps.

3. **The test period has a much drier target distribution than validation.**
   In the legacy data, 2025 validation has 35.58% wet hours, mean rain 0.338
   mm/h, and P99 5.7 mm/h. Test data (2026-01-01 through 2026-12-09) has 26.52%
   wet hours, mean 0.125 mm/h, and P99 1.9 mm/h. The number of hours at or above
   10 mm/h drops from 226 to 15. This explains much of the lower test MAE and
   means test results do not establish a general improvement by themselves.
   A same-calendar-window comparison still shows a major shift: validation
   through Dec 9 has 34.30% wet hours and mean 0.347 mm/h.

4. **Rare heavy rain is not represented by a wet/dry classifier.** Validation
   has 226 of 70,080 rows at or above 10 mm/h (0.32%); the 2026 test has only
   15. A classifier trained on `rain > 0` addresses dry versus any rain, not
   the rare intensity categories. Report threshold metrics separately at
   1, 5, and 10 mm/h, including support counts and PR-AUC/recall.

5. **Feature selection currently has limited benefit.** The original
   `ml.analysis.feature_selection` reports highly correlated pairs; it does not
   remove features. The unique-grid training script now runs mutual-information
   selection on train only and compares top-15 features against all 27. On
   2025 validation, the selected-feature model is worse on F1, recall, R², MAE,
   and RMSE (precision improves only from 0.7994 to 0.8006). Keep all features
   for this experiment unless a future time-based selection experiment shows
   repeatable gains.

6. **Labels are from Open-Meteo `ecmwf_ifs`, not independent rain gauges.**
   These results quantify prediction of that model-derived series. For an
   operational forecast claim, inputs at time `t` must be data actually
   available at issuance time; retrospective archive values may not reproduce
   real-time availability or latency.

## Training implementation changes

- `ml/feature_engineering.py` now prevents lag and rolling windows from
  crossing hourly gaps, checks duplicated-grid rainfall targets, and collapses
  the eight administrative locations to one row per the six unique forecast
  grids before building lags and rolling features.
- The shared `ml.config` feature lists now feed the nine fully covered added
  archive variables into the legacy Random Forest, XGBoost, feature-selection,
  and LSTM/GRU pipelines. Wind directions at 10 m and 100 m use sine/cosine
  components; grid latitude/longitude replace administrative point longitude.
- `boundary_layer_height` and `total_column_integrated_water_vapour` are stored
  and available to EDA, but excluded from the common training feature set
  because the archive does not provide them across the full training period.
- `ml/training/xgboost_unique_grids.py` builds six-grid hourly data, performs a
  chronological train/validation split, compares two-stage XGBoost with
  train-only MI feature selection and persistence, and records classification
  and regression metrics.
- Outputs for that experiment are in the ignored/generated directory
  `ml/outputs/xgboost/unique_grids/`.

## Clean six-grid benchmark run

`ml.training.next_hour_benchmark` builds and saves one dataset row per unique
grid/hour. It found six grids and 86,688 duplicate grid-hours where
`surface_pressure` differed. Rain had no duplicate-grid conflicts. The base
feature set excludes surface pressure; a separate ablation uses the mean of
the duplicate pressure values. Train/validation/test-diagnostic rows were
157,674 / 52,560 / 49,680. The 2026 split ends on Dec 11 in this DB snapshot.

| Validation model | MAE | RMSE | R² | Wet MAE | Wet RMSE | Within ±0.5 mm/h |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost log1p target | **0.2379** | 0.9696 | 0.4692 | **0.5734** | 1.6043 | 90.96% |
| XGBoost two-stage, no pressure | 0.2431 | 0.9692 | 0.4696 | 0.5931 | 1.5971 | 89.55% |
| Persistence | 0.2618 | 1.0471 | 0.3809 | 0.6711 | 1.7109 | 90.25% |
| XGBoost raw target | 0.2652 | 0.9346 | 0.5068 | 0.6021 | 1.5360 | 88.75% |
| Random Forest | 0.2731 | **0.9212** | **0.5208** | 0.6215 | **1.5084** | 87.48% |
| XGBoost Tweedie | 0.2546 | 0.9853 | 0.4518 | 0.6171 | 1.6254 | 89.23% |

This initial benchmark uses fixed settings, not a full hyperparameter search.
The lowest MAE model is not the lowest RMSE/R² model. The log1p regressor also
predicts nonzero rain for nearly every validation row when interpreted with a
zero cutoff, so its wet/dry F1 is only 0.583 despite the best MAE. A proper
classifier/amount model is preferable when dry-hour detection matters.

The pressure ablation barely changes validation scores: two-stage MAE is
0.2534 without pressure vs 0.2527 with averaged pressure; RMSE is 1.0183 vs
1.0184 and R² is 0.4145 vs 0.4144. The test-diagnostic differences also change
direction by metric. This is not enough evidence to justify the ambiguous
averaged value, so keep pressure out of the canonical feature set for now.

Rain-event detection remains weak at high thresholds. On validation, 175 rows
are at least 10 mm/h; the two-stage model recalls 4.6% at its fixed probability
cutoff, while direct XGBoost and Random Forest amounts recall about 16–17% at a
10 mm/h amount cutoff. Threshold-specific classifiers and threshold selection
on validation are the next useful experiment. Test-diagnostic scores are saved
but should not be used to choose the model: 2026 is much drier and was already
examined in earlier comparisons.

Generated benchmark datasets, models, per-model predictions, tolerance scores,
and event-threshold scores are under
`ml/outputs/next_hour_benchmark/` (ignored by git).

## Recommended next steps

1. Rebuild train/validation/test datasets and retrain RF, tuned RF, XGBoost,
   LSTM, and GRU after this feature-list change. Previously saved model bundles
   were trained with the old columns and cannot be used with the new schema.
2. Keep validation for model/threshold choices. Since the 2026 test metrics
   have already been generated and compared across models, treat that period
   as an observed benchmark rather than a pristine final test if decisions were
   made from its results. Use a later untouched period or rolling-origin
   evaluation for a final claim.
3. Add event-level scores for `rain >= 1`, `>= 5`, and `>= 10` mm/h; show the
   number of events, precision, recall, F1, and PR-AUC. Also report wet-only
   MAE/RMSE and overall MAE/RMSE/R².
4. Consider log1p or a two-stage model for rainfall amount, but check
   back-transformation bias and select any calibration on validation only.
   Compare against persistence on the exact same grid/time rows.
6. Add block-based uncertainty intervals by week or rainfall event. Hourly
   errors are autocorrelated, so treating 52,560 hours as independent would
   make uncertainty look too small.

