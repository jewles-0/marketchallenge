# TSA daily features

Use `features.csv` for both the multiple regression and machine learning models.
Each row represents one target date. The outcome is `count`, measured in passengers.

## Source and coverage

The input is `data/tsa_daily_2026-12-11.csv`, the frozen snapshot containing daily
counts from January 1, 2019 through December 10, 2026. It has one observation per
calendar day and no missing counts. We calculated lags before selecting the
modeling dates so the first training rows could use earlier observations.

The exported table contains 1,439 rows, 13 columns, and no missing values.

## Column guide

| Column | Role | Meaning |
|---|---|---|
| `date` | Identifier | Calendar date being predicted. |
| `count` | Outcome | Actual TSA passenger count on that date. Keep it out of the predictor list. |
| `day_of_week` | Predictor | Monday = 0 through Sunday = 6. For regression, treat weekday as categorical. |
| `month` | Predictor | January = 1 through December = 12. For regression, treat month as categorical if estimating separate monthly effects. |
| `week_ending_sunday` | Grouping key | Sunday ending the target date’s Monday–Sunday reporting week. |
| `lag_7` | Predictor | Actual count exactly 7 calendar days before the target date. |
| `lag_364` | Predictor | Actual count exactly 52 weeks earlier, preserving the weekday. |
| `prior_4_same_weekday_mean` | Predictor | Average of the counts 7, 14, 21, and 28 days before the target date. |
| `split` | Row selection | Team-defined train, validation, test, or live period. |
| `is_thanksgiving` | Predictor | 1 on Thanksgiving Day and 0 otherwise. |
| `is_christmas` | Predictor | 1 on December 25 and 0 otherwise. |
| `is_new_year` | Predictor | 1 on January 1 and 0 otherwise. |
| `is_easter` | Predictor | 1 on Easter Sunday and 0 otherwise. |

## Shared date splits

| Split | First date | Last date in this file | Rows |
|---|---|---|---:|
| train | 2023-01-02 | 2024-12-29 | 728 |
| validation | 2024-12-30 | 2025-12-28 | 364 |
| test | 2025-12-29 | 2026-12-06 | 343 |
| live | 2026-12-07 | 2026-12-10 | 4 |

Use validation for model choices. Score the chosen models once on the test period.
The four live rows contain observed outcomes because the snapshot extends through
December 10. Keep those rows out of model selection.

## Forecast timing and leakage check

Calendar predictors are known in advance. For count-based predictors, use only
counts TSA had published by the forecast time. The newest count needed for
`lag_7` and `prior_4_same_weekday_mean` is from 7 days before the target.
For example, a December 17 forecast requires the December 10 count. A December 18
forecast requires the December 11 count, which is beyond this snapshot.
`lag_364` uses the count from 364 days before the target.

The leakage test increased all counts from December 7, 2026 onward and rebuilt
the table. Every predictor through December 7 stayed identical. The frozen file
contains dates and counts only. It cannot verify original publication times or
reconstruct revisions made after a historical forecast.

## Reproduce from the repository root in Windows PowerShell

1. Build the CSV with `.\.venv\Scripts\python.exe .\build_features.py`.
2. Run the leakage check with `.\.venv\Scripts\python.exe .\test_build_features.py`.