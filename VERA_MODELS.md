# Person 6: seasonal baselines, growth regression (Option A), contract logistic regression (Option B)

Rebuild everything (about 30 seconds, no internet needed):

```bash
python person6/person6_models.py
```

Inputs are files already in the repo: `features.csv`, `data/tsa_daily_2026-12-11.csv` (TSA counts through
2026-12-10), `kalshi_history.csv`, `kalshi_entry_prices.csv`. Kaitlyn's predictions
(`person6/kaitlyn_regression_predictions.csv`, copied from `kaitlyn-branch`) are only used for the comparison table.
All outputs go to `person6/outputs/`.

## Method

**Target.** The TSA checkpoint count on one date (daily, KXTSAD) and the Monday to Sunday average (weekly, KXTSAW).

**Forecast horizon and cutoff.** Every count used as input is dated at least 7 days before the target
(`lag_364` and the 28-day growth window ending at t-7, as in `features.csv`), so each daily forecast can be made
a week ahead. The shared splits apply: train 2023-01-02 to 2024-12-29, validation 2025 (from 2024-12-30),
test 2025-12-29 to 2026-12-06. The live forecasts refit on data through 2026-12-06.

**Daily point forecasts.**

| Name | Formula |
|---|---|
| 364-day reference | ŷ_t = y_{t-364} (same weekday last year; kept as a separate reference) |
| Prior 4 same weekdays | ŷ_t = mean(y_{t-7}, y_{t-14}, y_{t-21}, y_{t-28}) |
| 364-day × recent growth | ŷ_t = y_{t-364} × g_t, g_t = last 28 days ÷ same 28 days a year earlier (ending t-7) |
| **Growth regression (Option A)** | log(y_t / y_{t-364}) = β·log g_t + Σ γ_h·Δflag_{h,t}, then ŷ_t = y_{t-364}·exp(fitted value) |

Δflag_{h,t} is a holiday flag on date t minus the same flag on t-364, for 7 holidays (New Year, Easter, Memorial Day,
July 4, Labor Day, Thanksgiving, Christmas), both "within ±3 days" and "the day itself". It is non-zero only when
a holiday moved relative to the aligned day last year, which is exactly where the 364-day reference breaks
(for example Thanksgiving falling one week later, or Christmas changing weekday).

Why this differs from Kaitlyn's regression: hers predicts the *level* of the count from weekday, month, holiday and
lag terms. Option A predicts *growth versus last year*, so seasonality comes from last year's count itself and the
regression only has to explain the (small, stable) growth and the holiday shifts.

**Specification choice (on validation only).** Fit on the train split, scored on 2025
(`growth_regression_spec_selection.csv`):

| Spec | β (log growth) | Val MAE | Val RMSE | Val bias |
|---|---:|---:|---:|---:|
| intercept + weekday + shifts | 0.77 | 87,419 | 121,002 | -49,892 |
| **no intercept + shifts (chosen)** | 0.92 | 79,193 | 114,049 | -3,719 |
| no intercept, ±3-day shifts only | 0.92 | 83,008 | 124,902 | -3,809 |

With an intercept, the model learns 2023's post-COVID catch-up growth as a constant and over-forecasts 2025 by about
50k a day. Without an intercept, zero recent growth means zero predicted growth, which is the sensible default.

**Turning a point forecast into a probability.** P(YES) = share of forecast × exp(e) that meets the contract,
where e are the same model's log errors on *earlier* out-of-sample dates (validation onward, at least 7 days
before the target). This uses the exact contract rule (≥ for KXTSAD, > for KXTSAW). It is clipped to [0.01, 0.99].
Weekly probabilities use **weekly-average errors** from earlier weeks at the same entry weekday (same number of
published days), not averaged daily probabilities. The weekly forecast at an entry day uses TSA's published days plus
daily forecasts for the rest (shared `weekly_from_daily`, `published_through`).

**Option B.** A logistic regression on settled weekly contracts:
logit P(YES) = a + b·z + c·z·days_known (B1), plus d·logit(market mid) (B2),
with z = log(forecast ÷ threshold) ÷ sd of earlier weekly log errors (from Option A). Trained on 2025 contracts
(2,842 contract × entry-day rows), scored on 2026. Note that each contract appears once per entry day, so training
rows are not independent.

## Validation

**Daily point accuracy** (`daily_model_comparison.csv`, same dates as Kaitlyn's file):

| Model | Val MAE | Val RMSE | Test MAE | Test RMSE | Test bias |
|---|---:|---:|---:|---:|---:|
| 364-day reference | 81,593 | 125,334 | 90,475 | 138,887 | -18,166 |
| Prior 4 same weekdays | 160,563 | 216,196 | 171,167 | 239,380 | -6,778 |
| 364-day × recent growth | 83,970 | 126,075 | 81,197 | 136,037 | -2,148 |
| **Growth regression (A)** | **79,193** | **114,049** | **77,883** | **129,141** | -3,589 |
| Kaitlyn OLS (levels) | 101,760 | 131,596 | 112,243 | 155,623 | -78,969 |

Option A is the most accurate daily model on both validation and test, about 3.4% average error.
The prior-4-weekdays mean is much worse because it misses seasonal turns (summer, Thanksgiving, Christmas).
Chart: `validation_mae_by_week.png`.

**Brier score against Kalshi** (`brier_tables.txt`). Lower is better.

Weekly KXTSAW, 80 weeks (2025-05-25 to 2026-12-06), quotes at noon ET, spread ≤ 10¢:

| Entry day | Contracts | 364-day ref | Growth × ref | Option A | Kalshi mid |
|---|---:|---:|---:|---:|---:|
| Mon (0 days known) | 864 | 0.0389 | 0.0335 | 0.0326 | **0.0316** |
| Wed (2) | 1,073 | 0.0295 | 0.0262 | 0.0259 | **0.0207** |
| Fri (4) | 1,089 | 0.0244 | 0.0196 | 0.0182 | **0.0158** |
| Sun (4) | 1,106 | 0.0231 | 0.0192 | 0.0183 | **0.0121** |

Daily KXTSAD, 375 traded contracts (2026-10-09 to 2026-12-10): Option A 0.0988, 364-day reference 0.0865,
Kalshi price about 24 hours before close 0.0746. The market price there already knows more recent days than a
7-day-ahead model does, so this comparison favours the market.

Option B on 2026 weekly contracts (Mon entry): B1 0.0423, B2 (with market) 0.0388, Option A 0.0402, Kalshi 0.0344.
Calibrating with a logistic layer did not help, and adding the market price moves the model toward the market but
still does not beat it.

**Calibration** (Option A, weekly Monday entry): forecasts in the 10 to 30% bucket came true 19% of the time,
50 to 70% → 59%, 70 to 90% → 89%. Probabilities are reasonably honest. The model is slightly overconfident in the
tails (it says 4% and the result happens 9% of the time), so very cheap or very expensive contracts need care.

## What this means for betting

- Option A is the best point forecaster the team has, and it is close to the market on Monday weekly entries
  (0.0326 vs 0.0316), but **Kalshi's price is better calibrated at every entry day and in the daily market.**
  Following the brief, we should assume the market is right unless we can explain a specific disagreement.
- The model is most useful early in the week (Monday, nothing published yet), and on weeks where a moved holiday
  breaks last year's pattern, which the shift terms are built for. The Christmas and New Year weeks are the obvious
  test.
- Sensible rule: only bet where Option A disagrees with the mid price by more than the backtest's typical Brier gap,
  at a small stake, and hold cash otherwise.

## Live forecasts (data through 2026-12-10)

`live_daily_forecasts.csv` and `live_weekly_threshold_probabilities.csv` (refit through 2026-12-06):

- Week ending 2026-12-13: 4 days known, forecast average 2,309,554.
- Week ending 2026-12-20: 0 days known, forecast average 2,524,206. Recent growth for 18 to 20 December uses the
  latest 28 published days, so those days have a longer horizon than in the backtest, and the spread is probably
  understated.

Refresh TSA data (`python scrape_tsa.py`) and re-run before using these for a bet.

## Limitations

- Errors before 2025 are in-sample for the train fit, so probabilities need about 20 earlier out-of-sample weeks;
  weekly market scoring therefore starts at the end of May 2025.
- The daily market history only covers October to December 2026 (62 days).
- The holiday-shift effects rest on only two training years, so each holiday shift has very few examples.
- TSA revisions after the snapshot are not reflected.
