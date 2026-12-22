# TSA Passenger-Volume Prediction Data

A small Python project for collecting TSA checkpoint daily passenger counts and producing a baseline weekly forecast for Kalshi TSA average-check-ins markets.

## Project summary and where everything is

**Finding.** No model we built beat the Kalshi market out of sample. On 264 matched test contracts, the Kalshi midpoint
had a Brier score of 0.100, compared with 0.115 for our best model (validation-weighted ensemble) and 0.121 for the
growth regression. The growth regression looked about 12% better than Kalshi on 2025 validation, but it was 29% worse
on the untouched 2026 test. Kalshi's threshold prices showed no arbitrage after the bid-ask spread.

**Strategy used (approved by the CA).** Trust the market. Bet only on contracts where the Kalshi midpoint is at least
96% confident, round that probability to 100%, and use the minimum stake. In backtests, this rule picked 89 weekly
events (46 in 2025 validation, 43 in 2026 test) and got all 89 right. Zero misses in 89 still allows a true miss rate
of up to about 3%.

**Final bets (all 5 won).** Logged in `bet_log.csv`, with settled values from Kalshi. Mean Brier score 0.0012:
three bets at 100% scored 0, and two at 94.5% scored 0.0030 each. $4.95 was staked in total, for $0.05 profit before fees.

| Area | Owner | Main files |
|---|---|---|
| Data scraping, Kalshi history, baseline, nowcast, market backtest | Juliana | `scrape_tsa.py`, `fetch_kalshi.py`, `DATA_SOURCES.md`, `forecast_tsa.py`, `backtest_tsa.py`, `market_backtest.py`, `data/tsa_daily_2026-12-11.csv` |
| Cleaning, features, exploration | Kavya | `build_features.py`, `features.csv`, `FEATURES.md`, `explore_data.py`, `EDA.md`, `figures/` |
| Multiple linear regression | Kaitlyn | `multiple_regression.ipynb`, `regression_*.csv`, `pred_regression.csv` |
| XGBoost, Ridge, ensembles | Eva | `eva_models.py`, `EVA_MODELS.md`, `eva_*.csv`, `pred_*.csv`, `xgb_*_importance.csv` |
| Evaluation, calibration, Brier vs Kalshi | Lynna | `lynna_evaluation.py`, `lynna_*.csv`, `lynna_final_evaluation.txt`, `candidate_inputs.csv` |
| Growth regression, contract logistic regression, market rows | Vera | `person6_models.py`, `VERA_MODELS.md`, `brier_tables.txt`, `weekly_market_rows.csv`, `daily_market_rows.csv`, `live_*.csv` |
| Bets placed and results | Team | `bet_log.csv` |
| Market efficiency, confidence-threshold rule, report tables | Eva | `competition_strategy/`, `confidence_thresholds/`, `market_microstructure/`, `generate_model_and_comparison_figures.py`, `model_comparison_outputs/` |

Run order to reproduce: `build_features.py`, then `eva_models.py`, then `person6_models.py`, then `lynna_evaluation.py`
(the notebook can run any time after `features.csv` exists). `python -m pytest -q` runs the checks.

## Collection window

- **2019:** preserve seasonal shape, but do not use raw 2019 levels.
- **2020–2022:** COVID-disrupted; exclude from recent-growth calculations.
- **2023 onward:** primary modeling window.
- **2023–today:** scrape and retain by default.

TSA publishes checkpoint counts; Kalshi weekly contracts settle on the arithmetic mean of daily counts from Monday through Sunday. The scripts export the same Mon–Sun convention.

## Setup

Use Python 3.12. The system `python3` may point to another interpreter, so create and activate the project virtual environment explicitly:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import pandas, requests, bs4; print(pandas.__version__)"
```

The ML packages (`statsmodels`, `xgboost`, `shap`) are in `requirements.txt` too. **On a Mac, XGBoost also needs the OpenMP runtime**, which pip cannot install. Install [Homebrew](https://brew.sh) if you don't have it, then:

```bash
brew install libomp
python -c "import statsmodels, xgboost, shap; print('ML packages OK')"
```

Without it, `import xgboost` fails with `libxgboost.dylib could not be loaded`.

If pandas reports `ModuleNotFoundError`, do not combine `pip install` with `python3` from a different environment. Always use `python -m pip` after activation or run `.venv/bin/python` directly.

## Scrape and update

With the virtual environment activated:

```bash
python scrape_tsa.py
python scrape_tsa.py --start-year 2019 --end-year 2026
```

Alternatively, without activation:

```bash
.venv/bin/python scrape_tsa.py
.venv/bin/python model_tsa.py --daily tsa_daily.csv --growth-weeks 6
```

The default run writes:

- `tsa_daily.csv`: deduplicated daily counts
- `tsa_weekly.csv`: Monday-through-Sunday average by week-ending Sunday

Run the scraper every morning. TSA may revise counts before a market expires, and revisions are retained by re-running the update. The scraper de-duplicates each date and keeps the most recently fetched row.

A frozen snapshot for model building lives in `data/tsa_daily_2026-12-11.csv` (data through 2026-12-10).

### Kalshi market history

```bash
.venv/bin/python fetch_kalshi.py
```

Writes `kalshi_history.csv`: every settled weekly (`KXTSAW`, since July 2021) and daily (`KXTSAD`, since October 2026) TSA market from Kalshi's public API, with threshold, last price, volume, result and settled value. See [DATA_SOURCES.md](DATA_SOURCES.md) for sources, settlement rules and known gaps.

## Baseline forecast

```bash
python model_tsa.py --daily tsa_daily.csv --growth-weeks 6
python model_tsa.py --daily tsa_daily.csv --week-ending 2026-06-07 --growth-weeks 6
```

The baseline:

1. finds the same week 364 days earlier to keep weekday alignment;
2. compares the most recent 6 weeks with their 364-day-aligned weeks;
3. uses the median year-over-year growth from 2023 onward; and
4. applies that growth to the aligned prior-year weekly count.

This is deliberately a baseline, not a final market forecast. Thanksgiving, Easter, Christmas, major federal holidays, travel advisories, weather, fare changes, school schedules, and revisions can materially change outcomes.

## Data-quality notes

- Use the settled outcome page for backtesting; TSA revisions supersede earlier values.
- Keep COVID years in the archive but exclude them from growth estimates.
- Do not compare a week to the exact calendar date one year prior; use 364 days (52 weeks).
- Mark holiday weeks explicitly before blending or calibrating models.
- Holiday weeks may publish late, especially over federal holidays.

TSA posts 2026 data on the current passenger-volumes page:

```text
https://www.tsa.gov/travel/passenger-volumes
```

The scraper uses that page for the current year and `/2025`, `/2024`, and older year-specific pages only for historical years.

## Modeling roadmap

The objective is to produce calibrated probabilities for TSA passenger-volume events, particularly Kalshi's weekly `KXTSAW` average-daily-count contracts and daily `KXTSAD` contracts. The model should be tested against out-of-sample settled outcomes before those probabilities are compared with market prices.

### Target definitions

The model maintains two separate targets:

- **Weekly target:** the arithmetic mean of the daily checkpoint counts for Monday through Sunday. The week is labeled by its Sunday date.
- **Daily target:** the TSA count for one calendar date. `KXTSAD` contracts may also resolve to a threshold or interval rather than a raw count, so the final forecast should output a probability distribution over that exact event definition.

A partial week must be excluded until every day in the Monday–Sunday period has been published and reconciled. For a future week, missing days should remain inside the uncertainty distribution rather than being replaced with historical defaults.

### Data preparation

`tsa_daily.csv` is the authoritative raw daily dataset produced by `scrape_tsa.py`. `tsa_weekly.csv` is the derived Monday–Sunday settlement series.

Preparation rules:

1. Parse dates as timezone-naive calendar dates in ISO format.
2. Remove duplicate dates, retaining the most recently scraped TSA value.
3. Preserve all calendar days from 2019 onward.
4. Re-run the scraper on the update schedule; revisions replace previously scraped values.
5. Use complete weeks only for weekly modeling and backtesting.
6. Exclude 2020–2022 from post-COVID trend estimates, but retain 2019 as a seasonal reference and 2023 onward as the primary comparable period.
7. Version raw and processed snapshots when possible, because later revisions should not silently change earlier backtest labels.

A reproducible feature table should contain at least:

- `week_ending_sunday`
- `daily_count` or `weekly_average`
- calendar year, month, ISO week, day of week
- 364-day-aligned prior-year count
- 364-day-aligned prior-year weekly average
- 4-, 6-, and 8-week recent growth rates
- 2019 seasonal percentile or analogue
- holiday flags and days relative to holidays
- COVID-period indicator
- missing-day and revision indicators
- percentage and absolute change from the last 52 weekly observations

### Holiday and seasonal features

Holiday effects should be encoded as binary or distance-based features rather than as one generic “holiday” category. A seasonally adjusted model should consider:

- New Year's Day
- Martin Luther King Jr. Day
- Presidents' Day
- Memorial Day
- Juneteenth
- Independence Day
- Labor Day
- Columbus/Indigenous Peoples' Day
- Veterans Day
- Thanksgiving
- Christmas
- Easter
- summer travel periods
- school and event travel patterns when supported by data

The week containing a holiday should be compared with the corresponding 364-day-aligned week, because holidays move between calendar dates and weekdays. Weather, airport disruptions, travel advisories, fares, and government shutdowns should be added only if a reliable, publicly available, lag-corrected source is available.

## Candidate forecasting models

Start with simple baselines, then compare increasingly flexible models using the same walk-forward protocol.

### 1. 364-day baseline

Forecast the target week using the count from 364 days earlier:

$$
\hat y_t = y_{t-364}
$$

This baseline keeps weekday alignment and is a strong reference class for a 52-week seasonal pattern.

### 2. Recent-growth baseline

Take the aligned prior-year count and multiply it by the median year-over-year growth observed over the latest 4, 6, or 8 complete comparable weeks:

$$
\hat y_t = y_{t-364}\left(1 + \operatorname{median}(g_{t-k})\right)
$$

The model compares a robust recent trend with the 364-day-aligned series. Sensitivity to the 4-, 6-, and 8-week windows will be reported.

### 3. Recent-level or rolling-window baseline

Use rolling medians and trimmed means of:

- the latest 4, 6, or 8 weekly counts;
- analogous weeks from the previous 52-week period; and
- corresponding weeks in 2023–2025.

A rolling model captures a changing level but can be too sensitive to a short-lived disruption.

### 4. Linear seasonal and holiday regression

Fit a transparent regression with post-COVID observations and only features justified by the data:

$$
y_t = \beta_0 + f(\text{week of year}) + \beta^{T}H_t + \beta_1 t + \epsilon_t
$$

Possible specifications include:

- an annual trend with cyclic Fourier terms for seasonality;
- year-over-year growth rather than raw counts;
- dummy variables for major holidays and holiday-adjacent weeks;
- interactions between holidays and recent travel growth;
- robust regression to reduce sensitivity to shocks; and
- regularized ridge or elastic-net models for a larger feature set.

### 5. Autoregressive and state-space models

Candidate time-series models include:

- ARIMA or SARIMA;
- dynamic regression with holiday and trend features;
- autoregressive features such as $y_{t-1}$, $y_{t-7}$, and $y_{t-364}$;
- exponential smoothing; and
- structural state-space models with trend and seasonal components.

The primary validation criterion is out-of-sample forecast accuracy, not low in-sample $R^2$.

### 6. Gradient-boosted and ensemble models

For a sufficiently large validation set, tree-based or gradient-boosted models can combine seasonal, holiday, level, and growth features. Their results should be compared with transparent baselines. An ensemble may be a weighted blend of:

- the 364-day baseline;
- recent-growth forecast;
- the holiday regression; and
- a time-series or regularized model.

Weights should be chosen using only training and validation data. Equal weights are a valid defensible benchmark.

## Exploratory and statistical analysis

Before finalizing a model, the following checks should be recorded.

### Distribution and stationarity

- Daily and weekly summary statistics
- Histograms and box plots by year and month
- ACF and PACF plots
- Ljung–Box tests for residual autocorrelation
- Augmented Dickey–Fuller or KPSS tests as diagnostics
- Rolling variance and changepoint plots

Stationarity tests are supporting evidence, not automatic proof that differencing or raw levels are appropriate.

### Dependence and seasonal structure

- Correlation between a week and its 364-day-aligned counterpart
- Correlation with 2019 seasonal shape
- Day-of-week means and distributions
- Consecutive-day autocorrelation
- Partial-week versus full-week revision patterns
- Distribution of daily errors after aggregating to weeks

### Hypothesis tests

Tests should be interpreted cautiously because consecutive observations are not independent:

- paired or bootstrap comparisons of competing models;
- coefficient estimates and confidence intervals for holiday effects;
- bootstrap confidence intervals for median year-over-year growth;
- seasonal-peak confidence intervals;
- Welch or permutation tests for broad COVID-versus-post-COVID differences;
- tests for residual autocorrelation and heteroskedasticity.

A statistically significant seasonal effect is not sufficient if the expected economic or travel magnitude is too small to improve calibration or market decisions.

### Outlier and revision checks

Before removing an observation, investigate whether it is:

- a true holiday or weather disruption;
- a partial revision or incomplete week;
- a scraping or parsing error;
- a duplicate date;
- a TSA revision; or
- a structural break.

Outliers should not be silently deleted. Any cleaning rule should be stated, tested, and recorded in code.

## Backtesting protocol

Backtesting must be walk-forward. At each target week:

1. Use only observations published before that target week.
2. Use only data revisions that would have been available at the forecast time.
3. Exclude the target week and any later observations from fitting.
4. Fit candidate models only on the training window.
5. Generate a point forecast and uncertainty interval.
6. Compare against the complete settled TSA outcome.
7. Advance one week and repeat.

Recommended starting periods:

- development sample: 2023–2024;
- validation sample: 2025;
- 2026 backtests: only complete historical weeks available before each forecast;
- no random cross-validation that shuffles adjacent time periods.

Models must use complete and complete-only training labels. If revisions are material, backtests should include revision timestamps or label the backtest as using final revised outcomes.

## Forecast uncertainty

A point estimate alone is not enough for a probability on a threshold. For each target, produce:

- a median or mean forecast;
- a residual-based empirical prediction distribution;
- bootstrap or rolling-origin prediction intervals;
- 80% and 95% probability intervals;
- interval asymmetry if residual skewness is meaningful;
- probability estimates for each contract resolution rule.

A simple residual calibration approach is:

$$
P(Y \le c) \approx \frac{1}{n}\sum_{i=1}^{n}\mathbf 1(\hat y_i + r_i \le c)
$$

where $r_i$ is an eligible historical forecast error. If training yields residuals $r_i$, apply the model's in-sample or rolling-origin residual distribution to the future point forecast:

$$
P(Y \in (a,b]) = \frac{1}{n}\sum_i \mathbf 1(a < \hat y_t+r_i \le b)
$$

For threshold contracts, calibrate the estimated probability with the empirical fraction of outcomes below or above the threshold. A raw residual count may be supplemented by a logistic or isotonic calibration fit, but the calibration fit must be separate from the training and forecast data.

## Model-comparison metrics

Report all of the following for walk-forward predictions:

- Mean absolute error (MAE)
- Root mean squared error (RMSE)
- Mean absolute percentage error (MAPE)
- Mean forecast bias
- Median absolute error
- 80% and 95% interval coverage
- Interval width
- Brier score for binary threshold events
- Log loss for calibrated binary probabilities
- Brier skill score relative to the 364-day or market baseline
- threshold accuracy for every contract threshold tested
- Diebold–Mariano or bootstrap paired comparisons when appropriate

For market-facing binary events:

$$
\text{Brier} = \frac{1}{N}\sum_{i=1}^{N}(q_i-o_i)^2
$$

where $q_i$ is the model probability and $o_i \in \{0,1\}$ is the settled outcome.

Report market-price calibration where settled-market data are available. Compare the model against the final market probability and a constant 50% probability; do not claim a model is superior solely because it had lower MAE when its probability calibration was poor.

## Probability-to-action framework

The model should explicitly separate estimation from the betting decision.

For a candidate binary contract at price $p$ and estimated probability $q$:

$$
E[\text{profit per dollar}] = \frac{q}{p} - 1
$$

and the expected profit for stake $s$ is:

$$
E[\text{profit}] = s\left(\frac{q}{p}-1\right)
$$

If the model estimates $q$ for the YES side, NO must use $1-q$ and the NO price $1-p$. The model should not convert the same raw edge on both sides.

A decision record should include:

- exact contract resolution question;
- side;
- timestamped market price;
- model probability;
- edge $|q-p|$;
- uncertainty and scenario analysis;
- stake rule;
- source and timestamp of the latest TSA observation;
- reason for taking or skipping the contract;
- expected profit; and
- settled outcome and realized profit.

Stake sizing should be conservative and tied to a validated edge. A reasonable starting rule is:

- no bet below a predefined probability gap;
- no position that would exceed a unit-level bankroll limit;
- reduced stakes when interval uncertainty is wide or the model's historical calibration is weak;
- no bet for a $q=p$ or low-edge disagreement;
- explicit cash-holding as a valid outcome.

The exact stake formula and threshold should be fixed before observing target outcomes. Kelly-style sizing may be tested, but fractional or capped versions are safer than full Kelly with five small-sample binary bets.

## Model vs. Kalshi backtest

`market_backtest.py` checks whether the model actually beats Kalshi. For every settled weekly
`KXTSAW` market since June 2024, and for each day of the week as an entry day (noon New York time),
it compares the model's probability with Kalshi's real bid/ask **at that same moment**:

- the forecast uses only TSA days published by then (TSA posts Mon-Fri; on weekends the latest day is Thursday),
  built with the shared `weekly_from_daily()` helper;
- the probability uses errors from earlier weeks at the same entry day;
- Kalshi quotes come from the public hourly price history and are cached in `kalshi_entry_prices.csv`;
- a simulated trade buys one $1 contract at the ask (or NO at 1 - bid) only when the edge after Kalshi's fee is at least 5 points.

```bash
.venv/bin/python market_backtest.py                 # uses the price cache; first run downloads ~2,300 markets
.venv/bin/python market_backtest.py --edge 0.08 --entry-hour 18
```

Outputs `market_backtest_summary.csv` (per entry day: model vs. market Brier, trades, win rate, profit)
and `market_backtest_rows.csv` (every market x entry day). Lynna reads the evaluation; Vera uses it to set bet rules.

Result on the 2026-12-11 snapshot (2,259 markets, June 2024 - Dec 2026): **the market's mid price has a lower
Brier score than the current model at every entry day** (e.g. Mon 0.036 vs 0.046, Fri 0.020 vs 0.032), and
simulated trades lose money from Thursday on. Kalshi traders already use the published days. The model only
adds a little information early in the week. A better daily model must beat this benchmark before any bet.

## Market decision tool

Use `market_decision.py` to convert a model probability and live contract price into contract count and expected profit:

```bash
python market_decision.py --side YES --probability 0.70 --entry-cents 40 --stake 100
python market_decision.py --side NO --probability 0.70 --entry-cents 40 --stake 100
```

For YES contracts, `entry-cents` is the YES price and the model probability is the probability that YES settles at 1. For NO contracts, the tool converts the entry cents into the NO price `1-entry-cents/100` and uses `1-model_probability` as the probability that NO wins.

The tool reports the probability-minus-effective-price edge and:

$$
E[\text{profit}] = s\left(\frac{q}{p}-1\right)
$$

It is a decision record aid, not an instruction to bet. Small probability gaps, high uncertainty, low validation coverage, or weak model-market disagreement should be retained as cash rather than forced into a position.

## Reproducibility requirements

The final repository should support:

- environment setup from `requirements.txt`;
- a one-command data refresh;
- complete-versioned outputs;
- a deterministic backtest run;
- random seeds for bootstrap or machine-learning components;
- unit tests for date alignment, holiday flags, weekly aggregation, revisions, and thresholds;
- archived model and probability outputs; and
- a bet log separate from model code.

Useful future scripts and outputs:

- `backtest_tsa.py`: rolling-origin model comparison;
- `test_backtest_tsa.py`: aggregation and leakage tests;
- `forecast_tsa.py`: future point and probability forecasts;
- `bet_log.csv`: timestamped contract, price, probability, stake, outcome, and profit fields;
- `backtest_results.csv`: per-week predictions and errors;
- `calibration.csv`: binned forecast probabilities and realized frequencies;
- `model_comparison.csv`: MAE, RMSE, Brier, coverage, and paired comparisons.

## Final validation checklist

Before using a probability for a market decision, verify:

- the exact Monday–Sunday or calendar-day settlement period;
- that no future TSA counts were used;
- that no 2026 partial week was treated as settled;
- that the forecast uses only public information available at entry time;
- that holiday treatment matches the target year;
- that revision and update timing are handled correctly;
- that the probability is calibrated rather than merely overconfident;
- that the market-price and model-probability directions are compared correctly;
- that stake sizing and bankroll constraints are applied consistently; and
- that realized outcomes are reconciled to the final revised TSA data.

## Implemented validation workflow

The repository now includes leakage-safe walk-forward evaluation and future forecast generation:

```bash
python backtest_tsa.py \
  --start-year 2024 \
  --threshold 2400000 \
  --threshold 2500000 \
  --threshold 2600000

python forecast_tsa.py \
  --weekly-ending 2026-12-13 \
  --threshold 2400000 \
  --threshold 2500000 \
  --threshold 2600000
```

`backtest_tsa.py` produces:

- `backtest_results.csv`: every complete weekly target and candidate forecast;
- `model_comparison.csv`: MAE, RMSE, bias, MAPE, median absolute error, and interval coverage;
- `threshold_probabilities.csv`: empirical residual-calibrated probabilities for requested thresholds.

`forecast_tsa.py` produces `future_forecast.csv`, containing weekly and daily point forecasts, weekly residual interval estimates, and probabilities above requested weekly thresholds.

### Initial 2024–2026 walk-forward result

Using complete weeks and an expanding training history with no target-week or future-observation leakage:

| Model | N | MAE | RMSE | Bias | MAPE |
|---|---:|---:|---:|---:|---:|
| 6-week growth | 152 | 44,302 | 62,687 | -3,159 | 1.834% |
| 8-week growth | 152 | 45,536 | 64,349 | -4,205 | 1.878% |
| 4-week growth | 152 | 44,369 | 66,627 | -4,229 | 1.845% |
| Simple ensemble | 152 | 57,451 | 72,796 | 12,370 | 2.363% |
| 364-day aligned | 152 | 73,721 | 94,824 | 39,256 | 2.983% |
| Ridge seasonal | 152 | 79,146 | 100,593 | -7,391 | 3.327% |
| 2-week analogue | 152 | 87,257 | 112,989 | 63,201 | 3.476% |
| Recent 6-week median | 152 | 142,117 | 179,996 | 3,114 | 5.962% |

In this initial validation, the 6-week growth model has the lowest RMSE.

Interval coverage and threshold probabilities are now strictly out-of-sample (2026-12-11 fix). Each week's interval uses only errors from earlier weeks, and needs at least 20 of them, so 133 of 153 weeks are scored. `threshold_probabilities.csv` picks each week's model by RMSE on earlier weeks only and records the choice in a `model` column. On that basis (data through 2026-12-06), the 6-week growth model's 80% interval covers 78.2% of outcomes and its 95% interval only 90.2%: the tails are too narrow. Brier scores for the 2.4M / 2.5M / 2.6M weekly thresholds are 0.085 / 0.087 / 0.067. (An earlier version measured coverage on the same errors that set the interval width, which always gave about 80% / 95%.) These statistics are a development result, not a proof of future calibration.

The result is sensitive to the start date, revision availability, holiday shocks, and threshold definitions. Before market use, recalculate the comparison after every TSA revision and perform a pre-registered holdout comparison on the most recent complete weeks.

## Automatic scheduled updates

On macOS, `run_update_cycle.py` refreshes TSA data and Kalshi market history (a Kalshi failure is logged as a warning and does not stop the run), reruns the walk-forward comparison, and regenerates forecasts at 9:00 AM and 6:00 PM New York time. The scheduled job also runs once immediately after installation. It stops performing updates after **2026-12-22**, while remaining harmless if launchd invokes it later.

Install and start the scheduler:

```bash
cd /path/to/marketchallenge
chmod +x install_scheduler.sh uninstall_scheduler.sh run_update_cycle.py
./install_scheduler.sh
```

The installer creates `~/Library/LaunchAgents/com.juliana.marketchallenge.tsa.plist`. It uses the project `.venv`, with no shell activation required.

To run the complete refresh manually:

```bash
.venv/bin/python run_update_cycle.py
```

Audit and diagnostic files:

- `update_log.csv`: timestamped success, skip, or error entries
- `logs/scheduler.out.log`: standard output from scheduled runs
- `logs/scheduler.err.log`: errors and network/parser failures

Check the scheduler:

```bash
launchctl print gui/$(id -u)/com.juliana.marketchallenge.tsa
```

Remove the scheduler:

```bash
./uninstall_scheduler.sh
```

The machine must be awake and have network access at 9:00 AM or 6:00 PM. launchd will run the job again when loading it; for a missed schedule, macOS may not replay it. If the Mac is asleep at both times, run the manual command or turn on `Power Nap`/network wakeup according to your Mac settings.

## Choosing daily and weekly contract candidates

A stable date is not necessarily a date with the lowest count. It is a date whose outcome is least sensitive to holidays, unusual weekday effects, travel shocks, and revision uncertainty.

### Stability screening

Run:

```bash
python candidate_screen.py --start 2026-12-07 --end 2026-12-21
```

This writes:

- `daily_candidates.csv`: forecast, historical day-of-week volatility, holiday proximity, and a stability score for each December 7–21 date;
- `weekly_candidates.csv`: analogous complete-week forecasts and stability scores.

A higher stability score means the date or week has fewer identified disruption risks. The score is a screening tool, not a probability. A high score cannot replace market validation, and a date near Christmas is not necessarily safe merely because the historical pattern is predictable.

Screen candidates using several independent rules:

1. Exclude full or partial holiday weeks unless the team has a defensible holiday-specific forecast.
2. Prefer dates at least 7–14 days away from a major holiday or major travel weekend.
3. Compare actual forecasts with the median and median absolute deviation of the same weekday since 2023.
4. Check at least three prior years on the same weekday and season.
5. Inspect final threshold widths: a threshold far from the forecast generally has little model sensitivity and may offer little useful edge.
6. Reject a candidate if live market odds do not disagree meaningfully with the model or if the exact resolution period is uncertain.

### Live market context

The prediction-market price is a reference probability. The purpose of live-market collection is to find a discrepancy the team can explain with new, public, and model-relevant evidence.

Before placing or skipping a contract, record:

- timestamp in Eastern Time;
- Kalshi ticker and exact contract link;
- exact resolution question;
- target date or settlement week;
- YES and NO prices;
- screenshot path or filename;
- point forecast;
- model probability;
- edge in percentage points;
- stake and expected profit;
- one-sentence reason for the disagreement; and
- known risks or contrary evidence.

Create or update the local observation log:

```bash
python market_context.py --add \
  --contract-type KXTSAD \
  --ticker EXAMPLE-TICKER \
  --link "https://kalshi.com/markets/..." \
  --resolution "Example exact resolution question" \
  --target-date 2026-12-09 \
  --side YES \
  --yes-cents 55 \
  --no-cents 45 \
  --model-probability-yes 0.62 \
  --stake 100 \
  --screenshot "screenshots/2026-12-09-entry.png" \
  --notes "Public TSA history and weekday analogue support this estimate"

python market_context.py
```

The market log is intentionally ignored by Git because screenshots and personal bet records should not be committed automatically.

### Live-market review process

Repeat the review every business day during the betting window:

1. Refresh TSA data with `python scrape_tsa.py` or the scheduled update.
2. Re-run `candidate_screen.py` to update date and week rankings.
3. Re-run `backtest_tsa.py` and `forecast_tsa.py` for the newest complete observations.
4. Select candidate contracts and write down the exact settlement rules.
5. Capture the live YES and NO prices and a timestamped screenshot.
6. Convert the forecast distribution into $P(YES)$ and $P(NO)$ for that exact resolution rule.
7. Compare the model probability with the effective market price.
8. Check recent TSA revisions and any TSA publication delay.
9. Add all positive, negative, and skipped observations to `market_context.csv`.
10. Stake only if the team has an explainable edge, enough uncertainty coverage, and a pre-registered edge threshold.

Do not reinterpret the model after seeing a market price. Decide the model probability first, freeze it, then calculate the market gap. This prevents hindsight and “story after the fact” evidence.

### Pre-registered decision guardrails

Before live betting begins, set and record:

- minimum absolute probability-market gap;
- minimum historical sample size for a threshold probability;
- maximum stake per contract;
- maximum total cash committed;
- whether 2026 revisions are considered in calibration;
- whether holiday-adjacent contracts are automatically excluded;
- a rule for withholding a stake when interval width is unusually large.

A small gap may be due to model noise rather than a real edge. Cash or a $0 stake is valid and may be the correct result for weak evidence.
