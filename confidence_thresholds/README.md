# Kalshi TSA confidence-threshold audit

Offline analysis of frozen historical daily noon quotes and the existing weekly quote cache. No network calls or trade actions. Run from the repository root with the existing Python environment (pandas and NumPy).

## Inputs and command

Copy the `daily_noon_quotes.csv` created by the earlier local API download into this directory. Keep that CSV unchanged; it is the frozen input, not a generated analysis output. Do not refresh the repository's weekly cache or settlement file between reproductions without recording the change. Run:

```bash
python confidence_thresholds/analyze_confidence.py
```

Defaults: `confidence_thresholds/daily_noon_quotes.csv`, `kalshi_entry_prices.csv`, `kalshi_history.csv`, output `confidence_thresholds/results/`. Override via `--daily`, `--weekly`, `--history`, `--out`. The daily CSV fields used are date, ticker, bid, ask, age_minutes, status (and result if present for cross-checking); official outcomes and close/settlement timestamps come from the repository history. The raw daily cache was collected using hourly candles ending at or before noon New York time within the preceding 48 hours, routing by the historical market settlement cutoff. The earlier downloader saved age relative to noon, not the raw candle response or order depth. No fresh acquisition is necessary.

## Methods

- Confidence = max(YES midpoint, 1 - YES midpoint). Strict cutoff `confidence > c`, with a small floating-point tolerance. Fixed previously proposed cutoff 96%; all other cutoffs are sensitivity comparisons. Daily data are exploratory; do not tune the rule on 2026 weekly evaluation outcomes.
- Select at most one ticker per event: first qualifying noon, highest confidence, then lowest selected-side acquisition price, then ticker. Entry must be before recorded close time. Historical settlement is never used to rank candidates. Actual historical listing/opening time is unavailable.
- Primary daily filters: interior two-sided quotes and candle ages 0–60 or 0–120 minutes. Weekly candle ages are unknown and analyzed separately. A buyable-price boundary sensitivity is included; at high confidence it may be identical to the interior filter, since a boundary quote on the selected side may imply a $1 ask. No assumption of actual executable depth. Cache selection and closed/missing data can bias coverage.
- Selected side cost: YES ask or 1 minus YES bid. Fee-free one virtual contract, $1 winning payout. Rounded Brier equals classification error; raw Brier uses the unmodified midpoint. Expected metrics use midpoint as an *assumed* true win probability; historical metrics use actual outcomes. Five-bet scaled bankroll is not an actual five-bet portfolio.
- Daily 14- and 15-calendar-date windows: both are shown because December 7 through December 21 inclusive contains 15 dates. Report candidate availability and ex-post count settling by window end separately. First-five policy selects chronologically without looking at actual future settlement times; only completed and timely windows have realized portfolio metrics. Does not model a forecast of settlement time. Windows overlap and are not independent. No combined daily/weekly portfolio is claimed. Missing dates/quotes count as no observed opportunities, not proof of no opportunities.
- Rounded probabilities are a tournament sensitivity analysis, not a claim of certainty; actual reporting should follow CA instructions and honest estimated probabilities. Independence-based perfect-score probabilities and zero-error bounds are conditional illustrations, not verified class-rank predictions.

## Outputs

- `threshold_summary.csv`: counts, errors, confidence, realized/expected Brier, historical/expected bankroll.
- `data_quality.csv`: coverage and exclusions.
- `selected_events.csv`: reproducible entry decisions by threshold and filter.
- `wrong_quotes.csv`: errors for inspection, including repeats across nested thresholds.
- `daily_windows.csv` and `daily_window_summary.csv`: actual rolling-window counts and completed first-five outcomes.
- `provenance.json`: SHA-256 hashes of inputs and analysis settings.

Retain the frozen daily input CSV, this script, README, and outputs in the PR. Do not commit credentials, `.venv`, or Python cache files. Compare input hashes if teammates regenerate results.
