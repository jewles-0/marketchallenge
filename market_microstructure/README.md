# Kalshi TSA threshold coherence

In a historical panel of 2,444 adjacent strike comparisons across 100 weekly events, 127 midpoint inversions occurred across 33 events. Zero survived the bid–ask spread, including in the two sensitivity panels. The study tests internal consistency of the market's quote ladder, independent of the team's passenger-volume models and entry-day P&L simulation.

## Reproduce

Run with Python 3.9 or later and the standard library. Provide the repository snapshots as input. On a system without an IANA time-zone database, Python's `tzdata` package supplies it.

```bash
python3 market_microstructure/analysis.py /path/to/marketchallenge/kalshi_history.csv /path/to/marketchallenge/kalshi_entry_prices.csv
```

The script writes CSVs and figures beside itself by default. Set `--output /path/to/results` to write elsewhere. The input CSVs are read-only. The source was the December 11, 2026 snapshot on `main` of [jewles-0/marketchallenge](https://github.com/jewles-0/marketchallenge). Git blob IDs are `2c5e0c87dd4247546d5304d5ff0f5390b434f214` for history and `abbf72d753c1d7e790e1cea6331d0b794b601db4` for the quote cache.

## Data and specification

- History contains 4,132 distinct settled contracts across 282 weekly events (July 18, 2021 to December 6, 2026) and 63 daily events (October 9 to December 10, 2026). The cache contains 17,871 rows for 2,553 tickers across 131 events (June 2, 2024 to December 6, 2026). There were zero duplicate source keys or unmatched cache tickers. History has 244 missing settlement values, unused in this analysis.
- The study starts with 2,083 weekly contracts across 100 events from January 5, 2025 to December 6, 2026, including 939 contracts with zero lifetime volume. All 100 events have multiple comparable listed strikes. The cache covers all 14,581 contract-noon slots, of which 3,334 observations across 754 distinct contracts had two interior quotes. There were 10,230 one-boundary rows, 313 full-boundary rows, 704 rows with missing sides, and zero crossed, invalid or at-or-after-close rows. These are quote-observation counts. A given contract can appear in multiple quote-status categories.
- Strikes are ordered within the same event and weekly settlement definition. Kalshi's [weekly terms](https://assets.kalshi.com/contract_terms/TSAW.pdf) define YES as strictly above the weekly threshold. The [daily market example](https://kalshi.com/markets/kxtsad/daily-tsa-passenger-screenings/kxtsad-26dec13) uses “at least.” The analysis is weekly only.
- The primary panel starts from 1,983 genuinely adjacent listed strike pairs, or 13,881 pair-times over seven noon cutoffs. It keeps pair-times with both bid and ask strictly inside (0, 1) on both legs. The wider-strike sensitivity admits all pairs of comparable interior quotes, including pairs that bridge missing quotes. The boundary sensitivity keeps adjacent pairs and accepts one-boundary quotes while excluding full-boundary and locked-boundary quotes. That sensitivity treats cached 0 and 1 literally as interval endpoints. They may represent unavailable orders.
- `midpoint` and `bid_ask` are positive parts of the high-minus-low midpoint difference and the higher strike YES bid minus the lower strike YES ask. They are stored in dollars. `after_fee` is the signed minimum hypothetical net payoff on a lower-strike YES and a higher-strike NO at the cached prices, deducting the repository's cent-rounded 7% fee per leg. `after_fee_1c` and `after_fee_2c` deduct a further 1¢ and 2¢ per leg, with fees kept at the quoted-price amounts. The analysis defines positive as greater than a one-billionth of a dollar.
- Kalshi's [current fee schedule](https://kalshi.com/fee-schedule) and [published fee document](https://kalshi.com/docs/kalshi-fee-schedule.pdf) support the general 7% coefficient. Official descriptions of rounding differ by effective date. The cent-rounded model is a sensitivity assumption and does not reconstruct historical TSA fees. The zero-fee result already excludes a positive worst-case payoff for these two-leg portfolios at the observed quotes.
- Event-weighted estimates average within-week rates, with equal weight per eligible week. Intervals use 2,000 whole-event bootstrap replicates with seed 2500. The optional sensitivity on the two overall rates resamples four consecutive calendar weeks at a time and truncates to the original number of weeks. The matched weekday analyses use the same contracts on both days within each week. The event bootstrap intervals treat observed weeks as exchangeable and the block sensitivity allows for some serial dependence.

## Results

| Quantity | Pair-weighted | Event-weighted | 95% whole-event interval |
| --- | ---: | ---: | ---: |
| Midpoint inversion | 5.20% | 2.91% | 1.90% to 3.95% |
| Bid–ask inconsistency | 0.00% | 0.00% | 0.00% to 0.00%, degenerate |
| After fees or plus either slippage assumption | 0.00% | 0.00% | |
| Matched Monday minus Sunday, 162 pairs per day across 79 weeks | −0.62 pp | −1.27 pp | −4.54 to +1.05 pp |

The average midpoint inversion was 0.20¢ across all pairs. Among positive inversions it was 3.76¢ on average, with a median of 1.50¢ and a maximum of 36.50¢. The four-week block interval for the event-weighted rate was 1.61% to 4.23%. The zero-width bid–ask interval reflects zero observed violations and gives no upper bound on the population rate. No bid–ask inconsistency appeared in the all-interior sensitivity (11,529 comparisons) or the adjacent one-boundary sensitivity (12,405 comparisons). The matched Friday-minus-Sunday event-weighted difference was −2.18 pp across 198 pairs per day in 84 weeks. The spread and calendar-year comparisons are descriptive because the quote samples differ.

## Quote freshness and interpretation

The repository builds its cache from the latest available hourly candle closing at or before noon Eastern and discards the candle timestamp. Cached rows can draw on candles of different ages across contracts. The market close timestamp supports a pre-close cutoff check. Market opening times, candle ages, order updates, simultaneity and order quantities are unavailable in the input CSVs. The targeted strong-case candle audit was conditional on finding economic inconsistencies. No case qualified. The workspace could not resolve either Kalshi API host for the cutoff check, so no API response or 60/120-minute freshness result was obtained. [Kalshi API environments](https://docs.kalshi.com/getting_started/api_environments) · [Historical data](https://docs.kalshi.com/getting_started/historical_data) · [Historical candlesticks](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks)

The sample is drawn from settled contracts and can omit void or canceled markets. Eligibility depends on observed quotes. Findings apply to cached prices in this historical panel. Include the spread result in the class report and qualify it by that coverage.

## Outputs

- `data_quality_summary.csv` records coverage, missing fields, exclusions and weekday quote availability.
- `threshold_pair_results.csv` contains the union of the primary and sensitivity comparisons, with one row per pair-time. Filter to `adjacent=1` and `interior=1` for the primary analysis.
- `coherence_summary.csv` includes sample sizes, violation rates and gap magnitudes by weekday, year, spread bin, matched cohort and sensitivity panel. The matched counts are per observation day.
- `bootstrap_summary.csv` contains the confidence intervals and flags zero-width intervals.
- `figures/` contains two standalone SVGs for the weekday rates and the distribution of midpoint inversion magnitudes.
