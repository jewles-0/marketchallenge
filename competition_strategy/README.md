# ORCA 2500 TSA competition strategy

## Decision for the team

- **Brier:** Fill five confirmed distinct events. Start with the contemporaneous YES midpoint for each forecast. Prefer markets with genuinely predictable results and corroborate extreme probabilities with an independent TSA forecast at the same cutoff. Take the minimum permitted stake where there is no robust edge.
- **Profit:** Require a priced YES or NO entry where the selected-side valuation remains above the acquisition cost after reducing the probability by 5 percentage points. Also examine the 2- and 10-point scenarios. Give priority to robust expected return per dollar, then size within the event cap and the team's tolerance for shared TSA exposure. With ask pricing, the midpoint alone always lies below the selected-side ask for both sides, so a midpoint-only run cannot establish a positive edge. A ranking based on an independent forecast is a sensitivity scenario until its calibration at the intended horizon is verified.
- **Combined:** Start with five Brier candidates and room for one profit-focused substitution. Promote a second only when there is a second robust edge with limited overlap and the Brier cost is acceptable. Cash can stay unused under the team plan. The scripts use a 0.01 absolute Brier tolerance for the illustrative balanced search. Vary it and compare the frontier if the grading weights favor either objective.
- **Timing:** By Monday, December 14 at noon ET, reconcile all five slots with the team and give each unfilled slot an event, an alternate and a latest decision time. Enter before close when the quote and forecast already qualify, or when waiting would leave fewer viable events than open slots. Keep the December 15 target only if five qualified paths remain. Plan most decisions before December 19 unless independent daily events with confirmed settlement schedules cover the remaining slots. Refresh immediately before entry. A later cutoff improved quote availability in the replay, with mixed accuracy on jointly covered windows.

## Rule and quote status as of December 13, 2026

The team completion plan records five distinct TSA events, a $1,000 virtual bankroll, a $200 cap per event, unspent cash allowed, email before close and before outcome, and events decided by December 21 at 11:59 p.m. ET. Its final-report deadline is December 22 at 8:30 a.m. ET. The plan says the submitted probability is for the chosen side and the bet email is final. The course's Week 9.3 notes support averaging five equally weighted squared errors. The original assignment sheet was unavailable. Confirm minimum stake, approved price convention, fees and contract rounding, whether the outcome must be formally settled by the deadline, daily-versus-containing-week eligibility, and relative grading weights with the CA. A 0.50 forecast and $0 for empty slots is a working assumption from the brief. Use five underlying events by default. [Team completion plan](https://chatgpt.com/library?file_id=libfile_cf80ce2debcc8191b5a06ffa7985dc20&account_id=personal) · [Course notes](https://chatgpt.com/library?file_id=libfile_81fbba23945c8191a4eaec9a2b8a335c&account_id=personal)

Daily contracts settle on the first published TSA count and use **at least** the line. Weekly contracts use the Monday–Sunday mean and **strictly above** the line. Read each market's terms, opening and closing times, and expected payout. Publication or payout can occur after trading closes. December 13 daily and December 7–13 weekly were visible public leads during research. Their results overlap, so count them as one exposure for sizing. Screen December 14–20 daily listings as they appear and the week ending December 20 if payout timing qualifies. Leave December 21 daily out of the five-event plan until a qualifying outcome time is confirmed. No timestamped live bid–ask snapshot or submitted-position ledger was available. The template starts empty. [Team settlement data notes](https://github.com/jewles-0/marketchallenge/blob/main/DATA_SOURCES.md) · [December 13 weekly market](https://kalshi.com/markets/kxtsaw/tsa-check-ins-this-week/kxtsaw-26dec13) · [Kalshi market fields](https://docs.kalshi.com/api-reference/market/get-markets)

## Historical evidence

Vera's existing 2026 weekly test put the midpoint ahead of growth regression and fitted market-plus-model forecasts at all seven cutoffs. For example, Friday Brier was 0.0164 for the market, 0.0213 for growth regression and 0.0173 for the fitted combination. Her daily comparison was 0.0746 for market and 0.0865 for the best listed model, using untimed historical price snapshots. Lynna reported a 2025 validation advantage for growth regression on her matched sample. Use the market default for Brier and retain Vera's forecast as a cross-check or independent valuation sensitivity. The new replay excluded forecast exports because the underlying TSA file contains later revisions and lacks first-publication vintages. It did not select a blend weight from the 2026 test. [Vera's Brier tables](https://github.com/jewles-0/marketchallenge/blob/vera-branch/brier_tables.txt) · [Lynna's matched comparison](https://github.com/jewles-0/marketchallenge/blob/lynna/lynna_weekly_comparison.csv)

| Noon ET policy | Filled slots, all calendar windows | Mean Brier | Median Brier | Mean P&L |
| --- | ---: | ---: | ---: | ---: |
| Monday, $1 per entry | 39/45 | 0.0793 | 0.0544 | −$0.02 |
| Thursday, $1 per entry | 44/45 | 0.0497 | 0.0069 | −$0.01 |
| Monday if confidence ≥97.5%, otherwise Thursday, $1 | 44/45 | 0.0496 | 0.0069 | −$0.01 |
| Thursday, $200 per entry | 44/45 | 0.0497 | 0.0069 | −$1.96 |
| Cash-only reference | 0/45 | 0.2500 | 0.2500 | $0 |

Across only four windows where both days had quotes for all five events, mean Brier was **0.0531 Monday vs. 0.0878 Thursday**. In the nine-window Thursday replay, six portfolios got all five modal sides right and one of 29 selected forecasts at ≥95% confidence missed. This small, threshold-selected sample gives limited information about calibration. At $200 per Thursday position the empirical 5th percentile bankroll was $814.78 and the median was $1,022.91. Those summaries describe nine observations, including a loss large enough to pull the mean below $1,000. No class-rank probability follows from this sample.

**Method.** The nine nonoverlapping five-week blocks use weeks ending Feb 1–Dec 6, 2026. The oldest four weeks in the requested year-to-date test bounds fall outside the full blocks. One threshold per underlying week. At each cutoff, select the highest midpoint confidence among then-observed qualifying quotes, breaking ties by lower side ask and ticker. A trigger accepts a qualifying Monday quote or checks Thursday, without backfilling. Interior two-sided quotes use spreads at most $0.10 and the historical close must follow the cutoff. The cached hourly-candle endpoints are represented by the nominal noon cutoff, and original candle timestamps and order sizes were unavailable. The reuse is an availability and ask-price approximation. The realized outcome comes from Kalshi's settlement record, without daily prices, settlement prices, final volume or revised TSA predictors. Market-only positive-edge and hybrid policies collapse to holding extra cash, since a selected-side midpoint never beats its own ask. A $1 stake is illustrative, and $200 is both the equal allocation and the max under the five-slot format. Quote/feature provenance prevents replaying a mixed daily-weekly portfolio or estimating model-driven trading profits. The four paired complete windows are a coverage sensitivity, with limited power for intervals. Brier ≤0.01 and positive P&L is a descriptive joint benchmark. Weekly blocks can remain serially dependent.

## Run in VS Code

Requires Python 3.9+ with the system IANA timezone data. Open the extracted directory in VS Code, then use its terminal. These commands assume a repository checkout at `../marketchallenge`, relative to this directory. Change only the input paths if the repository is elsewhere. The original repository provides both historical CSVs.

```bash
python3 competition_strategy.py check
python3 competition_strategy.py history --history ../marketchallenge/kalshi_history.csv --quotes ../marketchallenge/kalshi_entry_prices.csv --min-stake 1 --out replay
```

Fill the two input CSVs. If the team confirms every slot is open, you can use `--no-fixed` instead of `--fixed fixed_positions_input.csv`. Replace the illustrative minimum stake and use the actual quote-capture cutoff including UTC offset. Use a fresh output directory for each new snapshot.

```bash
python3 competition_strategy.py rank --prices current_prices_input.csv --fixed fixed_positions_input.csv --as-of 2026-12-15T12:00:00-05:00 --min-stake 1 --out decision
```

### Candidate inputs

| Field | Entry |
| --- | --- |
| `ticker,event_id,target_date,threshold,strike_type` | One row per contract. Use exact Kalshi ticker and event ID, date as YYYY-MM-DD, threshold in passengers, and `greater_or_equal` for daily or `greater` for weekly. |
| `eligible` | Mark `yes` only when the market is eligible, the outcome is still unknown and the class permits the event. The tool also checks the timestamps and reserves fixed events. |
| `quote_at,open_at,close_at,expected_settle_at` | ISO timestamps with offsets. `quote_at` is when you observed the quote. Enter the earliest reliable payout estimate and check eligibility with the CA where timing is close. |
| `yes_bid,yes_ask,no_ask` | Dollars as decimals. Both YES quote fields are needed for a midpoint. Leave `no_ask` empty to use 1 − YES bid. |
| `yes_entry,no_entry` | Use with `--entry-price manual` when the assignment specifies a different acquisition price. Enter only the sides allowed by the grade calculation. |
| `model_yes,model_at` | Optional independently produced threshold probability and verified information cutoff. A point forecast is insufficient. For a fresh Vera weekly export, pass `--weekly-forecasts path/to/live_weekly_threshold_probabilities.csv --weekly-as-of ISO_TIMESTAMP` to join exact date/strike rows. |
| Fixed positions | Enter the actual selected side, your submitted probability in YES orientation, cost including any confirmed per-contract charge, and original stake. Supply `outcome_yes` as 1 or 0 after settlement, or leave it blank. |

The default forecast and valuation both use midpoint. A sensitivity run with `--trade-model-weight .50` blends the verified independent probability into the valuation while keeping the reported forecast market-based. `--market-weight` independently controls the forecast assuming you have validation for the new weight. The selected-side probability for submission is emitted in the output. Defaults are fee-free fractional contracts. Switch to `--integer` for whole contracts, `--cost-per-contract` for a stated fixed cost in dollars, or override the entry/settlement deadlines after confirmation. Quotes must be within 60 minutes and models within 48 hours by default. A previously submitted row is always held fixed in the optimization. `--allow-same-event` requires explicit confirmation of class eligibility.

The ranking file reports Brier, returns using the valuation, and separate 2-, 5- and 10-point stresses. Returns per dollar assume fractional contracts; the dollar outcomes and cash columns respect the selected rounding mode. Rankings use both YES and NO sides for price comparison. Model estimates that increase with a higher strike are rejected. Market midpoint inversions are flagged. Overlap is listed for nested thresholds and a daily date contained in a selected weekly average.

Portfolio alternatives search across the leading six Brier and six robust-profit groups and up to two leading choices per group. They fill as many confirmed slots as the inputs and budget permit and score remaining empties at 0.25. Each portfolio reserves the minimum stake and adds budget to positive stressed returns in descending order. Forecast loss is scored under its own estimate, and the candidate file also gives loss if the valuation estimate is correct. The frontier is nondominated within this search under expected Brier and nominal expected dollar profit. Brier-first and profit-first emphasize lower loss and higher stressed dollars, respectively. Balanced uses the Brier portfolio when no candidate clears the stress. Exposure flags guide final sizing. No joint-outcome independence or competitor assumptions enter the tool.

## Files

- `competition_strategy.py` contains the ranking tool, replay and built-in checks.
- `historical_strategy_results.csv` contains replay summaries. `historical_windows.csv` contains per-window scores, entries and nominal cutoffs.
- `current_prices_input.csv` and `fixed_positions_input.csv` are the two input templates. A populated ranking run writes `candidate_rankings.csv`, `portfolio_alternatives.csv` and `excluded_candidates.csv` to its output directory.
