# Notes for the Validation on Past Events section

## Table 1: Selected-event validation

The strict >96% procedure selected 89 contracts across the combined 2025 weekly validation and 2026 weekly evaluation samples. All 89 selected contracts were correct. The average midpoint confidence was 97.33%. The original midpoint Brier score was 0.00075, compared with 0.00000 after reporting the selected probability as 100%.

This result applies to the complete one-contract-per-event procedure. It does not mean that every contract above 96% was correct.

## Table 2: Choice of cutoff

The 96% cutoff was the lowest tested weekly cutoff with no historical selection errors. The 97% cutoff also had a rounded Brier score of zero, but it produced fewer weekly opportunities. Therefore, 96% should be described as the selected availability-accuracy tradeoff, not as a statistically proven universal optimum.

## Table 3: Contract-level and buyability audit

Across the combined weekly validation and evaluation samples, 408 distinct contracts exceeded the 96% confidence cutoff. 4 of those individual contracts were wrong. After applying the chronological one-contract-per-event selection rule, 89 contracts remained and none were wrong.

Every selected contract had a recorded interior bid-ask quote and was quoted as buyable at a selected-side price between 97 and 99 cents. However, historical order-book depth was unavailable, so the analysis does not establish that an actual order would have filled.

## Interpretation limitation

The frozen daily quote archive ends before the December 15 counterexample. That event is therefore not included in these numerical backtests. It should be reported as later out-of-sample evidence that a side priced above 96% can still lose.
