# TSA passenger screening patterns

## Average screenings by weekday

![Average daily TSA screenings from Monday through Sunday](figures/weekday_average.png)

- From January 2, 2023 through December 10, 2026, Sunday averaged 2.65 million screenings and Tuesday averaged 2.15 million. That gap of about 506,000 screenings shows why comparing a date with the same weekday from prior weeks is useful.

## Year-over-year growth

![28-day TSA screening totals relative to the prior year](figures/yoy_ratio_28.png)

- The 28-day screening total went from 2.02% below its prior-year comparison at the November 12, 2026 reading to 0.56% above it at the December 10 reading. That is a 2.58 percentage-point increase over four weeks. Each reading uses a window ending seven days before its target date.

## Travel around Thanksgiving and Christmas

![Daily TSA screenings around Thanksgiving and Christmas, 2023–2025](figures/holiday_travel.png)

- In 2023–2025, Thanksgiving Day had 37–39% fewer screenings than the Thursday one week earlier. By the Sunday after Thanksgiving, screenings reached 2.91–3.13 million. The holiday-day dip and the following Sunday’s rebound are useful to distinguish when forecasting Thanksgiving week.
- Thanksgiving 2026 (outside the chart, in the test period) dipped further: 1,394,436 screenings, 46.6% below the Thursday before. News reports mention rain and wind in the Northeast on Thanksgiving Day and an FAA outage. The Sunday after still reached 3,043,874, close to prior years.
- Christmas Day had 13–22% fewer screenings than the same weekday one week earlier. The size of the dip varied by year, with the largest decline in 2025.

## Ten largest changes from the same weekday one week earlier

We ranked dates by the absolute difference between the daily screening count and the count seven days earlier. The signed change shows the direction. Percent change uses the prior week's count as the denominator.

| Date | Prior date | Screenings | Prior screenings | Change | Change (%) | Likely explanation |
|---|---|---:|---:|---:|---:|---|
| 2026-11-26 | 2026-11-19 | 1,394,436 | 2,609,107 | −1,214,671 | −46.6% | Thanksgiving Day compared with the Thursday before it. |
| 2023-11-23 | 2023-11-16 | 1,547,419 | 2,550,045 | −1,002,626 | −39.3% | Thanksgiving Day compared with the Thursday before it. |
| 2024-11-28 | 2024-11-21 | 1,551,896 | 2,550,762 | −998,866 | −39.2% | Thanksgiving Day compared with the Thursday before it. |
| 2026-02-01 | 2026-01-25 | 2,303,445 | 1,313,323 | +990,122 | +75.4% | The comparison Sunday was unusually low during a major winter storm. |
| 2026-12-03 | 2026-11-26 | 2,338,973 | 1,394,436 | +944,537 | +67.7% | The prior Thursday was Thanksgiving, the lowest of the four Thanksgiving counts in this table. |
| 2025-11-27 | 2025-11-20 | 1,559,165 | 2,493,511 | −934,346 | −37.5% | Thanksgiving Day compared with the Thursday before it. |
| 2026-01-25 | 2026-01-18 | 1,313,323 | 2,231,469 | −918,146 | −41.1% | A major winter storm caused widespread flight cancellations on January 25, likely contributing to the drop. |
| 2024-12-05 | 2024-11-28 | 2,443,620 | 1,551,896 | +891,724 | +57.5% | The prior Thursday was Thanksgiving, giving this comparison a low starting count. |
| 2026-01-06 | 2025-12-30 | 1,941,589 | 2,827,572 | −885,983 | −31.3% | December 30 fell between Christmas and New Year's Day. The drop is consistent with travel easing after the holidays, though the counts alone cannot confirm the cause. |
| 2025-12-04 | 2025-11-27 | 2,437,542 | 1,559,165 | +878,377 | +56.3% | The prior Thursday was Thanksgiving, giving this comparison a low starting count. |

- Seven of the ten largest changes involved Thanksgiving on one side of the comparison. This matters when interpreting `lag_7`: a holiday can affect both its own forecast and the forecast seven days later, when the holiday count becomes the predictor.

Weather source: [Associated Press coverage of the January 25 winter storm and flight cancellations](https://apnews.com/article/871ea9cf98ec399bce4dccf0cffa2c01).

## What this means for the models

- **Flag holiday-affected `lag_7` values.** In the week after a holiday, `lag_7` is the holiday's own low or high count. That misleads the model, as in 7 of the 10 largest changes above. Add a flag for when `date − 7` is within a holiday window, or lean on `prior_4_same_weekday_mean` and `lag_364` for those rows.
- **Treat Christmas by weekday.** The Christmas dip and the days around it vary by year because Christmas falls on a different weekday each year. Combine `near_christmas` with `day_of_week` rather than using one Christmas effect.
- **Expect weather and outage shocks.** Single-day drops like January 25, 2026 can't be predicted from these features. They show up as large errors, which is one reason probabilities need wide enough tails.
- **Growth is turning up into December.** `yoy_ratio_28` moved from below 1 to slightly above 1. Models that average growth over a longer past window may under-forecast this month.
