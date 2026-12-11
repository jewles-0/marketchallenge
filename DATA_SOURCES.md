# Data sources

Scraped **2026-12-11** (TSA data through **2026-12-10**; Kalshi markets settled through 2026-12-10).
Owner: Jewles (Person 1). Re-run the commands below to refresh.

## Files

| File | What it is | Rows | Made by |
|---|---|---:|---|
| `tsa_daily.csv` | TSA checkpoint count per day (`date`, `count`), 2019-01-01 → latest. Refreshed by the scheduler, so it changes. | 2,901 | `scrape_tsa.py` |
| `data/tsa_daily_2026-12-11.csv` | **Frozen snapshot for model building.** Same as above, through 2026-12-10. Persons 2–5 use this file until the team agrees to refresh it. | 2,901 | copy of `tsa_daily.csv` |
| `tsa_weekly.csv` | Mon–Sun **average** daily count per week (`week_ending_sunday`, `count`), the same measure Kalshi weekly contracts settle on. | 415 | `scrape_tsa.py` |
| `kalshi_history.csv` | Every settled Kalshi TSA market: weekly `KXTSAW` (incl. legacy `TSAW-` tickers) and daily `KXTSAD`. | 4,132 | `fetch_kalshi.py` |

```bash
.venv/bin/python scrape_tsa.py --start-year 2019 --end-year 2026   # TSA → tsa_daily.csv, tsa_weekly.csv
.venv/bin/python fetch_kalshi.py                                   # Kalshi → kalshi_history.csv
```

## Sources

| Source | URL | Notes |
|---|---|---|
| TSA checkpoint travel numbers | https://www.tsa.gov/travel/passenger-volumes (current year) and `/passenger-volumes/<year>` (2019–2025) | Public HTML tables, no key. TSA posts day X on the morning of day X+1; Saturday and Sunday usually appear Monday. |
| Kalshi markets (recent) | `GET https://api.elections.kalshi.com/trade-api/v2/markets?series_ticker=<S>&status=settled` | Public, no key. Holds markets settled after Kalshi's historical cutoff (2026-10-12 at time of scrape). |
| Kalshi markets (archive) | `GET https://api.elections.kalshi.com/trade-api/v2/historical/markets?series_ticker=<S>` | Markets settled before the cutoff. `GET /historical/cutoff` shows the current cutoff. |
| Contract terms | https://assets.kalshi.com/contract_terms/TSAW.pdf | Weekly series rules. |

## Kalshi settlement rules (read before modeling)

| | Weekly `KXTSAW` | Daily `KXTSAD` |
|---|---|---|
| Underlying | Average of the 7 daily counts, Mon–Sun | One day's count |
| YES when | value **>** threshold (strictly above) | value **≥** threshold ("at least") |
| Which TSA number | Published value at settlement (the morning after Sunday's data appears) | **First published** value only; later TSA revisions are ignored |
| Coverage in `kalshi_history.csv` | 282 weeks, 2021-07-18 → 2026-12-06 | 63 days, 2026-10-09 → 2026-12-10 (the series started in Oct 2026) |

## `kalshi_history.csv` columns

| Column | Meaning |
|---|---|
| `series`, `contract_type` | `KXTSAW`/`weekly` or `KXTSAD`/`daily` |
| `event_ticker`, `ticker` | Kalshi IDs. One event = one week or day; one ticker = one threshold. |
| `target_date` | Week-ending Sunday (weekly) or the day (daily), `YYYY-MM-DD` |
| `threshold`, `strike_type` | Contract line; `greater` = strictly above, `greater_or_equal` = at least |
| `close_time` | Last trading time (UTC) |
| `last_price` | Last traded YES price before close, in dollars (0–1). Low-volume markets may have last traded days earlier; `volume` = 0 means it never traded, so the price says nothing. |
| `previous_price`, `previous_yes_bid`, `previous_yes_ask` | Kalshi's prior-day snapshot of price and quotes, in dollars |
| `volume` | Contracts traded |
| `result` | `yes` / `no`, **the authoritative outcome** |
| `settled_value` | The TSA number Kalshi settled on. Blank when Kalshi's own value was missing or contradicted its results (see gaps). |
| `settlement_ts`, `source` | Settlement time; `live` or `historical` endpoint |

## Known gaps and quirks

- **TSA revises old data upward.** Kalshi's weekly settled values match our scraped data exactly for 2026, but our counts are higher than what Kalshi settled on by about 0.5% (2021–22), 0.3% (2023), 0.1% (2024) and 0.03% (2025). Models trained on today's revised history are slightly biased upward against older settlements. Daily contracts settle on the first published number, so this matters most for the daily series.
- **12 weeks have a blank `settled_value`.** For 8 of them Kalshi returned no value. For 4 (`KXTSAW-25APR20`, `26APR19`, `26APR26`, `26JUN28`) Kalshi's value was garbage (e.g. `2`) and contradicted the market results; the results agree with our TSA data, so they are kept.
- **Legacy tickers.** Markets before 2024-10-27 use `TSAW-` tickers. 88 of them have no structured threshold; it was parsed from the text ("Above 2,041,682"). Early 2021 tickers carry a Saturday date; `target_date` uses the Sunday from the contract rules.
- **Odd 2021–22 thresholds.** Early weekly markets used the prior week's exact average as the line (e.g. 2,041,682), not round numbers.
- **COVID years.** 2020–2022 are in `tsa_daily.csv` but excluded as modeling targets (see the team plan).
- **Scheduler.** `run_update_cycle.py` runs at 9:00 AM and 6:00 PM ET on Jewles's laptop (launchd) and refreshes TSA data, backtest and forecast, not Kalshi history. It fails when the laptop is offline (2026-12-09 and 12-10 evening runs). It stops after 2026-12-22.
