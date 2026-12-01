# TSA Passenger-Volume Prediction Data

A small Python project for collecting TSA checkpoint daily passenger counts and producing a baseline weekly forecast for Kalshi TSA average-check-ins markets.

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
