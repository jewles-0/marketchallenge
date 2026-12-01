#!/usr/bin/env python3
"""Download TSA checkpoint passenger-volume history into a normalized CSV."""

import argparse
import re
import sys
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://www.tsa.gov/travel/passenger-volumes"
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}/\d{1,2}/\d{4})", re.I)


def fetch(url: str, timeout: int = 30) -> str:
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; TSA-market-data/1.0)"},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.text


def discover_year_pages(html: str) -> list[str]:
    from bs4 import BeautifulSoup

    urls: set[str] = set()
    soup = BeautifulSoup(html, "lxml")
    for link in soup.select("a[href]"):
        href = link.get("href", "")
        match = re.search(r"/travel/passenger-volumes(?:/(\d{4}))?/?$", href)
        if match:
            year = match.group(1)
            urls.add(f"{BASE_URL}/{year}" if year else f"{BASE_URL}")
    return sorted(urls)


def parse_table(html: str) -> pd.DataFrame:
    rows: list[tuple[pd.Timestamp, int]] = []
    for table in pd.read_html(StringIO(html), flavor="lxml"):
        for _, row in table.iterrows():
            date_match = next((DATE_RE.search(str(value)) for value in row.values if DATE_RE.search(str(value))), None)
            if not date_match:
                continue
            count_match = None
            for value in row.values:
                if isinstance(value, (int, float)) and not pd.isna(value):
                    candidate = int(str(value).replace(".0", ""))
                    if candidate >= 1000:
                        count_match = candidate
                        break
                text = str(value).strip().replace(",", "")
                if text.isdigit():
                    candidate = int(text)
                    if candidate >= 1000:
                        count_match = candidate
            if count_match is not None:
                parsed_date = pd.to_datetime(date_match.group(1), errors="coerce")
                if not pd.isna(parsed_date):
                    rows.append((parsed_date.normalize(), count_match))

    return pd.DataFrame(rows, columns=["date", "count"])


def scrape_years(years: list[int], timeout: int = 30) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    failures: list[str] = []

    current_year = date.today().year
    historical_years = [year for year in years if year < current_year]
    source_urls = [(str(year), f"{BASE_URL}/{year}") for year in historical_years]
    if min(years) <= current_year <= max(years):
        source_urls.append((str(current_year), BASE_URL))

    for label, url in source_urls:
        try:
            frame = parse_table(fetch(url, timeout=timeout))
            if frame.empty:
                failures.append(f"{label}: no passenger rows found")
            else:
                frames.append(frame)
                print(f"{label}: {len(frame)} rows", file=sys.stderr)
        except Exception as exc:
            failures.append(f"{label}: {exc}")

    if not frames:
        raise RuntimeError("No TSA data could be parsed: " + "; ".join(failures))

    data = pd.concat(frames, ignore_index=True)
    data = data.drop_duplicates(subset="date", keep="last")
    data = data.sort_values("date").set_index("date")

    if failures:
        print("Warnings: " + "; ".join(failures), file=sys.stderr)
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=date.today().year)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--daily-output", type=Path, default=Path("tsa_daily.csv"))
    parser.add_argument("--weekly-output", type=Path, default=Path("tsa_weekly.csv"))
    args = parser.parse_args()

    if args.start_year > args.end_year:
        parser.error("--start-year cannot be later than --end-year")

    years = list(range(args.start_year, args.end_year + 1))
    data = scrape_years(years, timeout=args.timeout)

    weekly = data["count"].resample("W-SUN").mean().round().rename("count")

    args.daily_output.parent.mkdir(parents=True, exist_ok=True)
    args.weekly_output.parent.mkdir(parents=True, exist_ok=True)
    data["count"].rename("count").to_csv(args.daily_output, index_label="date")
    weekly.to_csv(args.weekly_output, index_label="week_ending_sunday")

    print(f"Wrote {args.daily_output} ({len(data)} days)")
    print(f"Wrote {args.weekly_output} ({len(weekly)} weeks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
