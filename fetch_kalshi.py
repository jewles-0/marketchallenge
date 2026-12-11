#!/usr/bin/env python3
"""Download settled Kalshi TSA markets (weekly KXTSAW, daily KXTSAD) into kalshi_history.csv."""

import argparse
import re
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

API_BASE = "https://api.elections.kalshi.com/trade-api/v2"
# Markets settled before Kalshi's historical cutoff (GET /historical/cutoff) move to /historical/markets.
ENDPOINTS = {"live": f"{API_BASE}/markets", "historical": f"{API_BASE}/historical/markets"}
SERIES = {"KXTSAW": "weekly", "KXTSAD": "daily"}
EVENT_DATE_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})(?:-|$)")
MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}
# "week ending July 18, 2021" / "screenings on December 10, 2026" in rules_primary
RULES_DATE_RE = re.compile(r"(?:week ending|on)\s+([A-Z][a-z]+ \d{1,2}, \d{4})")
# "Above 2,041,682" or "Above 2.35 million" in yes_sub_title / subtitle
THRESHOLD_RE = re.compile(r"([\d,]+(?:\.\d+)?)\s*(million)?", re.I)

COLUMNS = [
    "series", "contract_type", "event_ticker", "ticker", "target_date", "threshold", "strike_type",
    "close_time", "last_price", "previous_price", "previous_yes_bid", "previous_yes_ask",
    "volume", "result", "settled_value", "settlement_ts", "source",
]


def event_date(event_ticker: str) -> date | None:
    """KXTSAW-26DEC06 -> 2026-12-06 (the week-ending Sunday, or the day for KXTSAD)."""
    match = EVENT_DATE_RE.search(event_ticker)
    if not match:
        return None
    yy, mon, dd = match.groups()
    return date(2000 + int(yy), MONTHS[mon], int(dd))


def target_date(market: dict) -> date | None:
    """Prefer the date in the contract rules; early TSAW tickers carry a Saturday date for a Sunday week end."""
    match = RULES_DATE_RE.search(market.get("rules_primary") or "")
    if match:
        try:
            return datetime.strptime(match.group(1), "%B %d, %Y").date()
        except ValueError:
            pass
    return event_date(market.get("event_ticker", ""))


def threshold(market: dict) -> int | None:
    if market.get("floor_strike") is not None:
        return to_int(market["floor_strike"])
    for field in ("yes_sub_title", "subtitle"):
        match = THRESHOLD_RE.search(market.get(field) or "")
        if match:
            number = float(match.group(1).replace(",", ""))
            return int(round(number * 1_000_000 if match.group(2) else number))
    return None


def strike_type(market: dict) -> str | None:
    if market.get("strike_type"):
        return market["strike_type"]
    text = f"{market.get('yes_sub_title', '')} {market.get('rules_primary', '')}".lower()
    if "at least" in text:
        return "greater_or_equal"
    if "above" in text or ">" in text:
        return "greater"
    return None


def to_float(value) -> float | None:
    """Parse numbers like "2,282,253"; older markets sometimes hold text (e.g. "Above 2.35 million") -> None."""
    if value in (None, ""):
        return None
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def to_int(value) -> int | None:
    number = to_float(value)
    return None if number is None else int(round(number))


def normalize(market: dict, series: str, source: str = "live") -> dict:
    target = target_date(market)
    return {
        "series": series,
        "contract_type": SERIES[series],
        "event_ticker": market.get("event_ticker"),
        "ticker": market.get("ticker"),
        "target_date": target.isoformat() if target else None,
        "threshold": threshold(market),
        "strike_type": strike_type(market),
        "close_time": market.get("close_time"),
        "last_price": to_float(market.get("last_price_dollars")),
        "previous_price": to_float(market.get("previous_price_dollars")),
        "previous_yes_bid": to_float(market.get("previous_yes_bid_dollars")),
        "previous_yes_ask": to_float(market.get("previous_yes_ask_dollars")),
        "volume": to_float(market.get("volume_fp")),
        "result": market.get("result"),
        "settled_value": to_int(market.get("expiration_value")),
        "settlement_ts": market.get("settlement_ts"),
        "source": source,
    }


def fetch_series(series: str, session: requests.Session, pause: float = 0.2) -> list[dict]:
    rows = []
    for source, url in ENDPOINTS.items():
        cursor = None
        while True:
            params = {"series_ticker": series, "limit": 1000}
            if source == "live":
                params["status"] = "settled"
            if cursor:
                params["cursor"] = cursor
            response = session.get(url, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()
            markets = payload.get("markets", [])
            rows.extend(normalize(market, series, source) for market in markets)
            cursor = payload.get("cursor")
            if not cursor or not markets:
                break
            time.sleep(pause)
    return rows


def build_history(markets: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(markets, columns=COLUMNS)
    frame = frame[frame["result"].isin(["yes", "no"])]
    frame = frame.drop_duplicates("ticker", keep="first")
    frame = blank_inconsistent_values(frame)
    return frame.sort_values(["contract_type", "target_date", "threshold"]).reset_index(drop=True)


def blank_inconsistent_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Kalshi's expiration_value is occasionally garbage (e.g. "2"); results are authoritative.

    If an event's settled_value contradicts any of its markets' yes/no results, blank it for the whole event.
    """
    frame = frame.copy()
    value, strike = frame["settled_value"], frame["threshold"]
    implied_yes = (value >= strike).where(frame["strike_type"] == "greater_or_equal", value > strike)
    contradicts = value.notna() & strike.notna() & (implied_yes != (frame["result"] == "yes"))
    bad_events = frame.loc[contradicts, "event_ticker"].unique()
    frame.loc[frame["event_ticker"].isin(bad_events), "settled_value"] = None
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", nargs="+", default=list(SERIES), choices=list(SERIES))
    parser.add_argument("--output", type=Path, default=Path("kalshi_history.csv"))
    args = parser.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = "TSA-market-data/1.0"
    markets = []
    for series in args.series:
        rows = fetch_series(series, session)
        print(f"{series}: {len(rows)} settled markets")
        markets.extend(rows)

    history = build_history(markets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(args.output, index=False)
    print(f"Wrote {args.output} ({len(history)} markets, fetched {datetime.now():%Y-%m-%d %H:%M})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
