#!/usr/bin/env python3
"""Does the model beat Kalshi? Compare model probabilities with real Kalshi prices at the same moment.

For every settled weekly KXTSAW market, and for each day of the week as an entry day:
  1. Build the weekly forecast the way we would have at that moment: real TSA counts for the days
     TSA had published, daily-growth predictions for the rest (shared weekly_from_daily helper).
  2. Turn it into P(weekly average > threshold) using errors from EARLIER weeks at the same entry day.
  3. Look up Kalshi's YES bid/ask at that same moment (hourly price history from Kalshi's public API).
  4. Score both with the Brier score, and simulate buying at the ask when the edge beats fees.

This is a measuring tool. Lynna (evaluation) decides how to read it; Vera (bets) decides what to bet.

Outputs:
  kalshi_entry_prices.csv   cached Kalshi quotes at each entry time (so re-runs don't re-download)
  market_backtest_rows.csv  one row per market x entry day: forecast, probability, quotes, result
  market_backtest_summary.csv  per entry day: Brier (model vs market) and simulated trading results
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from forecast_tsa import daily_growth_forecast
from tsa_features import load_complete_daily, weekly_from_daily

API_BASE = "https://api.elections.kalshi.com/trade-api/v2"
NY = ZoneInfo("America/New_York")
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MIN_PRIOR_WEEKS = 20


# ---------------------------------------------------------------- TSA timing

def published_through(as_of: pd.Timestamp) -> pd.Timestamp:
    """Last date TSA has published by late morning on `as_of`.

    TSA posts Monday-Friday by 9 AM. Tue-Fri post the previous day; Monday's post covers the weekend.
    On Saturday and Sunday nothing new is posted, so the latest date is Thursday.
    (Holiday publication delays are ignored.)
    """
    as_of = pd.Timestamp(as_of).normalize()
    if as_of.dayofweek == 5:  # Saturday
        return as_of - pd.Timedelta(days=2)
    if as_of.dayofweek == 6:  # Sunday
        return as_of - pd.Timedelta(days=3)
    return as_of - pd.Timedelta(days=1)


def nowcast(daily: pd.Series, week_ending: pd.Timestamp, entry_date: pd.Timestamp) -> tuple[float, int]:
    """Weekly-average forecast as of `entry_date`, using only data TSA had published then."""
    last = published_through(entry_date)
    history = daily.loc[:last]
    week = pd.date_range(week_ending - pd.Timedelta(days=6), week_ending, freq="D")
    predicted = pd.Series({day: daily_growth_forecast(history, day) for day in week if day > last}, dtype=float)
    row = weekly_from_daily(predicted.reindex(week), history, last + pd.Timedelta(days=1)).iloc[0]
    return float(row["weekly_forecast"]), int(row["days_known"])


# ---------------------------------------------------------------- Kalshi prices

def entry_timestamp(week_ending: pd.Timestamp, entry_day: int, hour: int) -> datetime:
    monday = (week_ending - pd.Timedelta(days=6)).date()
    day = monday + timedelta(days=entry_day)
    return datetime(day.year, day.month, day.day, hour, tzinfo=NY)


def candle_quote(candle: dict, side: str) -> float | None:
    """Close of yes_bid / yes_ask in dollars; live and historical endpoints name the field differently."""
    quote = candle.get(side) or {}
    value = quote.get("close_dollars", quote.get("close"))
    return float(value) if value not in (None, "") else None


def fetch_candles(session: requests.Session, ticker: str, source: str, start: datetime, end: datetime) -> list[dict]:
    if source == "historical":
        url = f"{API_BASE}/historical/markets/{ticker}/candlesticks"
    else:
        url = f"{API_BASE}/series/{ticker.split('-')[0]}/markets/{ticker}/candlesticks"
    params = {"start_ts": int(start.timestamp()), "end_ts": int(end.timestamp()), "period_interval": 60}
    for attempt in range(3):
        response = session.get(url, params=params, timeout=30)
        if response.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 404:
            return []
        response.raise_for_status()
        return response.json().get("candlesticks", [])
    return []


def quotes_at_entries(candles: list[dict], entries: dict[int, datetime]) -> list[dict]:
    """Latest bid/ask at or before each entry time (the quote a person would have seen)."""
    rows = []
    for entry_day, moment in entries.items():
        ts = moment.timestamp()
        seen = [c for c in candles if c.get("end_period_ts", 0) <= ts]
        bid = ask = None
        for candle in reversed(seen):
            bid = candle_quote(candle, "yes_bid")
            ask = candle_quote(candle, "yes_ask")
            if bid is not None or ask is not None:
                break
        rows.append({"entry_day": entry_day, "yes_bid": bid, "yes_ask": ask})
    return rows


def load_entry_prices(markets: pd.DataFrame, hour: int, cache: Path, refresh: bool, pause: float,
                      workers: int = 6) -> pd.DataFrame:
    cached = pd.read_csv(cache) if cache.exists() and not refresh else pd.DataFrame()
    if not cached.empty:
        cached = cached[cached["entry_hour"] == hour]
    done = set(cached["ticker"]) if not cached.empty else set()

    todo = markets[~markets["ticker"].isin(done)]
    session = requests.Session()
    session.headers["User-Agent"] = "TSA-market-backtest/1.0"

    def one_market(market) -> list[dict]:
        week_ending = pd.Timestamp(market.target_date)
        entries = {d: entry_timestamp(week_ending, d, hour) for d in range(7)}
        start = entries[0] - timedelta(days=3)
        candles = fetch_candles(session, market.ticker, market.source, start, entries[6] + timedelta(hours=1))
        time.sleep(pause)
        return [{"ticker": market.ticker, "entry_hour": hour, **row} for row in quotes_at_entries(candles, entries)]

    new_rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, rows in enumerate(pool.map(one_market, todo.itertuples()), start=1):
            new_rows.extend(rows)
            if i % 200 == 0:
                print(f"  fetched prices for {i}/{len(todo)} markets")
                pd.concat([cached, pd.DataFrame(new_rows)]).to_csv(cache, index=False)

    prices = pd.concat([cached, pd.DataFrame(new_rows)], ignore_index=True)
    prices.to_csv(cache, index=False)
    return prices


# ---------------------------------------------------------------- scoring

def kalshi_fee(price: float) -> float:
    """Kalshi's standard taker fee per contract: 0.07 x P x (1 - P), rounded up to the cent."""
    return np.ceil(0.07 * price * (1 - price) * 100) / 100


def simulate_trade(q: float, bid: float | None, ask: float | None, outcome: int, edge: float) -> dict:
    """Buy one $1 contract on the side whose edge (model probability - cost incl. fee) is at least `edge`."""
    if ask is not None and 0 < ask < 1:
        cost = ask + kalshi_fee(ask)
        if q - cost >= edge:
            return {"side": "YES", "price": ask, "pnl": outcome - cost}
    if bid is not None and 0 < bid < 1:
        no_price = 1 - bid
        cost = no_price + kalshi_fee(no_price)
        if (1 - q) - cost >= edge:
            return {"side": "NO", "price": no_price, "pnl": (1 - outcome) - cost}
    return {"side": None, "price": np.nan, "pnl": np.nan}


def build_rows(daily: pd.Series, markets: pd.DataFrame, prices: pd.DataFrame, edge: float,
               max_spread: float) -> pd.DataFrame:
    # Forecast every complete week from mid-2023 (not just tested weeks) so each tested week
    # has at least MIN_PRIOR_WEEKS earlier errors to build its probability from.
    last_week = pd.Timestamp(markets["target_date"].max())
    weeks = pd.date_range("2023-06-04", last_week, freq="W-SUN")
    forecasts = []
    for week_ending in weeks:
        week_ending = pd.Timestamp(week_ending)
        actual = daily.reindex(pd.date_range(week_ending - pd.Timedelta(days=6), week_ending)).mean()
        for entry_day in range(7):
            entry_date = week_ending - pd.Timedelta(days=6 - entry_day)
            point, known = nowcast(daily, week_ending, entry_date)
            forecasts.append({"target_date": week_ending, "entry_day": entry_day, "days_known": known,
                              "forecast": point, "actual": actual, "error": actual - point})
    forecasts = pd.DataFrame(forecasts)

    rows = []
    merged = markets.merge(prices, on="ticker").merge(forecasts, on=["target_date", "entry_day"])
    for market in merged.itertuples():
        prior = forecasts[(forecasts["entry_day"] == market.entry_day) & (forecasts["target_date"] < market.target_date)]
        if len(prior) < MIN_PRIOR_WEEKS:
            continue
        q = float(np.mean(market.forecast + prior["error"].to_numpy() > market.threshold))
        q = float(np.clip(q, 0.01, 0.99))
        outcome = int(market.result == "yes")
        bid, ask = market.yes_bid, market.yes_ask
        bid = None if pd.isna(bid) else float(bid)
        ask = None if pd.isna(ask) else float(ask)
        mid = (bid + ask) / 2 if bid is not None and ask is not None and ask > 0 else np.nan
        liquid = bid is not None and ask is not None and 0 < bid < ask <= 1 and ask - bid <= max_spread
        trade = simulate_trade(q, bid, ask, outcome, edge) if liquid else {"side": None, "price": np.nan, "pnl": np.nan}
        rows.append({
            "ticker": market.ticker, "target_date": market.target_date.date(), "threshold": market.threshold,
            "entry_day": DAY_NAMES[market.entry_day], "days_known": market.days_known,
            "forecast": round(market.forecast), "actual": round(market.actual),
            "model_prob": q, "yes_bid": bid, "yes_ask": ask, "market_mid": mid, "liquid": liquid,
            "outcome": outcome, **{f"trade_{k}": v for k, v in trade.items()},
        })
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for day in DAY_NAMES:
        group = rows[(rows["entry_day"] == day) & rows["liquid"]]
        if group.empty:
            continue
        trades = group.dropna(subset=["trade_pnl"])
        out.append({
            "entry_day": day,
            "days_known": int(group["days_known"].mode().iloc[0]),
            "markets": len(group),
            "weeks": group["target_date"].nunique(),
            "model_brier": ((group["model_prob"] - group["outcome"]) ** 2).mean(),
            "market_brier": ((group["market_mid"] - group["outcome"]) ** 2).mean(),
            "trades": len(trades),
            "win_rate": (trades["trade_pnl"] > 0).mean() if len(trades) else np.nan,
            "avg_pnl_per_contract": trades["trade_pnl"].mean() if len(trades) else np.nan,
            "total_pnl_dollars": trades["trade_pnl"].sum(),
        })
    return pd.DataFrame(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--daily", default="data/tsa_daily_2026-12-11.csv")
    parser.add_argument("--kalshi", default="kalshi_history.csv")
    parser.add_argument("--since", default="2024-06-01", help="first week-ending Sunday to test")
    parser.add_argument("--entry-hour", type=int, default=12, help="entry time each day, hour in New York time")
    parser.add_argument("--edge", type=float, default=0.05, help="minimum edge after fees to simulate a trade")
    parser.add_argument("--max-spread", type=float, default=0.10, help="skip quotes with a wider bid-ask gap")
    parser.add_argument("--pause", type=float, default=0.1, help="seconds between Kalshi requests")
    parser.add_argument("--workers", type=int, default=6, help="parallel Kalshi requests")
    parser.add_argument("--refresh-prices", action="store_true", help="ignore the price cache")
    parser.add_argument("--price-cache", type=Path, default=Path("kalshi_entry_prices.csv"))
    parser.add_argument("--rows-output", type=Path, default=Path("market_backtest_rows.csv"))
    parser.add_argument("--summary-output", type=Path, default=Path("market_backtest_summary.csv"))
    args = parser.parse_args()

    daily = load_complete_daily(args.daily)
    markets = pd.read_csv(args.kalshi, parse_dates=["target_date"])
    last_complete = daily.index.max() - pd.Timedelta(days=(daily.index.max().dayofweek + 1) % 7)
    markets = markets[(markets["contract_type"] == "weekly") & (markets["target_date"] >= args.since)
                      & (markets["target_date"] <= last_complete) & markets["threshold"].notna()]
    print(f"{len(markets)} weekly markets, {markets['target_date'].nunique()} weeks")

    prices = load_entry_prices(markets, args.entry_hour, args.price_cache, args.refresh_prices, args.pause,
                               args.workers)
    rows = build_rows(daily, markets, prices, args.edge, args.max_spread)
    summary = summarize(rows)

    rows.to_csv(args.rows_output, index=False)
    summary.to_csv(args.summary_output, index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(summary.to_string(index=False))
    print(f"Wrote {args.rows_output}, {args.summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
