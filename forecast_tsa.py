#!/usr/bin/env python3
"""Produce TSA weekly/daily point forecasts and threshold probabilities."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_tsa import growth_forecast, threshold_probabilities, walk_forward
from tsa_features import complete_weekly, load_complete_daily, weekly_from_daily


def next_complete_sunday(daily: pd.Series) -> pd.Timestamp:
    latest = pd.Timestamp(daily.index.max()).normalize()
    sunday = latest + pd.Timedelta(days=(6 - latest.weekday()) % 7)
    if sunday <= latest:
        sunday += pd.Timedelta(days=7)
    return sunday


def daily_growth_forecast(daily: pd.Series, target: pd.Timestamp, windows: int = 6) -> float:
    prior = daily.loc[: target - pd.Timedelta(days=1)]
    ratios = []
    for date, value in reversed(list(prior.items())):
        aligned = date - pd.Timedelta(days=364)
        if date.year >= 2023 and aligned in daily.index and daily.loc[aligned] > 0:
            ratios.append(value / daily.loc[aligned] - 1)
        if len(ratios) == windows:
            break
    aligned = target - pd.Timedelta(days=364)
    if aligned not in daily.index or not ratios:
        return np.nan
    return round(daily.loc[aligned] * (1 + np.nanmedian(ratios)))


def daily_backtest_residuals(daily: pd.Series, target: pd.Timestamp) -> np.ndarray:
    results = []
    first = pd.Timestamp("2024-01-01")
    for date in pd.date_range(first, target - pd.Timedelta(days=1), freq="D"):
        point = daily_growth_forecast(daily, date)
        if np.isfinite(point) and date in daily.index:
            results.append(daily.loc[date] - point)
    return np.asarray(results[-260:], dtype=float)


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


def nowcast_errors(daily: pd.Series, entry_date: pd.Timestamp, weeks: int = 80) -> np.ndarray:
    """Errors of past nowcasts made on the same weekday as `entry_date` (same number of known days)."""
    entry_date = pd.Timestamp(entry_date).normalize()
    this_sunday = entry_date + pd.Timedelta(days=6 - entry_date.dayofweek)
    last = published_through(entry_date)
    errors = []
    for back in range(1, weeks + 1):
        sunday = this_sunday - pd.Timedelta(days=7 * back)
        past_entry = entry_date - pd.Timedelta(days=7 * back)
        week = daily.reindex(pd.date_range(sunday - pd.Timedelta(days=6), sunday))
        if sunday > last or week.isna().any():
            continue
        point, _ = nowcast(daily, sunday, past_entry)
        errors.append(float(week.mean()) - point)
    return np.asarray(errors, dtype=float)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", default="tsa_daily.csv")
    parser.add_argument("--weekly-ending", help="Future Sunday, for example 2026-12-13")
    parser.add_argument("--daily-date", help="Future calendar date, for example 2026-12-01")
    parser.add_argument("--weekly-growth-weeks", type=int, choices=(4, 6, 8), default=6)
    parser.add_argument("--threshold", action="append", type=float, default=[])
    parser.add_argument("--daily-output", type=Path, default=Path("future_forecast.csv"))
    parser.add_argument("--as-of", help="Forecast date (default today). Known days of the target week are used.")
    args = parser.parse_args()

    daily = load_complete_daily(args.daily)
    weekly = complete_weekly(daily)

    latest_sunday = weekly.index.max()
    target_week = pd.Timestamp(args.weekly_ending).normalize() if args.weekly_ending else latest_sunday + pd.Timedelta(days=7)
    if target_week.weekday() != 6:
        target_week += pd.Timedelta(days=(6 - target_week.weekday()) % 7)

    backtest = walk_forward(weekly, 2024)
    model = f"growth{args.weekly_growth_weeks}"
    backtest_errors = backtest["actual"] - backtest[model]
    residuals = backtest_errors.dropna().iloc[-260:].to_numpy(dtype=float)

    history = weekly.loc[:latest_sunday]
    weekly_point = growth_forecast(history, target_week, args.weekly_growth_weeks)

    target_daily = pd.Timestamp(args.daily_date).normalize() if args.daily_date else pd.Timestamp(daily.index.max()).normalize() + pd.Timedelta(days=1)
    daily_point = daily_growth_forecast(daily, target_daily)

    output = {
        "weekly_target": target_week,
        "weekly_forecast": round(weekly_point) if np.isfinite(weekly_point) else np.nan,
        "daily_target": target_daily,
        "daily_forecast": round(daily_point) if np.isfinite(daily_point) else np.nan,
    }

    if len(residuals) >= 20:
        output["weekly_residual_p05"] = round(weekly_point + np.quantile(residuals, 0.05))
        output["weekly_residual_p50"] = round(weekly_point + np.quantile(residuals, 0.50))
        output["weekly_residual_p95"] = round(weekly_point + np.quantile(residuals, 0.95))

    rows = [output]
    if args.threshold:
        for threshold in args.threshold:
            probability = np.nan
            if len(residuals) >= 20:
                probability = float(np.mean((residuals + weekly_point) > threshold))
            rows[0][f"probability_above_{int(threshold)}"] = probability

    # Nowcast: real counts for the days TSA has already published this week, predictions for the rest.
    # Backtests show this cuts the weekly error from ~51k (0 days known) to ~31k (4 days known).
    as_of = pd.Timestamp(args.as_of).normalize() if args.as_of else pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    if target_week - pd.Timedelta(days=6) <= published_through(as_of) < target_week:
        now_point, known = nowcast(daily, target_week, as_of)
        now_errors = nowcast_errors(daily, as_of)
        rows[0]["as_of"] = as_of.date()
        rows[0]["days_known"] = known
        rows[0]["weekly_nowcast"] = round(now_point)
        if len(now_errors) >= 20:
            rows[0]["nowcast_p05"] = round(now_point + np.quantile(now_errors, 0.05))
            rows[0]["nowcast_p95"] = round(now_point + np.quantile(now_errors, 0.95))
            for threshold in args.threshold:
                rows[0][f"nowcast_probability_above_{int(threshold)}"] = float(np.mean(now_point + now_errors > threshold))

    frame = pd.DataFrame(rows)
    args.daily_output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.daily_output, index=False)
    print(frame.to_string(index=False))
    print(f"Wrote {args.daily_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
