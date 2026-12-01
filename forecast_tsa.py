#!/usr/bin/env python3
"""Produce TSA weekly/daily point forecasts and threshold probabilities."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_tsa import growth_forecast, threshold_probabilities, walk_forward
from tsa_features import complete_weekly, load_complete_daily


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", default="tsa_daily.csv")
    parser.add_argument("--weekly-ending", help="Future Sunday, for example 2026-12-13")
    parser.add_argument("--daily-date", help="Future calendar date, for example 2026-12-01")
    parser.add_argument("--weekly-growth-weeks", type=int, choices=(4, 6, 8), default=6)
    parser.add_argument("--threshold", action="append", type=float, default=[])
    parser.add_argument("--daily-output", type=Path, default=Path("future_forecast.csv"))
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

    frame = pd.DataFrame(rows)
    args.daily_output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.daily_output, index=False)
    print(frame.to_string(index=False))
    print(f"Wrote {args.daily_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
