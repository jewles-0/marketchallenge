#!/usr/bin/env python3
"""Rank TSA daily and weekly candidates for stable, predictable 2026 contracts."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tsa_features import complete_weekly, holiday_names, load_complete_daily


def date_distance(date_value: date, holiday: date) -> int:
    return abs((date_value - holiday).days)


def federal_holidays(year: int) -> list[tuple[date, str]]:
    from tsa_features import easter_sunday, last_weekday, nth_weekday

    holidays = [
        (date(year, 1, 1), "New Year's Day"),
        (date(year, 6, 19), "Juneteenth"),
        (date(year, 7, 4), "Independence Day"),
        (date(year, 11, 11), "Veterans Day"),
        (date(year, 12, 25), "Christmas"),
        (nth_weekday(year, 1, 0, 3), "Martin Luther King Jr. Day"),
        (nth_weekday(year, 2, 0, 3), "Presidents' Day"),
        (last_weekday(year, 5, 0), "Memorial Day"),
        (nth_weekday(year, 9, 0, 1), "Labor Day"),
        (nth_weekday(year, 10, 0, 2), "Columbus/Indigenous Peoples' Day"),
        (nth_weekday(year, 11, 3, 4), "Thanksgiving"),
    ]
    holidays.append((easter_sunday(year), "Easter"))
    return holidays


def nearest_holiday(value: date) -> tuple[int, str]:
    all_holidays = []
    for year in (value.year - 1, value.year, value.year + 1):
        all_holidays.extend(federal_holidays(year))
    distance, name = min(
        ((date_distance(value, holiday), name) for holiday, name in all_holidays),
        key=lambda item: item[0],
    )
    return distance, name


def yoy_aligned_forecast(daily: pd.Series, target: pd.Timestamp) -> tuple[float, float]:
    aligned = target - pd.Timedelta(days=364)
    point = float(daily.loc[aligned]) if aligned in daily.index else np.nan

    observed_errors = []
    for current in pd.date_range("2023-01-01", target - pd.Timedelta(days=1), freq="D"):
        prior = current - pd.Timedelta(days=364)
        if current in daily.index and prior in daily.index:
            observed_errors.append(daily.loc[current] - daily.loc[prior])

    median_error = float(np.nanmedian(observed_errors[-120:])) if observed_errors else 0.0
    forecast = point + median_error if np.isfinite(point) else np.nan
    mad = float(np.median(np.abs(np.asarray(observed_errors[-120:], dtype=float) - median_error))) if observed_errors else np.nan
    return forecast, mad


def weekday_stability(daily: pd.Series, target: pd.Timestamp) -> tuple[float, float]:
    post_covid = daily.loc["2023-01-01": target - pd.Timedelta(days=1)]
    same_weekday = post_covid[post_covid.index.day_of_week == target.day_of_week]
    if len(same_weekday) < 20:
        return np.nan, np.nan

    values = same_weekday.pct_change().dropna().abs().tail(260)
    median_pct = float(values.median())
    mad_pct = float(np.median(np.abs(values - median_pct)))
    return median_pct, mad_pct


def daily_candidates(daily: pd.Series, start: date, end: date) -> pd.DataFrame:
    rows = []
    for current in pd.date_range(start.isoformat(), end.isoformat(), freq="D"):
        forecast, forecast_mad = yoy_aligned_forecast(daily, current)
        median_pct_change, mad_pct_change = weekday_stability(daily, current)
        distance, holiday = nearest_holiday(current.date())
        week_names = holiday_names(current)

        distance_penalty = 0 if distance >= 14 else (14 - distance) / 14
        holiday_penalty = 1 if week_names else 0
        stability_penalty = 0 if np.isnan(mad_pct_change) else min(mad_pct_change / 0.03, 1)
        score = 100 * (1 - (0.45 * stability_penalty + 0.35 * distance_penalty + 0.20 * holiday_penalty))

        rows.append({
            "date": current.date(),
            "weekday": current.day_name(),
            "forecast": round(forecast) if np.isfinite(forecast) else np.nan,
            "forecast_mad": round(forecast_mad) if np.isfinite(forecast_mad) else np.nan,
            "weekday_median_daily_pct_change": median_pct_change,
            "weekday_mad_pct_change": mad_pct_change,
            "nearest_holiday": holiday,
            "distance_days_to_holiday": distance,
            "holiday_in_target_week": ", ".join(week_names) if week_names else "none",
            "stability_score": round(score, 1),
        })

    return pd.DataFrame(rows).sort_values(["stability_score", "distance_days_to_holiday"], ascending=[False, False])


def weekly_candidates(daily: pd.Series, sundays: list[date]) -> pd.DataFrame:
    weekly = complete_weekly(daily)
    rows = []
    for sunday in sundays:
        target = pd.Timestamp(sunday)
        aligned = target - pd.Timedelta(days=364)
        forecast = float(weekly.loc[aligned]) if aligned in weekly.index else np.nan

        errors = []
        for actual_sunday in weekly.loc["2023-01-01": target - pd.Timedelta(days=7)].index:
            prior = actual_sunday - pd.Timedelta(days=364)
            if prior in weekly.index:
                errors.append(weekly.loc[actual_sunday] - weekly.loc[prior])

        median_error = float(np.nanmedian(errors[-120:])) if errors else 0.0
        mad = float(np.median(np.abs(np.asarray(errors[-120:], dtype=float) - median_error))) if errors else np.nan
        if np.isfinite(forecast):
            forecast += median_error

        names = holiday_names(target)
        distance, holiday = nearest_holiday(sunday)
        holiday_penalty = 1 if names else 0
        distance_penalty = 0 if distance >= 14 else (14 - distance) / 14
        stability_penalty = 0 if np.isnan(mad) else min(mad / 150000, 1)
        score = 100 * (1 - (0.40 * stability_penalty + 0.35 * distance_penalty + 0.25 * holiday_penalty))

        rows.append({
            "week_ending_sunday": sunday,
            "forecast": round(forecast) if np.isfinite(forecast) else np.nan,
            "forecast_mad": round(mad) if np.isfinite(mad) else np.nan,
            "nearest_holiday": holiday,
            "distance_days_to_holiday": distance,
            "holiday_in_target_week": ", ".join(names) if names else "none",
            "stability_score": round(score, 1),
        })

    return pd.DataFrame(rows).sort_values("stability_score", ascending=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", default="tsa_daily.csv")
    parser.add_argument("--start", default="2026-12-07")
    parser.add_argument("--end", default="2026-12-21")
    parser.add_argument("--daily-output", type=Path, default=Path("daily_candidates.csv"))
    parser.add_argument("--weekly-output", type=Path, default=Path("weekly_candidates.csv"))
    args = parser.parse_args()

    daily = load_complete_daily(args.daily)
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    daily_table = daily_candidates(daily, start, end)
    first_sunday = end + timedelta(days=(6 - end.weekday()) % 7)
    sundays = [first_sunday]
    previous = first_sunday - timedelta(days=7)
    while previous >= start:
        sundays.append(previous)
        previous -= timedelta(days=7)
    weekly_table = weekly_candidates(daily, sorted(sundays))

    args.daily_output.parent.mkdir(parents=True, exist_ok=True)
    args.weekly_output.parent.mkdir(parents=True, exist_ok=True)
    daily_table.to_csv(args.daily_output, index=False)
    weekly_table.to_csv(args.weekly_output, index=False)

    print("Top daily stability candidates:")
    print(daily_table.head(10).to_string(index=False))
    print("\nWeekly candidates:")
    print(weekly_table.to_string(index=False))
    print(f"Wrote {args.daily_output}")
    print(f"Wrote {args.weekly_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
