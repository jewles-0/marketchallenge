#!/usr/bin/env python3
"""Create a simple TSA weekly forecast using aligned year-over-year growth."""

import argparse
from datetime import date, timedelta

import pandas as pd


def easter_sunday(year: int) -> date:
    """Calculate Gregorian Easter Sunday."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (occurrence - 1))


def last_weekday(year: int, month: int, weekday: int) -> date:
    next_month = date(year + (month == 12), (month % 12) + 1, 1)
    last = next_month - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def holiday_flags(week_ending: pd.Timestamp) -> list[str]:
    monday = (week_ending - timedelta(days=6)).date()
    ending = week_ending.date()
    year = monday.year
    flags: list[str] = []

    easter = easter_sunday(year)
    if monday <= easter <= ending:
        flags.append("Easter")

    fixed_holidays = [
        (1, 1, "New Year's Day"),
        (6, 19, "Juneteenth"),
        (7, 4, "Independence Day"),
        (11, 11, "Veterans Day"),
        (12, 25, "Christmas"),
    ]
    for month, day, name in fixed_holidays:
        if monday <= date(year, month, day) <= ending:
            flags.append(name)

    movable_holidays = [
        (nth_weekday(year, 1, 0, 3), "Martin Luther King Jr. Day"),
        (nth_weekday(year, 2, 0, 3), "Presidents' Day"),
        (last_weekday(year, 5, 0), "Memorial Day"),
        (nth_weekday(year, 9, 0, 1), "Labor Day"),
        (nth_weekday(year, 10, 0, 2), "Columbus/Indigenous Peoples' Day"),
        (nth_weekday(year, 11, 3, 4), "Thanksgiving"),
    ]
    for holiday, name in movable_holidays:
        if monday <= holiday <= ending:
            flags.append(name)

    return flags


def sunday_for(value: str) -> pd.Timestamp:
    day = pd.Timestamp(value).normalize()
    return day + pd.Timedelta(days=(6 - day.weekday()) % 7)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=str, default="tsa_daily.csv")
    parser.add_argument("--week-ending", type=str, help="YYYY-MM-DD (target Sunday)")
    parser.add_argument("--growth-weeks", type=int, default=6)
    args = parser.parse_args()

    daily = pd.read_csv(args.daily, parse_dates=["date"]).set_index("date")["count"].sort_index()
    weekly = daily.resample("W-SUN").mean().round()

    target = sunday_for(args.week_ending) if args.week_ending else sunday_for(str(daily.index.max().date()))
    target = pd.Timestamp(target).normalize()

    year_ago = target - pd.Timedelta(days=364)
    if year_ago not in weekly.index:
        raise SystemExit(f"No 364-day-aligned comparison week at {year_ago.date()}")

    ratios = []
    recent_sundays = []
    available = list(reversed(weekly.loc[:target].index))
    for sunday in available:
        if len(ratios) >= args.growth_weeks:
            break
        aligned = sunday - pd.Timedelta(days=364)
        if sunday.year < 2023 or aligned not in weekly.index:
            continue
        if weekly.loc[aligned] > 0:
            ratios.append(weekly.loc[sunday] / weekly.loc[aligned] - 1)
            recent_sundays.append(sunday)

    growth = pd.Series(ratios).median() if ratios else 0.0
    forecast = round(weekly.loc[year_ago] * (1 + growth))

    flags = holiday_flags(target)
    year_ago_flags = holiday_flags(year_ago)

    print(f"Target week ending: {target.date()}")
    print(f"364-day comparison: {year_ago.date()}")
    print(f"Aligned prior count: {weekly.loc[year_ago]:,.0f}")
    print(f"Recent median YoY growth: {growth:.2%}")
    print(f"Baseline forecast: {forecast:,.0f}")
    print(f"Target holiday flags: {', '.join(flags) if flags else 'none'}")
    print(f"Prior-year holiday flags: {', '.join(year_ago_flags) if year_ago_flags else 'none'}")

    if ratios:
        print("Growth observations:")
        for sunday, ratio in zip(reversed(recent_sundays), reversed(ratios)):
            print(f"  {sunday.date()}: {ratio:.2%}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
