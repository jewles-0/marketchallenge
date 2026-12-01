"""Shared feature engineering and holiday utilities for TSA passenger forecasts."""

from datetime import date, timedelta

import numpy as np
import pandas as pd


def easter_sunday(year: int) -> date:
    """Return Gregorian Easter Sunday using the anonymous Gregorian algorithm."""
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


def holiday_names(week_ending: pd.Timestamp) -> list[str]:
    """Return holidays occurring in the Monday-through-Sunday target week."""
    monday = (week_ending - timedelta(days=6)).date()
    ending = week_ending.date()
    year = monday.year
    names: list[str] = []

    easter = easter_sunday(year)
    if monday <= easter <= ending:
        names.append("Easter")

    fixed = (
        (1, 1, "New Year's Day"),
        (6, 19, "Juneteenth"),
        (7, 4, "Independence Day"),
        (11, 11, "Veterans Day"),
        (12, 25, "Christmas"),
    )
    for month, day, name in fixed:
        if monday <= date(year, month, day) <= ending:
            names.append(name)

    movable = (
        (nth_weekday(year, 1, 0, 3), "Martin Luther King Jr. Day"),
        (nth_weekday(year, 2, 0, 3), "Presidents' Day"),
        (last_weekday(year, 5, 0), "Memorial Day"),
        (nth_weekday(year, 9, 0, 1), "Labor Day"),
        (nth_weekday(year, 10, 0, 2), "Columbus/Indigenous Peoples' Day"),
        (nth_weekday(year, 11, 3, 4), "Thanksgiving"),
    )
    for holiday, name in movable:
        if monday <= holiday <= ending:
            names.append(name)

    return names


def load_complete_daily(path: str) -> pd.Series:
    """Load a daily TSA count series and enforce a unique, sorted index."""
    daily = pd.read_csv(path, parse_dates=["date"])
    daily = daily.drop_duplicates("date", keep="last")
    daily = daily.sort_values("date")
    return pd.Series(daily["count"].to_numpy(), index=pd.DatetimeIndex(daily["date"]), name="count")


def complete_weekly(daily: pd.Series) -> pd.Series:
    """Build Mon-Sun averages, retaining only weeks with all seven dates."""
    daily = daily.sort_index()
    weekly = daily.resample("W-SUN").mean().round()
    complete: list[float] = []
    dates: list[pd.Timestamp] = []
    for sunday in weekly.index:
        monday = sunday - pd.Timedelta(days=6)
        expected = pd.date_range(monday, sunday, freq="D")
        week = daily.reindex(expected)
        if len(week) == 7 and week.notna().all():
            dates.append(sunday)
            complete.append(round(float(week.mean())))
    return pd.Series(complete, index=pd.DatetimeIndex(dates), name="count")


def cyclic_week_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Create cyclic week-of-year and trend features for the Sunday of a week."""
    week = index.isocalendar().week.astype(float).to_numpy()
    angle = 2 * np.pi * week / 52.1775
    frame = pd.DataFrame(index=index)
    frame["trend"] = (index.year - 2023) + (index.day_of_year - 1) / 366
    frame["sin1"] = np.sin(angle)
    frame["cos1"] = np.cos(angle)
    frame["sin2"] = np.sin(2 * angle)
    frame["cos2"] = np.cos(2 * angle)

    for name in (
        "Easter", "Memorial Day", "Juneteenth", "Independence Day",
        "Labor Day", "Thanksgiving", "Christmas", "New Year's Day",
    ):
        frame[name] = [1.0 if name in holiday_names(sunday) else 0.0 for sunday in index]
    return frame
