from datetime import date
from pathlib import Path

import pandas as pd

from tsa_features import easter_sunday, last_weekday, nth_weekday

project_folder = Path(__file__).resolve().parent
snapshot = project_folder / "data" / "tsa_daily_2026-12-11.csv"

df = pd.read_csv(snapshot, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

df["day_of_week"] = df["date"].dt.day_of_week
df["month"] = df["date"].dt.month
df["week_ending_sunday"] = df["date"] + pd.to_timedelta(
    6 - df["day_of_week"], unit="D"
)

counts_by_date = df.set_index("date")["count"]

df["lag_7"] = (df["date"] - pd.Timedelta(days=7)).map(counts_by_date)
df["lag_364"] = (df["date"] - pd.Timedelta(days=364)).map(counts_by_date)

lag_14 = (df["date"] - pd.Timedelta(days=14)).map(counts_by_date)
lag_21 = (df["date"] - pd.Timedelta(days=21)).map(counts_by_date)
lag_28 = (df["date"] - pd.Timedelta(days=28)).map(counts_by_date)

df["prior_4_same_weekday_mean"] = (df["lag_7"] + lag_14 + lag_21 + lag_28) / 4

# Recent year-over-year growth. The window is the 28 days ending 7 days before the target,
# so it uses no count newer than lag_7 does (safe for forecasts up to 7 days ahead).
# Both sums cover the same weekdays, because 364 days = exactly 52 weeks.
rolling_28 = counts_by_date.rolling("28D").sum()
recent_sum = (df["date"] - pd.Timedelta(days=7)).map(rolling_28)
year_ago_sum = (df["date"] - pd.Timedelta(days=7 + 364)).map(rolling_28)
df["yoy_ratio_28"] = recent_sum / year_ago_sum

# Last year's same-weekday count scaled by recent growth: the repo's growth baseline, as one predictor.
df["lag_364_x_yoy"] = df["lag_364"] * df["yoy_ratio_28"]

features = df.loc[df["date"] >= "2023-01-02"].copy()

features["split"] = "train"
features.loc[features["date"] >= "2024-12-30", "split"] = "validation"
features.loc[features["date"] >= "2025-12-29", "split"] = "test"
features.loc[features["date"] >= "2026-12-07", "split"] = "live"

dates = features["date"]

# Thanksgiving is the fourth Thursday in November.
features["is_thanksgiving"] = (
    (dates.dt.month == 11)
    & (dates.dt.day_of_week == 3)
    & dates.dt.day.between(22, 28)
).astype(int)

features["is_christmas"] = ((dates.dt.month == 12) & (dates.dt.day == 25)).astype(int)
features["is_new_year"] = ((dates.dt.month == 1) & (dates.dt.day == 1)).astype(int)

easter_dates = dates.dt.year.map(easter_sunday)
features["is_easter"] = (dates.dt.date == easter_dates).astype(int)

# Travel peaks fall on the days AROUND a holiday (e.g. the Sunday after Thanksgiving),
# not only on the day itself, so flag a +/- 3 day window and the distance to the nearest holiday.
HOLIDAY_WINDOW = 3
DISTANCE_CAP = 14


def holiday_dates(year: int) -> dict:
    return {
        "new_year": date(year, 1, 1),
        "easter": easter_sunday(year),
        "memorial_day": last_weekday(year, 5, 0),
        "july_4": date(year, 7, 4),
        "labor_day": nth_weekday(year, 9, 0, 1),
        "thanksgiving": nth_weekday(year, 11, 3, 4),
        "christmas": date(year, 12, 25),
    }


years = range(dates.dt.year.min() - 1, dates.dt.year.max() + 2)
holidays = [(name, pd.Timestamp(day)) for year in years for name, day in holiday_dates(year).items()]

for name in holiday_dates(2026):
    days = [day for holiday, day in holidays if holiday == name]
    features[f"near_{name}"] = dates.apply(
        lambda d: int(any(abs((d - day).days) <= HOLIDAY_WINDOW for day in days))
    )


def nearest_holiday_offset(d: pd.Timestamp) -> int:
    """Signed days from the nearest holiday: negative = before it, positive = after it."""
    return min(((d - day).days for _, day in holidays), key=abs)


offsets = dates.apply(nearest_holiday_offset)
features["days_to_nearest_holiday"] = offsets.abs().clip(upper=DISTANCE_CAP)
features["after_holiday"] = (offsets > 0).astype(int)

output_path = project_folder / "features.csv"
features.to_csv(output_path, index=False)

saved = pd.read_csv(output_path)
print("Saved file:", output_path)
print("Rows and columns:", saved.shape)
print("Missing values:", saved.isna().sum().sum())
