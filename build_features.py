from pathlib import Path

import pandas as pd

from tsa_features import easter_sunday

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

output_path = project_folder / "features.csv"
features.to_csv(output_path, index=False)

saved = pd.read_csv(output_path)
print("Saved file:", output_path)
print("Rows and columns:", saved.shape)
print("Missing values:", saved.isna().sum().sum())