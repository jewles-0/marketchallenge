from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

project_folder = Path(__file__).resolve().parent
figures_folder = project_folder / "figures"
figures_folder.mkdir(exist_ok=True)

df = pd.read_csv(project_folder / "features.csv", parse_dates=["date"])

# Chart 1: average daily TSA screenings for each weekday
weekday_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday_mean = df.groupby("day_of_week")["count"].mean().reindex(range(7))
weekday_mean.index = weekday_names

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(weekday_mean.index, weekday_mean / 1_000_000, color="#33658A")
ax.set_title("Average daily TSA screenings by weekday")
ax.set_ylabel("Average screenings (millions)")
ax.set_xlabel("January 2, 2023 – December 10, 2026")
fig.tight_layout()
fig.savefig(figures_folder / "weekday_average.png", dpi=200)
plt.close(fig)

# Print the values so we can write an accurate finding in EDA.md.
print(weekday_mean.round().astype(int).to_string())
print("Busiest weekday:", weekday_mean.idxmax())
print("Quietest weekday:", weekday_mean.idxmin())
print("Difference in average screenings:", round(weekday_mean.max() - weekday_mean.min()))

# Chart 2: recent year-over-year growth in TSA screenings
growth = df.sort_values("date").set_index("date")["yoy_ratio_28"]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(growth.index, growth, color="#33658A", linewidth=1.5)
ax.axhline(1.0, color="gray", linestyle="--", label="Same volume as prior year")
ax.set_title("Year-over-year change in 28-day TSA screening totals")
ax.set_xlabel("Target date")
ax.set_ylabel("Ratio to the comparable 28-day period one year earlier")
ax.legend()
fig.tight_layout()
fig.savefig(figures_folder / "yoy_ratio_28.png", dpi=200)
plt.close(fig)

# Compare two target dates four weeks apart going into December.
check_dates = pd.to_datetime(["2026-11-12", "2026-12-10"])
growth_percent = (growth.loc[check_dates] - 1) * 100
print("Year-over-year change (%) at each target date:")
print(growth_percent.round(2).to_string())

# Chart 3: daily screenings in the week before and after each holiday
holiday_data = df.loc[df["date"].dt.year.isin([2023, 2024, 2025])].copy()
holiday_data["year"] = holiday_data["date"].dt.year

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, holiday, flag in zip(
    axes,
    ["Thanksgiving", "Christmas"],
    ["is_thanksgiving", "is_christmas"],
):
    # Line up each holiday by distance from the holiday date, using the full table so that
    # days in early January (after Christmas) are not dropped by a calendar-year filter.
    frames = []
    for holiday_date in holiday_data.loc[holiday_data[flag] == 1, "date"]:
        nearby = df.loc[(df["date"] - holiday_date).dt.days.between(-7, 7)].copy()
        nearby["days_from_holiday"] = (nearby["date"] - holiday_date).dt.days
        nearby["year"] = holiday_date.year
        frames.append(nearby)
    window = pd.concat(frames)

    counts = window.pivot(index="days_from_holiday", columns="year", values="count")
    (counts / 1_000_000).plot(ax=ax, marker="o", markersize=3)

    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title(holiday)
    ax.set_xlabel("Days from holiday (0 = holiday)")
    ax.set_xticks([-7, -5, -3, -1, 0, 1, 3, 5, 7])
    ax.legend(title="Year")

    print(f"\n{holiday}: screenings on selected days")
    print(counts.loc[[-7, 0, 3]].to_string())

axes[0].set_ylabel("Daily TSA screenings (millions)")
fig.suptitle("TSA screenings around Thanksgiving and Christmas, 2023–2025")
fig.tight_layout()
fig.savefig(figures_folder / "holiday_travel.png", dpi=200)
plt.close(fig)

# Rank dates by the size of the change from the same weekday one week earlier.
changes = df[["date", "count", "lag_7"]].copy()
changes["prior_date"] = changes["date"] - pd.Timedelta(days=7)
changes["change"] = changes["count"] - changes["lag_7"]
changes["absolute_change"] = changes["change"].abs()
changes["percent_change"] = (100 * changes["change"] / changes["lag_7"]).round(1)

top_10 = changes.nlargest(10, "absolute_change").copy()
columns = ["date", "prior_date", "count", "lag_7", "change", "percent_change"]

print("\n10 largest changes from the same weekday one week earlier:")
print(top_10[columns].to_string(index=False))
