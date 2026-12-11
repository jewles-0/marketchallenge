from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

import pandas as pd


def test_future_counts_do_not_change_earlier_predictors():
    project = Path(__file__).resolve().parent
    cutoff = "2026-12-07"
    snapshot_name = "tsa_daily_2026-12-11.csv"

    original = pd.read_csv(project / "features.csv").set_index("date")

    with TemporaryDirectory() as folder:
        temp = Path(folder)
        (temp / "data").mkdir()
        shutil.copy(project / "build_features.py", temp)
        shutil.copy(project / "tsa_features.py", temp)

        daily = pd.read_csv(project / "data" / snapshot_name)
        daily.loc[daily["date"] >= cutoff, "count"] += 1_000_000
        daily.to_csv(temp / "data" / snapshot_name, index=False)

        subprocess.run([sys.executable, str(temp / "build_features.py")], check=True)
        changed = pd.read_csv(temp / "features.csv").set_index("date")

    # Confirm that the modified count actually made it into the rebuilt CSV.
    assert changed.loc[cutoff, "count"] == original.loc[cutoff, "count"] + 1_000_000

    # Compare every other column through December 7, including December 7 itself.
    pd.testing.assert_frame_equal(
        original.loc[:cutoff].drop(columns="count"),
        changed.loc[:cutoff].drop(columns="count"),
    )


def test_holiday_window_and_growth_ratio():
    features = pd.read_csv(Path(__file__).resolve().parent / "features.csv").set_index("date")

    # Thanksgiving 2025 was Nov 27. The Sunday after (Nov 30) is a peak travel day and must be flagged.
    assert features.loc["2025-11-27", "is_thanksgiving"] == 1
    assert features.loc["2025-11-30", "near_thanksgiving"] == 1
    assert features.loc["2025-11-30", "days_to_nearest_holiday"] == 3
    assert features.loc["2025-11-30", "after_holiday"] == 1
    assert features.loc["2025-12-01", "near_thanksgiving"] == 0

    # Year-over-year growth should be a plausible ratio, not a count or a missing value.
    assert features["yoy_ratio_28"].between(0.8, 1.5).all()


if __name__ == "__main__":
    test_future_counts_do_not_change_earlier_predictors()
    test_holiday_window_and_growth_ratio()
    print("PASS: no leakage through December 7, and holiday/growth features look right.")
