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


if __name__ == "__main__":
    test_future_counts_do_not_change_earlier_predictors()
    print("PASS: Changing December 7 and later counts left all predictors through December 7 unchanged.")