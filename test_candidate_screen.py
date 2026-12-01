import unittest

import pandas as pd

from candidate_screen import daily_candidates, nearest_holiday, weekly_candidates


class CandidateScreenTests(unittest.TestCase):
    def test_daily_candidates_cover_requested_range(self):
        index = pd.date_range("2023-01-01", "2026-12-21", freq="D")
        daily = pd.Series([2_000_000 + i * 100 for i in range(len(index))], index=index, name="count")
        frame = daily_candidates(daily, pd.Timestamp("2026-12-07").date(), pd.Timestamp("2026-12-21").date())
        self.assertEqual(len(frame), 15)
        self.assertIn("stability_score", frame.columns)
        self.assertGreaterEqual(frame["stability_score"].min(), 0)
        self.assertLessEqual(frame["stability_score"].max(), 100)

    def test_nearest_holiday_finds_christmas(self):
        distance, name = nearest_holiday(pd.Timestamp("2026-12-24").date())
        self.assertEqual(name, "Christmas")
        self.assertEqual(distance, 1)


if __name__ == "__main__":
    unittest.main()
