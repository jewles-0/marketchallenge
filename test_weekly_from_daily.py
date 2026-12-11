import unittest

import pandas as pd

from tsa_features import days_known, weekly_from_daily

WEEK = pd.date_range("2026-12-07", "2026-12-13", freq="D")  # Mon-Sun, week ending 2026-12-13


class DaysKnownTests(unittest.TestCase):
    def test_counts_published_days(self):
        self.assertEqual(days_known("2026-12-13", "2026-12-07"), 0)  # Monday 9 AM: nothing of this week
        self.assertEqual(days_known("2026-12-13", "2026-12-11"), 4)  # Friday: Mon-Thu known
        self.assertEqual(days_known("2026-12-13", "2026-12-14"), 7)
        self.assertEqual(days_known("2026-12-13", "2026-12-01"), 0)


class WeeklyFromDailyTests(unittest.TestCase):
    def setUp(self):
        self.actual = pd.Series([1000.0] * 7, index=WEEK)
        self.predicted = pd.Series([2000.0] * 7, index=WEEK)

    def test_mixes_known_and_predicted_days(self):
        out = weekly_from_daily(self.predicted, self.actual, "2026-12-11")
        row = out.iloc[0]
        self.assertEqual(row["week_ending"], pd.Timestamp("2026-12-13"))
        self.assertEqual(row["days_known"], 4)
        self.assertEqual(row["days_predicted"], 3)
        self.assertAlmostEqual(row["weekly_forecast"], (4 * 1000 + 3 * 2000) / 7)

    def test_never_uses_actuals_after_forecast_date(self):
        out = weekly_from_daily(self.predicted, self.actual, "2026-12-07")
        self.assertEqual(out.iloc[0]["days_known"], 0)
        self.assertAlmostEqual(out.iloc[0]["weekly_forecast"], 2000)

    def test_unpublished_day_falls_back_to_prediction(self):
        actual = self.actual.drop(pd.Timestamp("2026-12-09"))  # Wednesday not yet posted
        out = weekly_from_daily(self.predicted, actual, "2026-12-11")
        self.assertEqual(out.iloc[0]["days_known"], 3)

    def test_missing_day_raises(self):
        with self.assertRaises(ValueError):
            weekly_from_daily(self.predicted.iloc[5:], self.actual, "2026-12-11")  # Fri missing


if __name__ == "__main__":
    unittest.main()
