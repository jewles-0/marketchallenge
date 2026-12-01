import unittest

import pandas as pd

from tsa_features import complete_weekly, cyclic_week_features, holiday_names, load_complete_daily
from backtest_tsa import growth_forecast


class TSAFeatureTests(unittest.TestCase):
    def test_complete_weekly_excludes_partial_week_and_keeps_full_weeks(self):
        dates = pd.date_range("2026-11-23", "2026-11-29", freq="D")
        daily = pd.Series([2_000_000 + i for i in range(7)], index=dates, name="count")
        weekly = complete_weekly(daily)
        self.assertEqual(len(weekly), 1)
        self.assertEqual(int(weekly.iloc[0]), 2_000_003)

    def test_partial_week_is_excluded(self):
        dates = pd.date_range("2026-11-30", "2026-12-03", freq="D")
        daily = pd.Series([2_400_000] * 4, index=dates, name="count")
        weekly = complete_weekly(daily)
        self.assertTrue(weekly.empty)

    def test_thanksgiving_is_detected_in_week(self):
        names = holiday_names(pd.Timestamp("2026-11-29"))
        self.assertIn("Thanksgiving", names)

    def test_cyclic_features_are_finite(self):
        features = cyclic_week_features(pd.DatetimeIndex(["2026-12-06"]))
        self.assertFalse(features.isna().any().any())
        self.assertGreaterEqual(len(features.columns), 10)

    def test_growth_forecast_uses_prior_observations(self):
        index = pd.date_range("2023-01-01", periods=120, freq="7D")
        counts = pd.Series([2_000_000 + i * 1000 for i in range(120)], index=index, name="count")
        target = index[-1]
        history = counts.loc[: target - pd.Timedelta(days=7)]
        forecast = growth_forecast(history, target, 6)
        self.assertTrue(forecast > 0)
        self.assertFalse(pd.isna(forecast))


if __name__ == "__main__":
    unittest.main()
