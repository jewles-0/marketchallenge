import unittest

import pandas as pd

from market_backtest import kalshi_fee, published_through, simulate_trade


class PublishedThroughTests(unittest.TestCase):
    def test_weekday_and_weekend_timing(self):
        # Week of Mon 2026-12-07. TSA posts Mon-Fri; nothing new on weekends.
        self.assertEqual(published_through("2026-12-08"), pd.Timestamp("2026-12-07"))  # Tue: Mon known
        self.assertEqual(published_through("2026-12-11"), pd.Timestamp("2026-12-10"))  # Fri: Thu known
        self.assertEqual(published_through("2026-12-12"), pd.Timestamp("2026-12-10"))  # Sat: still Thu
        self.assertEqual(published_through("2026-12-13"), pd.Timestamp("2026-12-10"))  # Sun: still Thu
        self.assertEqual(published_through("2026-12-14"), pd.Timestamp("2026-12-13"))  # Mon: weekend posted


class TradeTests(unittest.TestCase):
    def test_fee(self):
        self.assertAlmostEqual(kalshi_fee(0.50), 0.02)  # 0.07 * 0.25 = 0.0175 -> rounds up to 2 cents

    def test_buys_yes_only_when_edge_beats_cost(self):
        trade = simulate_trade(q=0.70, bid=0.55, ask=0.60, outcome=1, edge=0.05)
        self.assertEqual(trade["side"], "YES")
        self.assertAlmostEqual(trade["pnl"], 1 - 0.60 - 0.02)
        self.assertIsNone(simulate_trade(q=0.64, bid=0.55, ask=0.60, outcome=1, edge=0.05)["side"])

    def test_buys_no_when_model_is_below_bid(self):
        trade = simulate_trade(q=0.20, bid=0.40, ask=0.45, outcome=0, edge=0.05)
        self.assertEqual(trade["side"], "NO")
        self.assertAlmostEqual(trade["pnl"], 1 - 0.60 - 0.02)


if __name__ == "__main__":
    unittest.main()
