import unittest

from market_decision import evaluate


class MarketDecisionTests(unittest.TestCase):
    def test_yes_position_expected_profit_formula(self):
        result = evaluate("YES", 0.70, 40.0, 100.0)
        self.assertAlmostEqual(result["contracts"], 250.0)
        self.assertAlmostEqual(result["win_profit"], 150.0)
        self.assertAlmostEqual(result["expected_profit"], 75.0)

    def test_no_position_uses_inverse_probability_and_price(self):
        result = evaluate("NO", 0.70, 40.0, 100.0)
        self.assertAlmostEqual(result["probability_side_wins"], 0.30)
        self.assertAlmostEqual(result["effective_entry_price"], 0.60)


if __name__ == "__main__":
    unittest.main()
