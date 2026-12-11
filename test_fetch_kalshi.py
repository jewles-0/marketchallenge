import unittest
from datetime import date

import pandas as pd

from fetch_kalshi import blank_inconsistent_values, build_history, normalize


def market(**overrides):
    base = {
        "event_ticker": "KXTSAW-26DEC06",
        "ticker": "KXTSAW-26DEC06-A2.25",
        "floor_strike": 2250000,
        "strike_type": "greater",
        "close_time": "2026-12-07T04:59:00Z",
        "last_price_dollars": "0.9900",
        "previous_price_dollars": "0.9800",
        "previous_yes_bid_dollars": "0.9700",
        "previous_yes_ask_dollars": "1.0000",
        "volume_fp": "120.00",
        "result": "yes",
        "expiration_value": "2,282,253",
        "settlement_ts": "2026-12-07T15:01:04Z",
        "rules_primary": "If weekly average TSA airport screenings are above 2.25 million for the week ending December 06, 2026, according to the TSA, then the market resolves to Yes.",
    }
    base.update(overrides)
    return base


class NormalizeTests(unittest.TestCase):
    def test_current_weekly_market(self):
        row = normalize(market(), "KXTSAW")
        self.assertEqual(row["contract_type"], "weekly")
        self.assertEqual(row["target_date"], "2026-12-06")
        self.assertEqual(row["threshold"], 2250000)
        self.assertEqual(row["settled_value"], 2282253)
        self.assertAlmostEqual(row["last_price"], 0.99)

    def test_legacy_market_without_strike_fields(self):
        row = normalize(market(
            event_ticker="TSAW-21JUL17", ticker="TSAW-21JUL17-A2.041", floor_strike=None, strike_type=None,
            yes_sub_title="Above 2,041,682",
            rules_primary="If weekly average TSA airport screenings are above 2,041,682 for the week ending July 18, 2021, then the market resolves to Yes.",
        ), "KXTSAW")
        self.assertEqual(row["threshold"], 2041682)
        self.assertEqual(row["strike_type"], "greater")
        self.assertEqual(row["target_date"], date(2021, 7, 18).isoformat())  # Sunday, not the ticker's Saturday

    def test_text_expiration_value_becomes_missing(self):
        row = normalize(market(expiration_value="Above 2.35 million"), "KXTSAW")
        self.assertIsNone(row["settled_value"])

    def test_daily_market_is_at_least(self):
        row = normalize(market(
            event_ticker="KXTSAD-26DEC10", ticker="KXTSAD-26DEC10-T2400000", floor_strike=2400000,
            strike_type="greater_or_equal",
            rules_primary="If the first published number of nationwide TSA passenger screenings on December 10, 2026 is at least 2,400,000 passengers, then the market resolves to Yes.",
        ), "KXTSAD")
        self.assertEqual(row["contract_type"], "daily")
        self.assertEqual(row["target_date"], "2026-12-10")


class ConsistencyTests(unittest.TestCase):
    def test_blanks_value_that_contradicts_results(self):
        rows = [
            normalize(market(ticker="A", floor_strike=2200000, result="yes", expiration_value="2"), "KXTSAW"),
            normalize(market(ticker="B", floor_strike=2600000, result="no", expiration_value="2"), "KXTSAW"),
        ]
        cleaned = blank_inconsistent_values(pd.DataFrame(rows))
        self.assertTrue(cleaned["settled_value"].isna().all())

    def test_keeps_consistent_value_and_drops_unsettled(self):
        rows = [
            normalize(market(ticker="A", floor_strike=2200000, result="yes"), "KXTSAW"),
            normalize(market(ticker="B", floor_strike=2300000, result="no"), "KXTSAW"),
            normalize(market(ticker="C", result=""), "KXTSAW"),
        ]
        history = build_history(rows)
        self.assertEqual(list(history["ticker"]), ["A", "B"])
        self.assertTrue((history["settled_value"] == 2282253).all())


if __name__ == "__main__":
    unittest.main()
