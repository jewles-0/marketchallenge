import unittest
from unittest.mock import patch

import pandas as pd

from scrape_tsa import parse_table, scrape_years


class ParseTableTests(unittest.TestCase):
    def test_parses_table_and_normalizes_dates(self):
        html = """
        <html><body><table>
          <tr><th>Date</th><th>Travelers</th></tr>
          <tr><td>June 1, 2026</td><td>2,571,680</td></tr>
          <tr><td>2026-06-02</td><td>2570000</td></tr>
        </table></body></html>
        """
        frame = parse_table(html)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame["count"].iloc[0], 2571680)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(frame["date"]))

    @patch("scrape_tsa.fetch")
    def test_scrape_years_uses_current_page_for_2026(self, mock_fetch):
        mock_fetch.return_value = """
        <html><body><table>
          <tr><th>Date</th><th>Travelers</th></tr>
          <tr><td>June 1, 2026</td><td>2,571,680</td></tr>
        </table></body></html>
        """

        frame = scrape_years([2025, 2026])

        requested_urls = [call.args[0] for call in mock_fetch.call_args_list]
        self.assertIn("https://www.tsa.gov/travel/passenger-volumes/2025", requested_urls)
        self.assertIn("https://www.tsa.gov/travel/passenger-volumes", requested_urls)
        self.assertNotIn("https://www.tsa.gov/travel/passenger-volumes/2026", requested_urls)
        self.assertEqual(len(frame), 1)


if __name__ == "__main__":
    unittest.main()
