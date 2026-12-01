import unittest

import pandas as pd

from scrape_tsa import parse_table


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


if __name__ == "__main__":
    unittest.main()
