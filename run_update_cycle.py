#!/usr/bin/env python3
"""Refresh TSA data and regenerate forecasts on a scheduled cycle."""

import csv
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "bin" / "python"
ACTIVE_END_DATE = date(2026, 12, 22)


def new_york_now() -> datetime:
    return datetime.now(ZoneInfo("America/New_York"))


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def append_log(status: str, detail: str = "") -> None:
    log_path = ROOT / "update_log.csv"
    write_header = not log_path.exists()
    now = new_york_now()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(["timestamp_et", "status", "detail"])
        writer.writerow([now.isoformat(timespec="seconds"), status, detail.replace("\n", " | ")])


def main() -> int:
    now = new_york_now()
    if now.date() > ACTIVE_END_DATE:
        append_log("skipped", "Automation end date has passed")
        print("TSA update automation ended after 2026-12-22.")
        return 0

    try:
        run([str(PYTHON), "scrape_tsa.py", "--start-year", "2019", "--end-year", str(now.year)])

        # Kalshi history is nice-to-have: a Kalshi outage should not block the TSA forecast.
        try:
            run([str(PYTHON), "fetch_kalshi.py"])
        except subprocess.CalledProcessError as exc:
            append_log("warning", f"fetch_kalshi.py failed with exit code {exc.returncode}; kept previous kalshi_history.csv")
        run([str(PYTHON), "backtest_tsa.py", "--start-year", "2024", "--threshold", "2400000", "--threshold", "2500000", "--threshold", "2600000"])

        # Forecast the next Sunday after the latest complete TSA Sunday and the next calendar day.
        forecast_date = now.date()
        run([
            str(PYTHON), "forecast_tsa.py",
            "--weekly-ending", forecast_date.isoformat(),
            "--threshold", "2400000",
            "--threshold", "2500000",
            "--threshold", "2600000",
        ])

        # Model-vs-Kalshi check on the newest settled weeks (uses cached prices; downloads only new markets).
        try:
            run([str(PYTHON), "market_backtest.py", "--daily", "tsa_daily.csv"])
        except subprocess.CalledProcessError as exc:
            append_log("warning", f"market_backtest.py failed with exit code {exc.returncode}")

        append_log("success")
        print("TSA data, backtest, and forecast refreshed successfully.")
        return 0
    except subprocess.CalledProcessError as exc:
        detail = f"Command failed with exit code {exc.returncode}: {exc.cmd}"
        append_log("error", detail)
        print(detail, file=sys.stderr)
        return exc.returncode or 1
    except Exception as exc:
        append_log("error", repr(exc))
        print(repr(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
