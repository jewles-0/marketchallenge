#!/usr/bin/env python3
"""Create and summarize timestamped Kalshi market-observation records."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

MARKET_FIELDS = [
    "timestamp_et",
    "contract_type",
    "contract_ticker",
    "contract_link",
    "resolution_question",
    "target_date",
    "side",
    "yes_entry_cents",
    "no_entry_cents",
    "model_probability_yes",
    "stake_dollars",
    "source_snapshot",
    "notes",
]


def ensure_market_log(path: Path) -> None:
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8"):
            pass


def append_observation(path: Path, values: dict) -> None:
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MARKET_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(values)


def summarize(path: Path) -> None:
    if not path.exists():
        print(f"Market log not found: {path}")
        return

    import pandas as pd
    frame = pd.read_csv(path)
    if frame.empty:
        print("Market log is empty.")
        return

    frame["timestamp_et"] = pd.to_datetime(frame["timestamp_et"])
    yes = frame["side"].str.upper().eq("YES")
    frame["effective_price"] = frame["yes_entry_cents"] / 100
    frame.loc[~yes, "effective_price"] = frame.loc[~yes, "no_entry_cents"] / 100

    frame["side_probability"] = frame["model_probability_yes"]
    frame.loc[~yes, "side_probability"] = 1 - frame.loc[~yes, "model_probability_yes"]
    frame["edge"] = frame["side_probability"] - frame["effective_price"]
    frame["expected_profit"] = frame["stake_dollars"] * (frame["side_probability"] / frame["effective_price"] - 1)

    columns = [
        "timestamp_et", "contract_ticker", "target_date", "side",
        "effective_price", "side_probability", "edge", "stake_dollars",
        "expected_profit",
    ]
    print(frame[columns].to_string(index=False))
    print(f"\nObserved contracts: {len(frame)}")
    print(f"Total planned stake: ${frame['stake_dollars'].sum():,.2f}")
    print(f"Positive-edge observations: {(frame['edge'] > 0).sum()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("market_context.csv"))
    parser.add_argument("--add", action="store_true")
    parser.add_argument("--contract-type")
    parser.add_argument("--ticker")
    parser.add_argument("--link", default="")
    parser.add_argument("--resolution", default="")
    parser.add_argument("--target-date", default="")
    parser.add_argument("--side", choices=("YES", "NO"))
    parser.add_argument("--yes-cents", type=float)
    parser.add_argument("--no-cents", type=float)
    parser.add_argument("--model-probability-yes", type=float)
    parser.add_argument("--stake", type=float, default=0.0)
    parser.add_argument("--screenshot", default="")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    if args.add:
        required = (
            args.contract_type, args.ticker, args.resolution,
            args.target_date, args.side, args.yes_cents,
            args.no_cents, args.model_probability_yes,
        )
        if any(value is None or value == "" for value in required):
            parser.error("--add requires contract type, ticker, resolution, target date, side, both prices, and probability")

        now = datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")
        append_observation(args.log, {
            "timestamp_et": now,
            "contract_type": args.contract_type,
            "contract_ticker": args.ticker,
            "contract_link": args.link,
            "resolution_question": args.resolution,
            "target_date": args.target_date,
            "side": args.side,
            "yes_entry_cents": args.yes_cents,
            "no_entry_cents": args.no_cents,
            "model_probability_yes": args.model_probability_yes,
            "stake_dollars": args.stake,
            "source_snapshot": args.screenshot,
            "notes": args.notes,
        })

    summarize(args.log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
