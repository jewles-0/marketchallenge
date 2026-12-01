#!/usr/bin/env python3
"""Evaluate a binary prediction-market position and expected profit."""

import argparse


def evaluate(side: str, probability: float, entry_cents: float, stake: float) -> dict:
    if side not in {"YES", "NO"}:
        raise ValueError("side must be YES or NO")
    if not 0 <= probability <= 1:
        raise ValueError("probability must be between 0 and 1")
    if not 0 < entry_cents < 100:
        raise ValueError("entry_cents must be greater than 0 and less than 100")
    if stake < 0:
        raise ValueError("stake must be non-negative")

    if side == "YES":
        price = entry_cents / 100
        win_probability = probability
    else:
        price = 1 - entry_cents / 100
        win_probability = 1 - probability

    contracts = stake / price
    expected_profit = stake * (win_probability / price - 1)
    worst_profit = -stake
    win_profit = contracts - stake

    return {
        "side": side,
        "probability_side_wins": win_probability,
        "effective_entry_price": price,
        "stake": stake,
        "contracts": contracts,
        "win_profit": win_profit,
        "worst_profit": worst_profit,
        "expected_profit": expected_profit,
        "edge": win_probability - price,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("YES", "NO"), required=True)
    parser.add_argument("--probability", type=float, required=True, help="Probability that the YES side wins")
    parser.add_argument("--entry-cents", type=float, required=True)
    parser.add_argument("--stake", type=float, required=True)
    args = parser.parse_args()

    try:
        result = evaluate(args.side, args.probability, args.entry_cents, args.stake)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Side: {result['side']}")
    print(f"Probability side wins: {result['probability_side_wins']:.2%}")
    print(f"Effective entry price: {result['effective_entry_price']:.4f}")
    print(f"Stake: ${result['stake']:,.2f}")
    print(f"Contracts: {result['contracts']:,.4f}")
    print(f"Profit if contract side wins: ${result['win_profit']:,.2f}")
    print(f"Profit if contract side loses: ${result['worst_profit']:,.2f}")
    print(f"Expected profit: ${result['expected_profit']:,.2f}")
    print(f"Probability minus price: {result['edge']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
