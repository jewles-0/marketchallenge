#!/usr/bin/env python3
"""Analyze nested weekly TSA strikes using two repository CSV snapshots."""
import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from zoneinfo import ZoneInfo

DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
BINS = ("0–2¢", ">2–5¢", ">5–10¢", ">10¢")
METRICS = ("midpoint", "bid_ask", "after_fee", "after_fee_1c", "after_fee_2c")
NY = ZoneInfo("America/New_York")
EPS = 1e-9


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(quote):
    if quote is None:
        return "uncached", None, None
    if not quote["yes_bid"] or not quote["yes_ask"]:
        return "missing_side", None, None
    try:
        bid, ask = float(quote["yes_bid"]), float(quote["yes_ask"])
    except ValueError:
        return "invalid", None, None
    if not (0 <= bid <= 1 and 0 <= ask <= 1):
        return "invalid", None, None
    if bid > ask + EPS:
        return "crossed", bid, ask
    if bid == 0 and ask == 1:
        return "full_boundary", bid, ask
    if bid == ask and bid in (0, 1):
        return "locked_boundary", bid, ask
    if bid == 0 or ask == 1:
        return "one_boundary", bid, ask
    return "interior", bid, ask


def fee(price):
    return math.ceil(7 * price * (1 - price) - EPS) / 100


def pair_metrics(low_bid, low_ask, high_bid, high_ask):
    inversion = (high_bid + high_ask - low_bid - low_ask) / 2
    gap = high_bid - low_ask
    after_fee = gap - fee(low_ask) - fee(1 - high_bid)
    return dict(
        midpoint=max(0, inversion), bid_ask=max(0, gap),
        after_fee=after_fee, after_fee_1c=after_fee - .02,
        after_fee_2c=after_fee - .04,
    )


def build_panel(history, quotes):
    audit = []

    def record(scope, metric, value, day="all"):
        audit.append(dict(scope=scope, day=day, metric=metric, value=value))

    def source_audit(data, scope, key):
        keys = Counter(key(row) for row in data)
        record(scope, "rows", len(data))
        record(scope, "unique_tickers", len({row["ticker"] for row in data}))
        record(scope, "duplicate_key_groups", sum(n > 1 for n in keys.values()))
        record(scope, "excess_duplicate_rows", len(data) - len(keys))
        for field in data[0]:
            record(scope, f"missing_{field}", sum(not row[field] for row in data))
        return {item for item, count in keys.items() if count > 1}

    def quote_key(q):
        return q["ticker"], int(q["entry_hour"]), int(q["entry_day"])

    history_duplicates = source_audit(history, "history", lambda h: h["ticker"])
    quote_duplicates = source_audit(quotes, "cache", quote_key)
    index = {row["ticker"]: row for row in history}
    for scope, subset in [("history", history), *[
        (kind, [h for h in history if h["contract_type"] == kind])
        for kind in ("daily", "weekly")
    ], ("cache_linked", [index[t] for t in {q["ticker"] for q in quotes} & index.keys()])]:
        record(scope, "unique_events", len({h["event_ticker"] for h in subset}))
        dates = [h["target_date"] for h in subset if h["target_date"]]
        if dates:
            record(scope, "first_target_date", min(dates))
            record(scope, "last_target_date", max(dates))
        if scope != "history":
            record(scope, "unique_tickers", len({h["ticker"] for h in subset}))
    record("cache", "orphan_rows", sum(q["ticker"] not in index for q in quotes))

    lookup = {quote_key(q): q for q in quotes}
    eligible_markets = defaultdict(list)
    universe = [
        h for h in history
        if h["contract_type"] == "weekly" and h["target_date"][:4] in ("2025", "2026")
    ]
    record("study", "history_rows", len(universe))
    record("study", "events", len({h["event_ticker"] for h in universe}))
    record("study", "first_target_date", min(h["target_date"] for h in universe))
    record("study", "last_target_date", max(h["target_date"] for h in universe))
    record("study", "zero_volume_contracts", sum(float(h["volume"] or "nan") == 0 for h in universe))
    reasons = Counter()
    universe_tickers = {h["ticker"] for h in universe}
    for field in history[0]:
        record("study", f"missing_{field}", sum(not h[field] for h in universe))
    for h in universe:
        if h["ticker"] in history_duplicates:
            reasons["duplicate_ticker"] += 1
            continue
        if (h["series"], h["strike_type"]) != ("KXTSAW", "greater"):
            reasons["incompatible_definition"] += 1
            continue
        if not h["threshold"] or not h["close_time"] or not h["event_ticker"]:
            reasons["missing_contract_metadata"] += 1
            continue
        event = h["event_ticker"], h["target_date"]
        eligible_markets[event].append(h)
    for reason in ("duplicate_ticker", "incompatible_definition", "missing_contract_metadata"):
        record("study", reason, reasons[reason])

    quote_stats = defaultdict(Counter)
    available = defaultdict(set)
    panel = []
    listed_pairs = 0
    tied_events = 0
    multi_events = 0
    quoted_events = defaultdict(set)
    for (event, target), contracts in sorted(eligible_markets.items()):
        contracts.sort(key=lambda h: float(h["threshold"]))
        thresholds = [float(h["threshold"]) for h in contracts]
        if len(set(thresholds)) != len(contracts):
            tied_events += 1
            continue
        listed_pairs += len(contracts) - 1
        multi_events += len(contracts) > 1
        indexed = list(enumerate(contracts))
        for day, weekday in enumerate(DAYS):
            obs_date = date.fromisoformat(target) - timedelta(days=6 - day)
            cutoff = datetime(obs_date.year, obs_date.month, obs_date.day, 12, tzinfo=NY)
            valid = []
            for i, contract in indexed:
                ticker = contract["ticker"]
                key = ticker, 12, day
                quote = lookup.get(key)
                if key in quote_duplicates:
                    status, bid, ask = "duplicate_quote", None, None
                else:
                    status, bid, ask = classify(quote)
                close = datetime.fromisoformat(contract["close_time"].replace("Z", "+00:00"))
                if cutoff >= close:
                    status = "at_or_after_close"
                quote_stats[weekday][status] += 1
                available[status].add(ticker)
                if status in ("interior", "one_boundary"):
                    valid.append((i, ticker, bid, ask, status))
                    if status == "interior":
                        quoted_events[weekday].add(event)
            for low, high in combinations(valid, 2):
                i, tl, bl, al, sl = low
                j, th, bh, ah, sh = high
                adjacent = j == i + 1
                interior = sl == sh == "interior"
                # The boundary sensitivity uses adjacent thresholds only.
                if not (adjacent or interior):
                    continue
                spread = (al - bl + ah - bh) / 2
                spread_bin = next(label for label, edge in zip(BINS, (.02, .05, .10, 1))
                                  if spread <= edge + EPS)
                panel.append(dict(
                    event_ticker=event, target_date=target, entry_day=weekday,
                    entry_hour=12, cutoff_et=cutoff.isoformat(),
                    low_ticker=tl, high_ticker=th,
                    low_threshold=thresholds[i], high_threshold=thresholds[j],
                    low_bid=bl, low_ask=al, high_bid=bh, high_ask=ah,
                    adjacent=int(adjacent), interior=int(interior),
                    spread=spread, spread_bin=spread_bin,
                    **pair_metrics(bl, al, bh, ah),
                ))

    record("study", "duplicate_threshold_events_excluded", tied_events)
    record("study", "multi_threshold_events", multi_events)
    record("study", "adjacent_listed_pairs", listed_pairs)
    record("study", "adjacent_listed_pair_times", listed_pairs * len(DAYS))
    record("study", "noon_cache_rows", sum(
        q["ticker"] in universe_tickers and int(q["entry_hour"]) == 12 for q in quotes
    ))
    states = ("interior", "one_boundary", "full_boundary", "locked_boundary", "uncached",
              "missing_side", "invalid", "crossed", "duplicate_quote", "at_or_after_close")
    total = Counter()
    for weekday, counts in quote_stats.items():
        total.update(counts)
        for status in states:
            record("quote_observations", status, counts[status], weekday)
        record("quote_observations", "events_with_interior_quote", len(quoted_events[weekday]), weekday)
    for status in states:
        record("quote_observations", status, total[status])
        record("distinct_tickers_by_quote_status", status, len(available[status]))
    record("study", "contracts_without_any_interior_quote",
           len(universe_tickers - available["interior"]))
    return audit, panel


def event_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["event_ticker"]].append(row)
    return groups


def summarize(group, category, rows):
    groups = event_groups(rows)
    for metric in METRICS:
        positives = [r[metric] for r in rows if r[metric] > EPS]
        event_rates = [mean(r[metric] > EPS for r in rs) for rs in groups.values()]
        yield dict(
            group=group, category=category, metric=metric,
            pairs=len(rows), events=len(groups), positive_pairs=len(positives),
            positive_events=sum(rate > 0 for rate in event_rates),
            pair_rate=len(positives) / len(rows) if rows else "",
            event_rate=mean(event_rates) if event_rates else "",
            mean_positive_part_cents=100 * sum(positives) / len(rows) if rows else "",
            mean_positive_cents=100 * mean(positives) if positives else "",
            median_positive_cents=100 * median(positives) if positives else "",
            max_positive_cents=100 * max(positives) if positives else "",
        )


def matched(primary, day1, day2):
    def key(row):
        return row["event_ticker"], row["low_ticker"], row["high_ticker"]

    first = {key(r): r for r in primary if r["entry_day"] == day1}
    last = {key(r): r for r in primary if r["entry_day"] == day2}
    keys = sorted(first.keys() & last.keys())
    return [first[k] for k in keys], [last[k] for k in keys]


def bootstrap(label, values, pairs, dates, use_blocks):
    if not values:
        return
    rng = random.Random(2500)
    n = len(values)
    methods = [("event", [[v] for v in values])]
    blocks = [values[i:i+4] for i in range(n-3)
              if (dates[i+3] - dates[i]).days == 21]
    if use_blocks and blocks:
        methods.append(("four_consecutive_weeks", blocks))
    for method, units in methods:
        draws = []
        for _ in range(2000):
            sample = []
            while len(sample) < n:
                sample.extend(rng.choice(units))
            draws.append(mean(sample[:n]))
        draws.sort()
        low, high = draws[49], draws[1949]
        yield dict(
            contrast=label, method=method, pairs=pairs, events=n,
            sampling_units=len(units), replicates=len(draws), seed=2500,
            estimate=mean(values), lower_95=low, upper_95=high,
            degenerate=int(abs(high - low) < EPS),
        )


def inference(primary, monday, sunday):
    for label, left, right, metric in [
        ("midpoint", primary, None, "midpoint"),
        ("bid_ask", primary, None, "bid_ask"),
        ("matched_Mon_minus_Sun", monday, sunday, "midpoint"),
    ]:
        groups = event_groups(left)
        comparison = event_groups(right) if right is not None else {}
        events = sorted(groups, key=lambda e: groups[e][0]["target_date"])
        values = []
        for event in events:
            rate = mean(r[metric] > EPS for r in groups[event])
            if event in comparison:
                rate -= mean(r[metric] > EPS for r in comparison[event])
            values.append(rate)
        dates = [date.fromisoformat(groups[e][0]["target_date"]) for e in events]
        yield from bootstrap(label, values, len(left), dates, use_blocks=right is None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("quotes", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    audit, panel = build_panel(read_csv(args.history), read_csv(args.quotes))
    primary = [r for r in panel if r["interior"] and r["adjacent"]]
    if not primary:
        write_csv(out / "data_quality_summary.csv", audit)
        parser.error("No adjacent pairs of interior two-sided quotes")
    summary = list(summarize("primary", "all", primary))
    for group, field, categories in (
        ("weekday", "entry_day", DAYS), ("spread", "spread_bin", BINS),
        ("year", "target_date", ("2025", "2026")),
    ):
        for category in categories:
            rows = [r for r in primary if r[field].startswith(category)]
            summary.extend(summarize(group, category, rows))
    for category, rows in [
        ("all_interior_pairs", [r for r in panel if r["interior"]]),
        ("adjacent_allow_one_boundary", [r for r in panel if r["adjacent"]]),
    ]:
        summary.extend(summarize("sensitivity", category, rows))
    for day in ("Mon", "Fri"):
        first, last = matched(primary, day, "Sun")
        summary.extend(summarize(f"matched_{day}_Sun", day, first))
        summary.extend(summarize(f"matched_{day}_Sun", "Sun", last))
        if day == "Mon":
            intervals = list(inference(primary, first, last))
    write_csv(out / "data_quality_summary.csv", audit)
    write_csv(out / "threshold_pair_results.csv", panel)
    write_csv(out / "coherence_summary.csv", summary)
    write_csv(out / "bootstrap_summary.csv", intervals)
    make_figures(out, primary, summary)
    print(f"{len(primary):,} primary pair-times across {len(event_groups(primary))} weekly events")


def make_figures(out, primary, summary):
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    colors = ("#147a76", "#c06135", "#53478e")

    def chart(filename, title, subtitle, ymax, ylabel, marks, labels, legend, percent=False):
        width, height = 820, 412
        x0, y0, plot_width, plot_height = 85, 310, 697, 204

        def y(value):
            return y0 - plot_height * value / ymax

        def label(x, ypos, value, size=13, style=""):
            return f'<text x="{x}" y="{ypos}" font-size="{size}" {style}>{value}</text>'

        svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
            f"<title>{title}</title><desc>{subtitle}</desc>",
            '<rect width="100%" height="100%" fill="#fbfaf7"/>',
            '<g font-family="system-ui,sans-serif" fill="#1d2935">',
            label(34, 42, title, 25, 'font-weight="650"'),
            label(34, 69, subtitle, 14),
            label(85, 93, ylabel, 12, 'font-weight="600"'),
        ]
        for i in range(5):
            value = ymax * i / 4
            ypos = y(value)
            tick = f"{value:g}%" if percent else f"{value:g}"
            svg.extend([f'<path d="M{x0},{ypos} h{plot_width}" stroke="#d9dedf"/>',
                        label(x0-10, ypos+4, tick, 12, 'text-anchor="end"')])
        step = plot_width / len(labels)
        for i, (top, bottom) in enumerate(labels):
            center = x0 + step * (i + .5)
            svg.append(label(center, y0+21, top, 13, 'text-anchor="middle"'))
            if bottom:
                svg.append(label(center, y0+40, bottom, 11, 'text-anchor="middle" fill="#4a5963"'))
            for j, values in enumerate(marks):
                value = values[i]
                bar = min(21, step / 4)
                xpos = center + (j - (len(marks) - 1) / 2) * (bar + 3) - bar / 2
                svg.append(f'<rect x="{xpos}" y="{y(value)}" width="{bar}" '
                           f'height="{y0-y(value)}" fill="{colors[j]}"><title>{value:g}</title></rect>')
        for j, caption in enumerate(legend):
            xpos = 85 + 193*j
            svg.append(f'<rect x="{xpos}" y="372" width="13" height="13" fill="{colors[j]}"/>')
            svg.append(label(xpos+20, 383, caption))
        svg.append("</g></svg>")
        (figures / filename).write_text("\n".join(svg), encoding="utf-8")

    weekday_rows = {(r["category"], r["metric"]): r for r in summary if r["group"] == "weekday"}
    day_marks = [[100 * (weekday_rows[d, m]["event_rate"] or 0) for d in DAYS] for m in METRICS[:3]]
    day_max = max(max(series) for series in day_marks)
    day_axis = max(1, math.ceil(day_max * 4) / 4)
    chart(
        "weekday_coherence.svg", "Pricing inconsistencies by weekday",
        "Adjacent strikes with two interior quotes at noon Eastern · 2025–2026",
        day_axis, "Share of pair-times, averaged across weeks", day_marks,
        [(d, f'{weekday_rows[d, "midpoint"]["events"]} weeks') for d in DAYS],
        ("Midpoint inversion", "Survives bid–ask", "Survives assumed fees"), percent=True,
    )
    positive = [r for r in primary if r["midpoint"] > EPS]
    breaks = (0, .01, .02, .05, .10, math.inf)
    if positive:
        groups = [[r for r in positive if lo + EPS < r["midpoint"] <= hi + EPS]
                  for lo, hi in zip(breaks, breaks[1:])]
        magnitudes = [[sum(r[m] > EPS for r in group) for group in groups] for m in METRICS[:3]]
        counts_max = max(4, math.ceil(max(magnitudes[0]) / 4) * 4)
        chart(
            "inversion_magnitude.svg", "Which midpoint inversions survive trading costs?",
            f"{len(positive):,} positive midpoint inversions, grouped by midpoint gap in cents",
            counts_max, "Number of pair-times", magnitudes,
            [(label, "") for label in ("0–1¢", ">1–2¢", ">2–5¢", ">5–10¢", ">10¢")],
            ("Midpoint inversion", "Survives bid–ask", "Survives assumed fees"),
        )


if __name__ == "__main__":
    main()
