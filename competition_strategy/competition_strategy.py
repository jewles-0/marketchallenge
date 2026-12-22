"""Decision support for the ORCA 2500 virtual TSA competition."""
import argparse
import csv
import itertools
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
STRESSES = (0.02, 0.05, 0.10)
TOL = 1e-9
PRICE_FIELDS = (
    "ticker,event_id,target_date,threshold,strike_type,eligible,quote_at,open_at,"
    "close_at,expected_settle_at,yes_bid,yes_ask,no_ask,yes_entry,no_entry,"
    "model_yes,model_at"
).split(",")
FIXED_FIELDS = (
    "ticker,event_id,target_date,threshold,strike_type,side,forecast_yes,entry_price,stake,outcome_yes"
).split(",")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0])
    with Path(path).open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: round(value, 10) if isinstance(value, float) else value
                          for key, value in row.items()} for row in rows)


def number(value, label, low=0, high=math.inf):
    n = float(value)
    if not math.isfinite(n) or not low <= n <= high:
        raise ValueError(f"{label} must be in [{low}, {high}]")
    return n


def probability(value):
    return number(value, "probability", 0, 1)


def moment(value):
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError(f"Include a timezone offset in {value}")
    return timestamp.astimezone(ET)


def option(row, key, parser=probability):
    value = row.get(key, "")
    return parser(value) if value else None


def win_prob(yes, side):
    return yes if side == "YES" else 1 - yes


def quantity(stake, price, integer):
    if integer:
        return int(Decimal(str(stake)) // Decimal(str(price)))
    return stake / price


def pnl(stake, price, wins, integer=False):
    return quantity(stake, price, integer) * (wins - price)


def incremental_return(price, wins):
    return wins / price - 1


def quantile(values, alpha):
    values = sorted(values)
    i = (len(values) - 1) * alpha
    lo = int(i)
    hi = math.ceil(i)
    return values[lo] + (i - lo) * (values[hi] - values[lo])


@dataclass(frozen=True)
class Candidate:
    ticker: str
    event_id: str
    target: date
    threshold: float
    strike_type: str
    side: str
    market: float
    model: object
    forecast: float
    valuation: float
    price: float
    quote_at: object
    close: object
    settlement: object
    outcome: object = None
    fixed_stake: object = None

    @property
    def brier(self):
        if self.outcome is None:
            return self.forecast * (1 - self.forecast)
        return (self.forecast - self.outcome) ** 2

    @property
    def brier_if_valuation_correct(self):
        if self.outcome is not None:
            return self.brier
        return self.valuation * (1 - self.valuation) + (self.forecast - self.valuation) ** 2

    @property
    def valuation_side(self):
        return win_prob(self.valuation, self.side)

    def roi(self, stress=0):
        return incremental_return(self.price, max(0, self.valuation_side - stress))


def nested_issues(rows, attr):
    grouped = defaultdict(dict)
    for c in rows:
        value = getattr(c, attr)
        if value is not None:
            grouped[(c.event_id, c.strike_type)][c.threshold] = value
    issues = []
    for (event, _), thresholds in grouped.items():
        probabilities = [q for _, q in sorted(thresholds.items())]
        if any(a < b - TOL for a, b in zip(probabilities, probabilities[1:])):
            issues.append(event)
    return issues


def from_quotes(args, now):
    result, rejected = [], []
    entry_cutoff, settlement_cutoff = moment(args.entry_by), moment(args.settle_by)
    known = {}
    if args.weekly_forecasts:
        export_at = moment(args.weekly_as_of)
        if export_at > now:
            raise ValueError("Weekly export cutoff is after --as-of.")
        for row in read_csv(args.weekly_forecasts):
            known[(date.fromisoformat(row["week_ending"]), float(row["threshold"]))] = (
                probability(row["p_above"]), export_at
            )
    seen = set()
    for row in read_csv(args.prices):
        ticker = row.get("ticker", "").strip().upper()
        if not ticker:
            continue
        if ticker in seen:
            raise ValueError(f"Duplicate quote rows for {ticker}")
        seen.add(ticker)
        try:
            if row["eligible"].strip().lower() not in {"yes", "true", "1"}:
                raise ValueError("eligibility unchecked")
            target = date.fromisoformat(row["target_date"])
            event = row["event_id"].strip().upper()
            strike = row["strike_type"].strip()
            expected_event = ticker.rsplit("-", 1)[0]
            if event != expected_event or strike != {"KXTSAD": "greater_or_equal", "KXTSAW": "greater"}.get(event.split("-")[0]):
                raise ValueError("event ID or settlement operator disagrees with TSA series")
            encoded_date = datetime.strptime(event.split("-")[1], "%y%b%d").date()
            if encoded_date != target:
                raise ValueError("target date disagrees with ticker")
            threshold = number(row["threshold"], "threshold", 1)
            suffix = ticker.rsplit("-", 1)[1]
            encoded_threshold = float(suffix[1:]) * (1_000_000 if event.startswith("KXTSAW-") else 1)
            if abs(encoded_threshold - threshold) > 0.001:
                raise ValueError("threshold disagrees with ticker")
            quote_at, opens, close, settle = (moment(row[k]) for k in (
                "quote_at", "open_at", "close_at", "expected_settle_at"))
            if not opens <= quote_at <= now < min(close, entry_cutoff) or not close <= settle <= settlement_cutoff:
                raise ValueError("quote, open, close, or expected settlement outside eligible window")
            if now - quote_at > timedelta(minutes=args.quote_age):
                raise ValueError("quote older than snapshot limit")
            bid, ask = probability(row["yes_bid"]), probability(row["yes_ask"])
            if not 0 <= bid < ask <= 1 or (bid == 0 and ask == 1):
                raise ValueError("missing informative two-sided YES quote")
            market = (bid + ask) / 2
            model = option(row, "model_yes")
            model_at = option(row, "model_at", moment)
            if model is None and strike == "greater":
                model, model_at = known.get((target, threshold), (None, None))
            if model is not None and (model_at is None or model_at > quote_at
                                      or now - model_at > timedelta(hours=args.model_age)):
                raise ValueError("model cutoff missing, stale, or after quote")
            q = market if model is None else (1 - args.market_weight) * model + args.market_weight * market
            v = market if model is None else (1 - args.trade_model_weight) * market + args.trade_model_weight * model
            no_ask = option(row, "no_ask")
            prices = {"YES": ask, "NO": round(1 - bid, 10) if no_ask is None else no_ask}
            valid_sides = []
            for side in prices:
                if args.entry_price == "manual":
                    prices[side] = option(row, side.lower() + "_entry")
                if prices[side] is not None and 0 < prices[side] < 1 and prices[side] + args.cost_per_contract <= 1:
                    valid_sides.append(side)
            if not valid_sides:
                raise ValueError("no usable side at the configured price convention")
            for side in valid_sides:
                price = round(prices[side] + args.cost_per_contract, 10)
                result.append(Candidate(ticker, event, target, threshold, strike, side, market,
                                        model, q, v, price, quote_at, close, settle))
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            rejected.append({"ticker": ticker, "reason": str(exc)})
    invalid = set(nested_issues(result, "model"))
    if invalid:
        rejected.extend({"ticker": event, "reason": "model YES probabilities violate nested ordering"}
                        for event in sorted(invalid))
        result = [c for c in result if c.event_id not in invalid]
    return result, rejected


def load_fixed(path, args):
    result = []
    if not path:
        raise ValueError("Pass --fixed or confirm that all slots are open with --no-fixed.")
    for row in read_csv(path):
        if not row["ticker"]:
            continue
        side = row["side"].upper()
        event, ticker = row["event_id"].upper(), row["ticker"].upper()
        if side not in {"YES", "NO"} or event != ticker.rsplit("-", 1)[0]:
            raise ValueError(f"Invalid fixed event or side for {ticker}")
        if event.split("-")[0] not in {"KXTSAD", "KXTSAW"}:
            raise ValueError(f"{ticker}: fixed positions must be in the TSA domain")
        q = probability(row["forecast_yes"])
        outcome = option(row, "outcome_yes")
        if outcome is not None and outcome not in {0, 1}:
            raise ValueError(f"{ticker}: outcome_yes must be 0 or 1")
        price = probability(row["entry_price"])
        if price <= 0:
            raise ValueError(f"{ticker}: entry_price must be positive")
        stake = number(row["stake"], "fixed stake", 0, args.max_stake)
        if args.integer and quantity(stake, price, True) == 0:
            raise ValueError(f"{ticker}: fixed stake buys zero contracts")
        result.append(Candidate(ticker, event, date.fromisoformat(row["target_date"]),
                                number(row["threshold"], "threshold", 1), row["strike_type"],
                                side, None, None, q, q, price, None, None, None, outcome, stake))
    return result


def event_key(c, distinct):
    return c.event_id if distinct else c.ticker


def brier_key(c, stress):
    return (c.brier, c.brier_if_valuation_correct, -c.roi(stress),
            -win_prob(c.forecast, c.side), c.ticker, c.side)


def profit_key(c, stress):
    return (-c.roi(stress), c.brier_if_valuation_correct, c.brier, c.ticker, c.side)


def cash_floor(c, args):
    return max(args.min_stake, c.price if args.integer else 0)


def allocate(selection, budget, args):
    stakes = {c: cash_floor(c, args) for c in selection}
    if sum(stakes.values()) > budget + TOL or any(s > args.max_stake for s in stakes.values()):
        return []
    cash = budget - sum(stakes.values())
    for c in sorted(selection, key=lambda row: profit_key(row, args.stress)):
        if c.roi(args.stress) <= 0 or cash <= TOL:
            break
        extra = max(0, min(cash, args.max_stake - stakes[c]))
        if args.integer:
            cap = stakes[c] + extra
            max_qty = quantity(round(cap, 10), c.price, True)
            used = round(max_qty * c.price, 10)
            extra = max(0, used - stakes[c])
        stakes[c] += extra
        cash -= extra
    return list(stakes.items())


def portfolio_metrics(positions, slots, integer, stress):
    brier_total = profit = robust = budget = 0
    for c, stake in positions:
        brier_total += c.brier
        realized = win_prob(c.outcome, c.side) if c.outcome is not None else None
        win = c.valuation_side if realized is None else realized
        profit += pnl(stake, c.price, win, integer)
        robust += pnl(stake, c.price, max(0, win - stress) if realized is None else win, integer)
        budget += stake
    empty = slots - len(positions)
    return (brier_total + 0.25 * empty) / slots, profit, robust, budget


def overlaps(positions):
    pairs = []
    for (a, _), (b, _) in itertools.combinations(positions, 2):
        if a.event_id == b.event_id:
            pairs.append(f"{a.ticker}/{b.ticker}:nested")
        elif a.event_id.startswith("KXTSAW") != b.event_id.startswith("KXTSAW"):
            weekly, daily = (a, b) if a.event_id.startswith("KXTSAW") else (b, a)
            if weekly.target - timedelta(days=6) <= daily.target <= weekly.target:
                pairs.append(f"{weekly.ticker}/{daily.ticker}:daily-in-week")
    return "|".join(pairs)


def select_portfolios(candidates, fixed, slots, args):
    groups = defaultdict(list)
    for c in candidates:
        if cash_floor(c, args) <= args.max_stake:
            groups[event_key(c, args.distinct)].append(c)
    if slots > len(groups):
        print(f"Only {len(groups)} eligible open event(s) for {slots} remaining slots.")
    budget = args.bankroll - sum(c.fixed_stake for c in fixed)
    fixed = [(c, c.fixed_stake) for c in fixed]
    if not slots:
        return [("fixed_only", fixed, portfolio_metrics(fixed, args.total_slots, args.integer, args.stress))]
    if not groups:
        return []
    brier = lambda c: brier_key(c, args.stress)
    profit = lambda c: profit_key(c, args.stress)
    keys_b = sorted(groups, key=lambda k: brier(min(groups[k], key=brier)))
    keys_p = sorted(groups, key=lambda k: profit(min(groups[k], key=profit)))
    keys = list(dict.fromkeys(keys_b[:max(slots, 6)] + keys_p[:max(slots, 6)]))
    pools = [list(dict.fromkeys((min(groups[k], key=brier), min(groups[k], key=profit)))) for k in keys]
    portfolios = []
    for size in range(min(slots, len(pools)), 0, -1):
        for subset in itertools.combinations(pools, size):
            for selection in itertools.product(*subset):
                allocated = allocate(selection, budget, args)
                if allocated:
                    positions = fixed + allocated
                    scores = portfolio_metrics(positions, args.total_slots, args.integer, args.stress)
                    shared = overlaps(positions)
                    portfolios.append((positions, scores, shared.count("|") + 1 if shared else 0))
        if portfolios:
            break
    if not portfolios:
        return []
    first = min(portfolios, key=lambda x: (x[1][0], -x[1][2], x[2]))
    second = min(portfolios, key=lambda x: (-x[1][2], x[1][0], x[2]))
    balanced = first
    if any(c.roi(args.stress) > 0 for c in candidates):
        balanced = min((p for p in portfolios if p[1][0] <= first[1][0] + args.brier_tolerance),
                       key=lambda x: (-x[1][2], x[1][0], x[2]))
    output = [(name, entry[0], entry[1]) for name, entry in
              (("brier_first", first), ("profit_first", second), ("balanced", balanced))]
    best_profit = -math.inf
    for index, (positions, scores, _) in enumerate(sorted(portfolios, key=lambda x: (x[1][0], -x[1][1], x[2]))):
        if scores[1] > best_profit + TOL:
            best_profit = scores[1]
            output.append((f"frontier_{index+1}", positions, scores))
    return output


def live(args):
    now = moment(args.as_of)
    if args.weekly_forecasts and not args.weekly_as_of:
        raise ValueError("Supply the verified --weekly-as-of cutoff for that forecast export.")
    fixed = [] if args.no_fixed else load_fixed(args.fixed, args)
    occupied = {event_key(c, args.distinct) for c in fixed}
    if len(occupied) != len(fixed) or sum(c.fixed_stake for c in fixed) > args.bankroll + TOL:
        raise ValueError("Fixed positions exceed bankroll or repeat a restricted event")
    slots = args.total_slots - len(fixed)
    if slots < 0 or (args.remaining_slots is not None and args.remaining_slots != slots):
        raise ValueError("Remaining slots must match total slots less the number of fixed positions")
    candidates, rejected = from_quotes(args, now)
    candidates = [c for c in candidates if event_key(c, args.distinct) not in occupied
                  and cash_floor(c, args) <= args.max_stake]
    inversions = set(nested_issues(candidates, "market"))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "excluded_candidates.csv", rejected, ["ticker", "reason"])
    if not candidates and (slots or not fixed):
        print("No eligible timestamped candidates. See the exclusions file.")
        return
    brier = lambda c: brier_key(c, args.stress)
    profit = lambda c: profit_key(c, args.stress)
    cutoff = min((c.brier for c in candidates), default=0) + args.brier_tolerance
    balanced = lambda c: (c.brier > cutoff, *profit(c))
    ranks = [{c: i for i, c in enumerate(sorted(candidates, key=key), 1)}
             for key in (brier, profit, balanced)]
    portfolios = select_portfolios(candidates, fixed, slots, args)
    stakes = {c: stake for name, positions, _ in portfolios if name == "balanced" for c, stake in positions}
    if candidates:
        rows = []
        for c in sorted(candidates, key=balanced):
            stake = stakes.get(c, 0)
            row = {
                "ticker": c.ticker, "event_id": c.event_id, "target_date": c.target,
                "threshold": c.threshold, "strike_type": c.strike_type, "side": c.side,
                "brier_rank": ranks[0][c], "profit_rank": ranks[1][c], "balanced_rank": ranks[2][c],
                "model_yes": c.model, "market_yes": c.market, "forecast_yes": c.forecast,
                "report_probability_for_side": win_prob(c.forecast, c.side),
                "valuation_yes": c.valuation, "entry_cost": c.price, "expected_brier": c.brier,
                "expected_brier_if_valuation_correct": c.brier_if_valuation_correct,
                "expected_roi_fractional": c.roi(), "balanced_stake": stake,
                "expected_pnl_at_stake": pnl(stake, c.price, c.valuation_side, args.integer),
                "dependence_week": c.target + timedelta(days=(6 - c.target.weekday())),
                "midpoint_nesting_flag": c.event_id in inversions, "quote_at_et": c.quote_at.isoformat(),
                "entry_deadline_et": min(c.close, moment(args.entry_by)).isoformat(),
                "expected_settle_at_et": c.settlement.isoformat()
            }
            for stress in STRESSES:
                row[f"roi_minus_{int(stress*100)}pp"] = c.roi(stress)
            rows.append(row)
        write_csv(args.out / "candidate_rankings.csv", rows)
    if portfolios:
        rows = []
        for name, positions, (brier_score, profit_total, robust, committed) in portfolios:
            shared = overlaps(positions)
            empty = args.total_slots - len(positions)
            for c, stake in positions:
                rows.append({
                    "portfolio": name, "ticker": c.ticker, "event_id": c.event_id, "side": c.side,
                    "fixed": c.fixed_stake is not None, "user_entered_outcome_yes": c.outcome,
                    "forecast_yes": c.forecast, "report_probability_for_side": win_prob(c.forecast, c.side),
                    "entry_cost": c.price, "allocated_stake": stake,
                    "contracts": quantity(stake, c.price, args.integer),
                    "unused_cash_before_settlement": args.bankroll - sum(
                        quantity(s, p.price, args.integer) * p.price for p, s in positions),
                    "portfolio_expected_brier_including_fixed_and_empty": brier_score,
                    "portfolio_expected_profit": profit_total, "portfolio_stressed_profit": robust,
                    "portfolio_expected_final_bankroll": args.bankroll + profit_total,
                    "portfolio_committed_budget": committed, "empty_slots": empty, "overlap": shared
                })
        write_csv(args.out / "portfolio_alternatives.csv", rows)
    print(f"Ranked {len(candidates)} sides, {len(fixed)} fixed, {slots} remaining, {len(rejected)} exclusions.")


def historical_candidates(history_file, quotes_file):
    history = {}
    for m in read_csv(history_file):
        if (m["series"] == "KXTSAW" and m["strike_type"] == "greater"
                and m["result"] in {"yes", "no"} and m["close_time"] and m["threshold"]):
            ending = date.fromisoformat(m["target_date"])
            if ending.weekday() == 6:
                history[m["ticker"]] = (ending, m)
    weeks = defaultdict(list)
    for q in read_csv(quotes_file):
        if q["ticker"] not in history or q["entry_hour"] != "12" or q["entry_day"] not in {"0", "3"}:
            continue
        ending, m = history[q["ticker"]]
        bid, ask = option(q, "yes_bid"), option(q, "yes_ask")
        if bid is None or ask is None or not (0 < bid < ask < 1 and ask - bid <= 0.10 + TOL):
            continue
        entry_day = int(q["entry_day"])
        cutoff = datetime.combine(ending - timedelta(days=6-entry_day), time(12), ET)
        close = moment(m["close_time"])
        if cutoff >= close:
            continue
        mid = (bid + ask) / 2
        side = "YES" if mid >= 0.5 else "NO"
        price = ask if side == "YES" else round(1 - bid, 10)
        weeks[(ending, entry_day)].append(Candidate(
            q["ticker"], m["event_ticker"], ending, float(m["threshold"]), "greater",
            side, mid, None, mid, mid, price, cutoff, close, None, int(m["result"] == "yes")))
    return weeks


def history_summary(name, panel, records, args, candidate_count, windows):
    brier = [r["brier"] for r in records]
    balances = [r["final_bankroll"] for r in records]
    profit = [x - args.bankroll for x in balances]
    avg = statistics.mean
    mid = statistics.median
    selected = sum(r["filled_slots"] for r in records)
    high_conf = sum(r["high_confidence_slots"] for r in records)
    return dict(
        panel=panel, strategy=name, nonoverlapping_window_count=len(records),
        excluded_calendar_windows=windows-len(records),
        total_calendar_windows=windows, eligible_contract_cutoff_quotes=candidate_count,
        selected_positions=selected, empty_slots=args.total_slots*len(records)-selected,
        mean_brier=avg(brier), median_brier=mid(brier), mean_final_bankroll=avg(balances),
        median_final_bankroll=mid(balances), mean_profit=avg(profit), median_profit=mid(profit),
        positive_profit_rate=avg(p > TOL for p in profit),
        final_bankroll_p05=quantile(balances, 0.05), final_bankroll_p95=quantile(balances, 0.95),
        all_slots_modal_correct_rate=avg(r["all_modal_correct"] for r in records),
        brier_at_most_0_01_and_profit_positive_rate=avg(
            r["brier"] <= 0.01 and p > TOL for r,p in zip(records, profit)),
        high_confidence_slots=high_conf,
        high_confidence_wrong=sum(r["high_confidence_wrong"] for r in records)
    )


def historical(args):
    data = historical_candidates(args.history, args.quotes)
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if start.weekday() != 6 or end.weekday() != 6 or end < start:
        raise ValueError("Historical bounds must be ordered Sundays.")
    sundays = [start + timedelta(weeks=i) for i in range((end - start).days // 7 + 1)]
    leading = len(sundays) % args.total_slots
    windows = [sundays[i:i + args.total_slots]
               for i in range(leading, len(sundays), args.total_slots)]
    if not windows or args.min_stake * args.total_slots > args.bankroll:
        raise ValueError("Insufficient history or bankroll for one full window")
    print(f"{len(windows)} calendar blocks, {leading} leading week(s) excluded.")
    conditional = {
        "Brier Monday minimum": (0, args.min_stake),
        "Brier Thursday minimum": (3, args.min_stake),
        "Trigger Monday >=97.5%, else Thursday minimum": ("trigger", args.min_stake),
        "Brier Thursday equal": (3, min(args.max_stake, args.bankroll/args.total_slots)),
        "Brier Thursday max": (3, args.max_stake),
        "Positive robust edge only + unfilled penalty": ("cash", 0),
    }
    if args.max_stake * args.total_slots >= args.bankroll:
        conditional.pop("Brier Thursday max")
    details, summaries = [], []
    for panel in ("calendar_all", "both_days_complete"):
        per = defaultdict(list)
        for dates in windows:
            if panel == "both_days_complete" and any(not data[(d, day)] for d in dates for day in (0, 3)):
                continue
            for label, (policy, stake) in conditional.items():
                selections = []
                for ending in dates:
                    if policy == "cash":
                        continue
                    day = 0 if policy == "trigger" else policy
                    pool = data[(ending, day)]
                    best = max(pool, key=lambda c: (win_prob(c.forecast, c.side), -c.price, c.ticker), default=None)
                    if policy == "trigger" and (best is None or win_prob(best.forecast, best.side) < 0.975):
                        best = max(data[(ending, 3)], key=lambda c: (
                            win_prob(c.forecast, c.side), -c.price, c.ticker), default=None)
                    if best is not None:
                        selections.append((best, stake))
                bs, profit, _, _ = portfolio_metrics(selections, args.total_slots, False, args.stress)
                high = [c for c, _ in selections if win_prob(c.forecast, c.side) >= 0.95]
                correct = sum(win_prob(c.outcome, c.side) for c, _ in selections)
                record = dict(
                    panel=panel, window_first_week_ending=dates[0], window_last_week_ending=dates[-1],
                    strategy=label, brier=bs, final_bankroll=args.bankroll + profit, filled_slots=len(selections),
                    all_modal_correct=int(correct == args.total_slots),
                    high_confidence_slots=len(high), high_confidence_wrong=sum(1-win_prob(c.outcome, c.side) for c in high),
                    tickers="|".join(c.ticker for c, _ in selections),
                    entry_cutoffs_et="|".join(c.quote_at.isoformat() for c, _ in selections)
                )
                details.append(record)
                per[label].append(record)
        if per:
            keys = {r["window_first_week_ending"] for r in next(iter(per.values()))}
            sample_count = sum(len(data[(d, day)]) for dates in windows if dates[0] in keys
                               for d in dates for day in (0, 3))
            summaries.extend(history_summary(label, panel, values, args, sample_count, len(windows))
                             for label, values in per.items())
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "historical_strategy_results.csv", summaries)
    write_csv(args.out / "historical_windows.csv", details)


def self_check():
    assert abs(pnl(200, 0.8, 1) - 50) < TOL
    assert pnl(200, 0.8, 0) == -200
    assert abs(pnl(10, 0.30, 1, True) - 23.1) < TOL
    assert abs(pnl(10, 0.30, 0, True) + 9.9) < TOL
    assert quantity(200, 0.80, True) == 250
    assert abs((0.15 - 0) ** 2 - (0.85 - 1) ** 2) < TOL
    from dataclasses import replace
    seed = Candidate("T", "E", date(2026, 12, 13), 2_000_000, "greater",
                     "YES", .95, .97, .95, .97, .8, None, None, None)
    raised = replace(seed, threshold=2_100_000, model=.99, ticker="T2")
    assert nested_issues([seed, raised], "model") == ["E"]
    assert not nested_issues([seed, replace(raised, model=.96)], "model")
    config = argparse.Namespace(min_stake=1, max_stake=200, stress=.05, integer=False)
    assert allocate([seed], 0, config) == []
    stakes = allocate([seed, raised], 210, config)
    assert abs(sum(v for _, v in stakes) - 210) < TOL and all(1 <= v <= 200 for _, v in stakes)
    try:
        probability(1.01)
    except ValueError:
        print("Probability, nesting, allocation, Brier, and payout checks passed.")
    else:
        raise AssertionError("accepted invalid probability")


def main():
    root = argparse.ArgumentParser(description=__doc__)
    modes = root.add_subparsers(dest="command", required=True)
    live_parser = modes.add_parser("rank")
    history_parser = modes.add_parser("history")
    modes.add_parser("check")
    for parser in (live_parser, history_parser):
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--bankroll", type=float, default=1000)
        parser.add_argument("--min-stake", type=float, required=True)
        parser.add_argument("--max-stake", type=float, default=200)
        parser.add_argument("--total-slots", type=int, default=5)
        parser.add_argument("--stress", type=probability, default=.05)
    live_parser.add_argument("--prices", required=True)
    positions = live_parser.add_mutually_exclusive_group(required=True)
    positions.add_argument("--fixed")
    positions.add_argument("--no-fixed", action="store_true")
    live_parser.add_argument("--remaining-slots", type=int)
    live_parser.add_argument("--as-of", required=True)
    live_parser.add_argument("--entry-by", default="2026-12-21T23:59:00-05:00")
    live_parser.add_argument("--settle-by", default="2026-12-21T23:59:00-05:00")
    live_parser.add_argument("--weekly-forecasts")
    live_parser.add_argument("--weekly-as-of")
    live_parser.add_argument("--market-weight", type=probability, default=1.0)
    live_parser.add_argument("--trade-model-weight", type=probability, default=0.0)
    live_parser.add_argument("--brier-tolerance", type=probability, default=.01)
    live_parser.add_argument("--quote-age", type=float, default=60)
    live_parser.add_argument("--model-age", type=float, default=48)
    live_parser.add_argument("--entry-price", choices=("ask", "manual"), default="ask")
    live_parser.add_argument("--cost-per-contract", type=probability, default=0.0)
    live_parser.add_argument("--integer", action="store_true")
    live_parser.add_argument("--allow-same-event", dest="distinct", action="store_false")
    history_parser.add_argument("--history", required=True)
    history_parser.add_argument("--quotes", required=True)
    history_parser.add_argument("--start", default="2026-01-04")
    history_parser.add_argument("--end", default="2026-12-06")
    args = root.parse_args()
    try:
        if args.command == "check":
            self_check()
            return
        number(args.min_stake, "minimum stake", 0, args.max_stake)
        number(args.max_stake, "maximum stake", args.min_stake, args.bankroll)
        number(args.bankroll, "bankroll", args.max_stake)
        if not 1 <= args.total_slots <= 5:
            raise ValueError("Total slots must be from 1 to 5.")
        if args.command == "rank":
            if args.min_stake <= 0:
                raise ValueError("Use a positive minimum stake to count a new entry.")
            number(args.quote_age, "quote age", 0)
            number(args.model_age, "model age", 0)
            live(args)
        else:
            historical(args)
    except (ValueError, OSError, KeyError) as exc:
        root.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
