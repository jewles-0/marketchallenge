#!/usr/bin/env python3
"""Person 6: daily seasonal baselines, Option A (growth regression) and Option B (contract logistic regression).

Run from the repository root:
    python person6/person6_models.py

Inputs (all already in the repo): features.csv, data/tsa_daily_2026-12-11.csv, kalshi_history.csv,
kalshi_entry_prices.csv.  Outputs go to person6/outputs/.

Daily point forecasts (target = TSA count on one date, forecast made up to 7 days ahead):
  ref364         y_hat = count 364 days earlier                       (simple reference, kept separate)
  prior4         y_hat = mean of the 4 previous same weekdays (t-7 .. t-28)
  growth_median  y_hat = lag_364 * yoy_ratio_28                        (recent-growth adjustment)
  growth_reg     log(y / lag_364) = b*log(yoy_ratio_28) + holiday-shift terms (no intercept)   (Option A)
                 y_hat = lag_364 * exp(fitted log ratio)
All count inputs are dated t-7 or earlier, so every forecast is available 7 days ahead.
growth_reg is fit on the shared train split only (2023-01-02 .. 2024-12-29) for validation and test rows,
then refit on everything through 2026-12-06 for live rows.

Probabilities: P(count >= threshold) = share of (forecast * exp(e)) above the threshold, where e are
log errors of the same model on EARLIER out-of-sample dates (validation onward, dated <= target - 8).
Weekly (KXTSAW): weekly-average forecast at each entry day = published days + daily forecasts for the
rest (shared weekly_from_daily), and P uses weekly-average errors from earlier weeks at the same entry day.

Option B: logistic regression on settled weekly contracts, YES ~ z + z:days_known (+ logit(market) in B2),
z = (forecast - threshold) / sd of earlier weekly errors. Trained on 2025 contracts, scored on 2026.
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Files were uploaded to the repository root, so the script, its inputs and its outputs all live there.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from forecast_tsa import published_through  # noqa: E402
from tsa_features import easter_sunday, last_weekday, nth_weekday, weekly_from_daily  # noqa: E402

OUT = ROOT
MODELS = ["ref364", "prior4", "growth_median", "growth_reg"]
LABELS = {"ref364": "364-day reference", "prior4": "Prior 4 same weekdays",
          "growth_median": "364-day x recent growth", "growth_reg": "Growth regression (Option A)"}
HOLIDAYS = ["new_year", "easter", "memorial_day", "july_4", "labor_day", "thanksgiving", "christmas"]
WINDOW = 3
MIN_DAILY_ERRORS = 60
MIN_WEEKLY_ERRORS = 20
LIVE_REFIT_END = "2026-12-06"


def holiday_dates(year: int) -> dict:
    return {"new_year": date(year, 1, 1), "easter": easter_sunday(year),
            "memorial_day": last_weekday(year, 5, 0), "july_4": date(year, 7, 4),
            "labor_day": nth_weekday(year, 9, 0, 1), "thanksgiving": nth_weekday(year, 11, 3, 4),
            "christmas": date(year, 12, 25)}


ALL_HOLIDAYS = [(n, pd.Timestamp(d)) for y in range(2017, 2029) for n, d in holiday_dates(y).items()]


def holiday_flags(dates: pd.Series) -> pd.DataFrame:
    """near_<h> = within +/-3 days of holiday h; on_<h> = the day itself."""
    out = {}
    for name in HOLIDAYS:
        days = np.array([d for n, d in ALL_HOLIDAYS if n == name], dtype="datetime64[ns]")
        diff = (dates.to_numpy()[:, None] - days[None, :]) / np.timedelta64(1, "D")
        out[f"near_{name}"] = (np.abs(diff) <= WINDOW).any(axis=1).astype(int)
        out[f"on_{name}"] = (diff == 0).any(axis=1).astype(int)
    return pd.DataFrame(out, index=dates.index)


def shift_terms(dates: pd.Series) -> pd.DataFrame:
    """Holiday flag this year minus the flag on the 364-day-aligned date (moving holidays)."""
    now = holiday_flags(dates)
    then = holiday_flags(dates - pd.Timedelta(days=364))
    then.index = now.index
    return (now - then).add_prefix("shift_")


def load():
    daily = pd.read_csv(ROOT / "data" / "tsa_daily_2026-12-11.csv", parse_dates=["date"])
    daily = daily.drop_duplicates("date", keep="last").set_index("date")["count"].astype(float).sort_index()
    feats = pd.read_csv(ROOT / "features.csv", parse_dates=["date"])
    return daily, feats


def design(df: pd.DataFrame) -> pd.DataFrame:
    x = df[["date", "day_of_week", "lag_364", "yoy_ratio_28"]].copy()
    x["log_yoy"] = np.log(x["yoy_ratio_28"])
    x = pd.concat([x, shift_terms(df["date"])], axis=1)
    if "count" in df:
        x["log_ratio"] = np.log(df["count"] / df["lag_364"])
    return x


SHIFT_COLS = [f"shift_{k}_{h}" for h in HOLIDAYS for k in ("near", "on")]


# Candidate specifications; the chosen one (CHOSEN_SPEC) had the lowest validation MAE and RMSE.
# Specs with an intercept learn the 2023 post-COVID catch-up growth as a constant and over-forecast 2025
# by about 50k/day, so the chosen spec has no intercept: growth is zero when recent growth is zero.
SPECS = {
    "with_intercept_weekday": "log_ratio ~ log_yoy + C(day_of_week) + {shifts}",
    "no_intercept": "log_ratio ~ 0 + log_yoy + {shifts}",
    "no_intercept_near_only": "log_ratio ~ 0 + log_yoy + {near}",
}
CHOSEN_SPEC = "no_intercept"


def growth_formula(x: pd.DataFrame, spec: str = CHOSEN_SPEC) -> str:
    used = [c for c in SHIFT_COLS if x[c].abs().sum() > 0]
    return SPECS[spec].format(shifts=" + ".join(used), near=" + ".join(c for c in used if "near" in c))


def fit_growth(train_x: pd.DataFrame, spec: str = CHOSEN_SPEC):
    return smf.ols(growth_formula(train_x, spec), data=train_x).fit()


def spec_selection(feats: pd.DataFrame) -> pd.DataFrame:
    """Validation scores of each growth-regression spec (fit on the train split)."""
    x = design(feats)
    train = feats["split"] == "train"
    val = feats["split"] == "validation"
    rows = []
    for spec in SPECS:
        m = fit_growth(x[train], spec)
        err = feats.loc[val, "count"] - predict_growth(m, x[val])
        rows.append({"spec": spec, "chosen": spec == CHOSEN_SPEC, "log_yoy_coef": m.params["log_yoy"],
                     "val_mae": err.abs().mean(), "val_rmse": np.sqrt((err ** 2).mean()), "val_bias": err.mean()})
    return pd.DataFrame(rows)


def predict_growth(model, x: pd.DataFrame) -> np.ndarray:
    return x["lag_364"].to_numpy() * np.exp(model.predict(x).to_numpy())


def daily_predictions(feats: pd.DataFrame):
    x = design(feats)
    train = feats["split"] == "train"
    model = fit_growth(x[train])
    preds = feats[["date", "split", "count"]].copy()
    preds["ref364"] = feats["lag_364"]
    preds["prior4"] = feats["prior_4_same_weekday_mean"]
    preds["growth_median"] = feats["lag_364"] * feats["yoy_ratio_28"]
    preds["growth_reg"] = predict_growth(model, x)
    # live rows: refit on all data through the refit cutoff
    live_model = fit_growth(x[feats["date"] <= LIVE_REFIT_END])
    live = feats["split"] == "live"
    preds.loc[live, "growth_reg"] = predict_growth(live_model, x[live])
    return preds, model, live_model


def metrics(preds: pd.DataFrame, cols, splits=("validation", "test")) -> pd.DataFrame:
    rows = []
    for split in splits:
        part = preds[preds["split"] == split]
        for col in cols:
            err = part["count"] - part[col]
            rows.append({"model": LABELS.get(col, col), "split": split, "n": int(err.notna().sum()),
                         "mae": err.abs().mean(), "rmse": np.sqrt((err ** 2).mean()), "bias": err.mean(),
                         "mape_pct": (err.abs() / part["count"]).mean() * 100})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ probabilities

def prob_from_errors(point: float, log_errors: np.ndarray, threshold: float, strict: bool) -> float:
    sims = point * np.exp(log_errors)
    p = np.mean(sims > threshold) if strict else np.mean(sims >= threshold)
    return float(np.clip(p, 0.01, 0.99))


def daily_market_scores(preds: pd.DataFrame, kalshi: pd.DataFrame) -> pd.DataFrame:
    """KXTSAD: model P(count >= threshold) vs Kalshi's price ~24h before close (the morning of the target day)."""
    oos = preds[preds["split"].isin(["validation", "test", "live"])].set_index("date")
    mk = kalshi[(kalshi["series"] == "KXTSAD") & (kalshi["volume"] > 0)].copy()
    mk["target_date"] = pd.to_datetime(mk["target_date"])
    rows = []
    for m in mk.itertuples():
        if m.target_date not in oos.index:
            continue
        price = m.previous_price if 0 < m.previous_price < 1 else np.nan
        row = {"ticker": m.ticker, "target_date": m.target_date.date(), "threshold": m.threshold,
               "outcome": int(m.result == "yes"), "market_prob": price}
        for col in MODELS:
            past = oos[(oos.index <= m.target_date - pd.Timedelta(days=8))]
            errs = np.log(past["count"] / past[col]).dropna().to_numpy()
            row[col] = prob_from_errors(oos.loc[m.target_date, col], errs, m.threshold, strict=False) \
                if len(errs) >= MIN_DAILY_ERRORS else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def weekly_nowcasts(preds: pd.DataFrame, daily: pd.Series) -> pd.DataFrame:
    """Weekly-average forecast for every complete week from validation onward, at each entry day Mon..Sun."""
    pred = preds.set_index("date")
    weeks = pd.date_range("2025-01-05", daily.index.max(), freq="W-SUN")
    rows = []
    for sunday in weeks:
        days = pd.date_range(sunday - pd.Timedelta(days=6), sunday)
        if daily.reindex(days).isna().any() or not set(days) <= set(pred.index):
            continue
        actual = daily.reindex(days).mean()
        for entry_day in range(7):
            entry = days[entry_day]
            last = published_through(entry)
            for col in MODELS:
                p = pred.loc[days, col]
                out = weekly_from_daily(p[p.index > last], daily[daily.index <= last], last + pd.Timedelta(days=1))
                f = float(out.loc[out["week_ending"] == sunday, "weekly_forecast"].iloc[0])
                k = int(out.loc[out["week_ending"] == sunday, "days_known"].iloc[0])
                rows.append({"week_ending": sunday, "entry_day": entry_day, "days_known": k, "model": col,
                             "forecast": f, "actual": actual})
    w = pd.DataFrame(rows)
    w["log_error"] = np.log(w["actual"] / w["forecast"])
    return w


def weekly_market_rows(nowcasts: pd.DataFrame, kalshi: pd.DataFrame, prices: pd.DataFrame,
                       max_spread: float = 0.10) -> pd.DataFrame:
    mk = kalshi[(kalshi["series"] == "KXTSAW") & kalshi["threshold"].notna()].copy()
    mk["week_ending"] = pd.to_datetime(mk["target_date"])
    mk = mk.merge(prices[prices["entry_hour"] == 12], on="ticker")
    rows = []
    idx = nowcasts.set_index(["model", "entry_day", "week_ending"]).sort_index()
    for m in mk.itertuples():
        bid, ask = m.yes_bid, m.yes_ask
        if not (pd.notna(bid) and pd.notna(ask) and 0 < bid < ask <= 1 and ask - bid <= max_spread):
            continue
        row = {"ticker": m.ticker, "week_ending": m.week_ending.date(), "entry_day": m.entry_day,
               "threshold": m.threshold, "outcome": int(m.result == "yes"), "market_prob": (bid + ask) / 2,
               "yes_bid": bid, "yes_ask": ask}
        ok = False
        for col in MODELS:
            try:
                cur = idx.loc[(col, m.entry_day, m.week_ending)]
            except KeyError:
                break
            past = idx.loc[(col, m.entry_day)]
            past = past[past.index < m.week_ending]["log_error"].to_numpy()
            if len(past) < MIN_WEEKLY_ERRORS:
                break
            row[col] = prob_from_errors(cur["forecast"], past, m.threshold, strict=True)
            row[f"{col}_forecast"] = cur["forecast"]
            row[f"{col}_sd"] = float(np.std(past, ddof=1))
            row["days_known"] = int(cur["days_known"])
            ok = True
        if ok and all(c in row for c in MODELS):
            rows.append(row)
    return pd.DataFrame(rows)


def brier_table(rows: pd.DataFrame, cols, by=None) -> pd.DataFrame:
    def one(g):
        d = {"contracts": len(g)}
        for c in cols:
            d[c] = ((g[c] - g["outcome"]) ** 2).mean()
        return pd.Series(d)
    if by is None:
        return one(rows).to_frame().T
    return rows.groupby(by).apply(one, include_groups=False).reset_index()


# ------------------------------------------------------------------ Option B

def option_b(weekly_rows: pd.DataFrame, base: str = "growth_reg"):
    d = weekly_rows.copy()
    d["z"] = np.log(d[f"{base}_forecast"] / d["threshold"]) / d[f"{base}_sd"]
    d["mkt_logit"] = np.log(np.clip(d["market_prob"], 0.01, 0.99) / (1 - np.clip(d["market_prob"], 0.01, 0.99)))
    d["year"] = pd.to_datetime(d["week_ending"]).dt.year
    train, test = d[d["year"] == 2025], d[d["year"] == 2026].copy()
    b1 = smf.logit("outcome ~ z + z:days_known", data=train).fit(disp=0)
    b2 = smf.logit("outcome ~ z + z:days_known + mkt_logit", data=train).fit(disp=0)
    test["optionB_model_only"] = b1.predict(test).clip(0.01, 0.99)
    test["optionB_with_market"] = b2.predict(test).clip(0.01, 0.99)
    return test, b1, b2, len(train)


# ------------------------------------------------------------------ live forecasts

def live_forecasts(daily: pd.Series, live_model, nowcasts: pd.DataFrame, weeks_ahead: int = 2):
    """Daily and weekly forecasts for the current and next week from the last published date.

    For targets more than 7 days ahead, recent growth uses the latest 28 published days (the freshest
    information available), so those forecasts have a longer horizon than the backtest rows.
    """
    last = daily.index.max()
    this_sunday = last + pd.Timedelta(days=6 - last.dayofweek)
    targets = pd.date_range(last + pd.Timedelta(days=1), this_sunday + pd.Timedelta(days=7 * (weeks_ahead - 1)))
    roll = daily.rolling("28D").sum()
    rows = []
    for t in targets:
        end = min(t - pd.Timedelta(days=7), last)
        yoy = roll.loc[end] / roll.loc[end - pd.Timedelta(days=364)]
        rows.append({"date": t, "day_of_week": t.dayofweek, "lag_364": daily.loc[t - pd.Timedelta(days=364)],
                     "yoy_ratio_28": yoy, "growth_window_end": end.date()})
    fx = pd.DataFrame(rows)
    x = design(fx)
    fx["growth_reg_forecast"] = predict_growth(live_model, x)
    fx["ref364_forecast"] = fx["lag_364"]
    sundays = sorted(set(fx["date"] + pd.to_timedelta(6 - fx["day_of_week"], unit="D")))
    weekly = weekly_from_daily(fx.set_index("date")["growth_reg_forecast"], daily, last + pd.Timedelta(days=1))
    grid_rows = []
    for w in weekly.itertuples():
        k = int(w.days_known)
        entry = 0 if k == 0 else min(k, 4)  # entry day whose backtest had the same number of known days
        errs = nowcasts[(nowcasts["model"] == "growth_reg") & (nowcasts["entry_day"] == entry)]["log_error"].to_numpy()
        f = w.weekly_forecast
        for thr in np.arange(np.floor(f * 0.92 / 25000) * 25000, f * 1.08, 25000):
            grid_rows.append({"week_ending": pd.Timestamp(w.week_ending).date(), "days_known": k,
                              "weekly_forecast": round(f), "threshold": int(thr),
                              "p_above": float(np.clip(np.mean(f * np.exp(errs) > thr), 0.01, 0.99)), "n_errors": len(errs)})
    return fx, weekly, pd.DataFrame(grid_rows)


def calibration(rows: pd.DataFrame, col: str, bins=(0, .1, .3, .5, .7, .9, 1.0001)) -> pd.DataFrame:
    g = rows.assign(bin=pd.cut(rows[col], bins, right=False)).groupby("bin", observed=True)
    return g.agg(contracts=("outcome", "size"), mean_prob=(col, "mean"), yes_rate=("outcome", "mean")).reset_index()


# ------------------------------------------------------------------ chart

def chart(preds: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = preds[preds["split"] == "validation"].copy()
    v["week"] = v["date"] - pd.to_timedelta(v["date"].dt.dayofweek, unit="D")
    wk = v.groupby("week").apply(lambda g: pd.Series({c: (g["count"] - g[c]).abs().mean() for c in MODELS}),
                                 include_groups=False)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    styles = {"ref364": ("#9aa0a6", "-"), "prior4": ("#c58af9", "-"), "growth_median": ("#f29900", "-"),
              "growth_reg": ("#1a73e8", "-")}
    for c in MODELS:
        color, ls = styles[c]
        ax.plot(wk.index, wk[c] / 1000, ls, color=color, lw=2.2 if c == "growth_reg" else 1.3, label=LABELS[c])
    ax.set_ylabel("Mean absolute error (thousand passengers/day)")
    ax.set_title("Validation 2025: weekly mean absolute error of daily forecasts")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    daily, feats = load()
    kalshi = pd.read_csv(ROOT / "kalshi_history.csv")
    prices = pd.read_csv(ROOT / "kalshi_entry_prices.csv")

    spec_selection(feats).to_csv(OUT / "growth_regression_spec_selection.csv", index=False)
    preds, model, live_model = daily_predictions(feats)
    with open(OUT / "growth_regression_summary.txt", "w") as f:
        f.write(str(model.summary()))
        f.write("\n\n==== Live refit (data through %s) ====\n" % LIVE_REFIT_END)
        f.write(str(live_model.summary()))

    # date-level predictions + signed errors for Lynna (same rows as Kaitlyn/Eva)
    long = preds.melt(id_vars=["date", "split", "count"], value_vars=MODELS, var_name="model",
                      value_name="predicted_count")
    long["signed_error"] = long["count"] - long["predicted_count"]
    long["model_label"] = long["model"].map(LABELS)
    long[long["split"].isin(["validation", "test", "live"])].to_csv(OUT / "person6_daily_predictions.csv", index=False)

    met = metrics(preds, MODELS)
    kb = ROOT / "kaitlyn_regression_predictions.csv"
    if kb.exists():
        k = pd.read_csv(kb, parse_dates=["date"])[["date", "predicted_count"]].rename(
            columns={"predicted_count": "Kaitlyn OLS (levels)"})
        merged = preds.merge(k, on="date", how="left")
        met = pd.concat([met, metrics(merged, ["Kaitlyn OLS (levels)"])], ignore_index=True)
    met.to_csv(OUT / "daily_model_comparison.csv", index=False)

    d_rows = daily_market_scores(preds, kalshi)
    d_rows.to_csv(OUT / "daily_market_rows.csv", index=False)
    d_scored = d_rows.dropna(subset=MODELS + ["market_prob"])
    d_brier = brier_table(d_scored, MODELS + ["market_prob"])

    now = weekly_nowcasts(preds, daily)
    w_rows = weekly_market_rows(now, kalshi, prices)
    w_rows.to_csv(OUT / "weekly_market_rows.csv", index=False)
    w_brier = brier_table(w_rows, MODELS + ["market_prob"], by="entry_day")

    b_test, b1, b2, n_train = option_b(w_rows)
    b_test.to_csv(OUT / "optionB_test_rows.csv", index=False)
    b_brier = brier_table(b_test, ["growth_reg", "optionB_model_only", "optionB_with_market", "market_prob"],
                          by="entry_day")
    with open(OUT / "optionB_summary.txt", "w") as f:
        f.write(f"Training contracts (2025): {n_train}\n\n{b1.summary()}\n\n{b2.summary()}\n")

    chart(preds, OUT / "validation_mae_by_week.png")

    fx, weekly, grid = live_forecasts(daily, live_model, now)
    fx.to_csv(OUT / "live_daily_forecasts.csv", index=False)
    grid.to_csv(OUT / "live_weekly_threshold_probabilities.csv", index=False)
    cal_w = calibration(w_rows[w_rows["entry_day"] == 0], "growth_reg")
    cal_d = calibration(d_scored, "growth_reg")

    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(met.to_string(index=False))
    print("\nDaily KXTSAD Brier (n=%d)\n" % len(d_scored), d_brier.to_string(index=False))
    print("\nWeekly KXTSAW Brier by entry day (0=Mon)\n", w_brier.to_string(index=False))
    print("\nOption B on 2026 weekly contracts\n", b_brier.to_string(index=False))
    with open(OUT / "brier_tables.txt", "w") as f:
        f.write("Daily KXTSAD Brier (n=%d)\n%s\n\n" % (len(d_scored), d_brier.to_string(index=False)))
        f.write("Weekly KXTSAW Brier by entry day\n%s\n\n" % w_brier.to_string(index=False))
        f.write("Option B (2026 test weeks)\n%s\n\n" % b_brier.to_string(index=False))
        f.write("Calibration, growth regression, weekly Monday entry\n%s\n\n" % cal_w.to_string(index=False))
        f.write("Calibration, growth regression, daily KXTSAD\n%s\n" % cal_d.to_string(index=False))
    print(weekly.to_string(index=False))
    print(cal_w.to_string(index=False)); print(cal_d.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
