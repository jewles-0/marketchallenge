#!/usr/bin/env python3
"""Walk-forward TSA weekly forecast comparison with leakage-safe evaluation."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tsa_features import complete_weekly, cyclic_week_features, load_complete_daily


def aligned_value(series: pd.Series, target: pd.Timestamp, lag_days: int = 364) -> float:
    key = target - pd.Timedelta(days=lag_days)
    return float(series.loc[key]) if key in series.index else np.nan


def recent_median_value(series: pd.Series, target: pd.Timestamp, windows: int = 6) -> float:
    prior = series.loc[: target - pd.Timedelta(days=7)].tail(windows)
    return float(prior.median()) if len(prior) == windows else np.nan


def growth_forecast(series: pd.Series, target: pd.Timestamp, windows: int = 6) -> float:
    prior = series.loc[: target - pd.Timedelta(days=7)]
    ratios = []
    for sunday in reversed(prior.index):
        aligned = sunday - pd.Timedelta(days=364)
        if sunday.year >= 2023 and aligned in series.index and series.loc[aligned] > 0:
            ratios.append(series.loc[sunday] / series.loc[aligned] - 1)
        if len(ratios) == windows:
            break
    prior_value = aligned_value(series, target)
    if not ratios or np.isnan(prior_value):
        return np.nan
    return round(prior_value * (1 + np.nanmedian(ratios)))


def analogue_forecast(series: pd.Series, target: pd.Timestamp) -> float:
    prior = series.loc[: target - pd.Timedelta(days=7)]
    candidates = []
    week = int(target.isocalendar().week)
    for sunday, value in prior.items():
        distance = abs(int(sunday.isocalendar().week) - week)
        distance = min(distance, 52 - distance)
        if sunday.year >= 2023 and distance <= 2:
            candidates.append(value)
    return float(np.median(candidates)) if candidates else np.nan


def ridge_features(series: pd.Series, target: pd.Timestamp) -> dict:
    prior = series.loc[: target - pd.Timedelta(days=7)]
    lag1 = float(prior.iloc[-1]) if len(prior) else np.nan
    lag7 = float(prior.iloc[-7]) if len(prior) >= 7 else np.nan
    lag364 = aligned_value(prior, target)
    features = cyclic_week_features(pd.DatetimeIndex([target])).iloc[0].to_dict()
    features.update({
        "lag1": lag1,
        "lag7": lag7,
        "lag364": lag364,
        "roll4": float(prior.tail(4).median()) if len(prior) >= 4 else np.nan,
        "roll8": float(prior.tail(8).median()) if len(prior) >= 8 else np.nan,
    })
    return features


def ridge_forecast(series: pd.Series, target: pd.Timestamp) -> float:
    training_targets = series.loc[(series.index >= "2023-01-01") & (series.index < target)].index
    if len(training_targets) < 52:
        return np.nan

    x = pd.DataFrame([ridge_features(series, sunday) for sunday in training_targets]).astype(float)
    y = np.array([series.loc[sunday] for sunday in training_targets], dtype=float)
    x_target = pd.DataFrame([ridge_features(series, target)], columns=x.columns).astype(float)

    model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    model.fit(x, y)
    return float(model.predict(x_target)[0])


def binary_brier(probabilities: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probabilities - outcomes) ** 2))


def interval_metrics(errors: np.ndarray, forecasts: np.ndarray, actual: np.ndarray) -> dict:
    errors = np.asarray(errors, dtype=float)
    forecasts = np.asarray(forecasts, dtype=float)
    actual = np.asarray(actual, dtype=float)
    valid = np.isfinite(errors) & np.isfinite(forecasts) & np.isfinite(actual)
    errors = errors[valid]
    forecasts = forecasts[valid]
    actual = actual[valid]

    result = {}
    for coverage, quantile in ((0.80, 0.80), (0.95, 0.95)):
        half_width = np.quantile(np.abs(errors), quantile)
        result[f"coverage_{int(coverage * 100)}"] = float(
            np.mean((actual >= forecasts - half_width) & (actual <= forecasts + half_width))
        )
        result[f"width_{int(coverage * 100)}"] = float(2 * half_width)
    return result


def walk_forward(series: pd.Series, start_year: int = 2024) -> pd.DataFrame:
    targets = series.loc[series.index.year >= start_year]
    rows = []

    for target, actual in targets.items():
        history = series.loc[: target - pd.Timedelta(days=7)]
        if target.year > 2026:
            continue

        values = {
            "aligned": aligned_value(history, target),
            "growth4": growth_forecast(history, target, 4),
            "growth6": growth_forecast(history, target, 6),
            "growth8": growth_forecast(history, target, 8),
            "recent6": recent_median_value(history, target, 6),
            "analogue": analogue_forecast(history, target),
            "ridge": ridge_forecast(history, target),
        }

        valid = [value for value in values.values() if np.isfinite(value)]
        values["ensemble"] = float(np.mean(valid)) if valid else np.nan

        row = {"week_ending": target, "actual": actual}
        row.update(values)
        rows.append(row)

    return pd.DataFrame(rows).set_index("week_ending")


def score_table(results: pd.DataFrame) -> pd.DataFrame:
    model_columns = [column for column in results.columns if column != "actual"]
    rows = []
    for model in model_columns:
        forecast = results[model].to_numpy(dtype=float)
        actual = results["actual"].to_numpy(dtype=float)
        valid = np.isfinite(forecast)
        error = actual[valid] - forecast[valid]
        row = {
            "model": model,
            "n": int(valid.sum()),
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "bias": float(np.mean(error)),
            "mape": float(np.mean(np.abs(error) / actual[valid]) * 100),
            "median_absolute_error": float(np.median(np.abs(error))),
        }
        interval = interval_metrics(error, forecast[valid], actual[valid])
        row.update(interval)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rmse")


def threshold_probabilities(results: pd.DataFrame, model: str, thresholds: list[float]) -> pd.DataFrame:
    forecast = results[model]
    errors = results["actual"] - forecast
    rows = []
    for target in forecast.index:
        prior_errors = (results.loc[results.index < target, "actual"] - results.loc[results.index < target, model]).dropna().to_numpy()
        point = forecast.loc[target]
        if not np.isfinite(point) or len(prior_errors) < 20:
            probabilities = {threshold: np.nan for threshold in thresholds}
        else:
            probabilities = {
                threshold: float(np.mean((np.asarray(prior_errors) + point) > threshold))
                for threshold in thresholds
            }
        rows.append({"week_ending": target, **probabilities})
    return pd.DataFrame(rows).set_index("week_ending")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", default="tsa_daily.csv")
    parser.add_argument("--start-year", type=int, default=2024)
    parser.add_argument("--threshold", action="append", type=float, default=[])
    parser.add_argument("--results-output", type=Path, default=Path("backtest_results.csv"))
    parser.add_argument("--score-output", type=Path, default=Path("model_comparison.csv"))
    parser.add_argument("--probability-output", type=Path, default=Path("threshold_probabilities.csv"))
    args = parser.parse_args()

    daily = load_complete_daily(args.daily)
    weekly = complete_weekly(daily)
    results = walk_forward(weekly, args.start_year)
    scores = score_table(results)

    args.results_output.parent.mkdir(parents=True, exist_ok=True)
    args.score_output.parent.mkdir(parents=True, exist_ok=True)
    args.probability_output.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(args.results_output, index_label="week_ending")
    scores.to_csv(args.score_output, index=False)

    if args.threshold:
        best = scores.iloc[0]["model"]
        probabilities = threshold_probabilities(results, best, args.threshold)
        probabilities.to_csv(args.probability_output, index_label="week_ending")
        print(f"Threshold probabilities use model: {best}")
    else:
        args.probability_output.write_text("threshold,probability\n")

    print(scores.to_string(index=False))
    print(f"Wrote {args.results_output}")
    print(f"Wrote {args.score_output}")
    if args.threshold:
        print(f"Wrote {args.probability_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
