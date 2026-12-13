import pandas as pd
import numpy as np

# Load historical predictions
df = pd.read_csv("backtest_results.csv")
df["week_ending"] = pd.to_datetime(df["week_ending"])

# Use only the validation period
df = df[df["week_ending"].between("2024-12-30", "2025-12-28")]

# Evaluate the existing growth baseline
errors = df["actual"] - df["growth6"]

mae = np.mean(np.abs(errors))
rmse = np.sqrt(np.mean(errors ** 2))
bias = np.mean(errors)

print("Baseline Model Evaluation")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("Bias:", round(bias, 2))

# Evaluate weekly forecasts by days known
market = pd.read_csv("market_backtest_rows.csv")
market["target_date"] = pd.to_datetime(market["target_date"])

market = market[market["target_date"].between(
    "2024-12-30", "2025-12-28"
)]

# Keep weekly markets only
market = market[market["ticker"].str.contains("TSAW")]

# Avoid counting the same weekly forecast multiple times
market = market.drop_duplicates(
    subset=["target_date", "days_known"]
).copy()

market["error"] = market["actual"] - market["forecast"]

results = market.groupby("days_known")["error"].agg(
    MAE=lambda x: np.mean(np.abs(x)),
    RMSE=lambda x: np.sqrt(np.mean(x**2)),
    Bias="mean"
)

print("\nModel Accuracy by Days Known")
print(results.round(2))

# Compare model probabilities against Kalshi
bets = pd.read_csv("market_backtest_rows.csv")
bets["target_date"] = pd.to_datetime(bets["target_date"])

# Use validation dates only
bets = bets[bets["target_date"].between(
    "2024-12-30", "2025-12-28"
)]

bets = bets[bets["ticker"].str.contains("TSAW")].copy()

# Compare both methods on the same available contracts
bets = bets.dropna(subset=[
    "model_prob", "market_mid", "outcome"
])

# Calculate Brier scores
bets["model_brier"] = (bets["model_prob"] - bets["outcome"]) ** 2
bets["market_brier"] = (bets["market_mid"] - bets["outcome"]) ** 2

comparison = bets.groupby("entry_day")[
    ["model_brier", "market_brier"]
].mean()

comparison = comparison.reindex([
    "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"
])

print("\nBrier Score Comparison")
print(comparison.round(4))

# Evaluate liquid markets only
liquid = bets[bets["liquid"].astype(str).str.lower() == "true"]

liquid_comparison = liquid.groupby("entry_day").agg(
    Model_Brier=("model_brier", "mean"),
    Market_Brier=("market_brier", "mean"),
    Contracts=("ticker", "count")
)

liquid_comparison = liquid_comparison.reindex([
    "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"
])

print("\nLiquid Market Comparison")
print(liquid_comparison.round(4))

# Check 80% prediction interval coverage
history = pd.read_csv("market_backtest_rows.csv")
history["target_date"] = pd.to_datetime(history["target_date"])

history = history[history["ticker"].str.contains("TSAW")]

history = history.drop_duplicates(
    subset=["target_date", "days_known"]
).copy()

history["error"] = history["actual"] - history["forecast"]

coverage = []

for _, row in market.iterrows():

    past_errors = history.loc[
        (history["target_date"] < row["target_date"]) &
        (history["days_known"] == row["days_known"]),
        "error"
    ].dropna()

    if len(past_errors) < 20:
        continue

    lower = row["forecast"] + past_errors.quantile(0.10)
    upper = row["forecast"] + past_errors.quantile(0.90)

    coverage.append({
        "days_known": row["days_known"],
        "covered": lower <= row["actual"] <= upper
    })

coverage_df = pd.DataFrame(coverage)

print("\n80% Prediction Interval Coverage")
print(coverage_df.groupby("days_known")["covered"].mean())

# Convert passenger forecasts into probabilities
def calculate_probability(forecast, threshold,
                          historical_errors, weekly=True):

    errors = np.asarray(historical_errors, dtype=float)
    errors = errors[np.isfinite(errors)]

    if len(errors) == 0:
        raise ValueError("No historical errors available")

    possible_outcomes = forecast + errors

    if weekly:
        probability_yes = np.mean(possible_outcomes > threshold)
    else:
        probability_yes = np.mean(possible_outcomes >= threshold)

    probability_no = 1 - probability_yes

    return probability_yes, probability_no

# Test the probability function
test_errors = np.array([
    -100000, -70000, -30000, -10000, 0,
    10000, 20000, 40000, 60000, 80000
])

p_yes, p_no = calculate_probability(
    forecast=2650000,
    threshold=2600000,
    historical_errors=test_errors
)

print("\nProbability Function Test")
print("YES:", p_yes)
print("NO:", p_no)

# Evaluate the daily baseline model
features = pd.read_csv("features.csv")

daily = features[features["split"] == "validation"].copy()

daily["baseline_prediction"] = daily["lag_364"]
daily["error"] = daily["count"] - daily["baseline_prediction"]

print("\nDaily Baseline Evaluation")
print("MAE:", round(np.mean(np.abs(daily["error"])), 2))
print("RMSE:", round(np.sqrt(np.mean(daily["error"]**2)), 2))
print("Bias:", round(np.mean(daily["error"]), 2))

# Reusable function for comparing models
def evaluate_model(actual, predicted):

    errors = np.asarray(actual) - np.asarray(predicted)

    return {
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors**2)),
        "Bias": np.mean(errors)
    }

print("\nBaseline Function Test")
print(evaluate_model(
    daily["count"],
    daily["baseline_prediction"]
))

# Evaluate Kaitlyn's regression model
regression = pd.read_csv("regression_predictions.csv")

regression = regression[
    regression["split"] == "validation"
].copy()

# Match both models on the same dates
matched = daily.merge(
    regression[["date", "predicted_count"]],
    on="date",
    validate="one_to_one"
)

matched = matched.dropna(subset=[
    "count", "baseline_prediction", "predicted_count"
])

model_results = pd.DataFrame({
    "Baseline": evaluate_model(
        matched["count"],
        matched["baseline_prediction"]
    ),
    "Regression": evaluate_model(
        matched["count"],
        matched["predicted_count"]
    )
}).T

print("\nBaseline vs Regression")
print(model_results.round(2))
print("Matched dates:", len(matched))

# Compare a combined model
matched["combined_prediction"] = (
    matched["baseline_prediction"] +
    matched["predicted_count"]
) / 2

model_results.loc["Combined"] = evaluate_model(
    matched["count"],
    matched["combined_prediction"]
)

print("\nUpdated Model Comparison")
print(model_results.round(2))

# Blend model and market probabilities
blend = liquid.copy()

blend["blended_prob"] = (
    0.20 * blend["model_prob"] +
    0.80 * blend["market_mid"]
)

blend["blended_brier"] = (
    blend["blended_prob"] - blend["outcome"]
) ** 2

blend_results = blend.groupby("entry_day")[
    ["model_brier", "market_brier", "blended_brier"]
].mean()

print("\nBlended Probability Comparison")
print(blend_results.round(4))

# Evaluate Vera's models
vera = pd.read_csv("person6_daily_predictions.csv")
vera = vera[vera["split"] == "validation"]

vera_wide = vera.pivot(
    index="date",
    columns="model",
    values="predicted_count"
).reset_index()

all_models = matched.merge(
    vera_wide, on="date", validate="one_to_one"
)

models = {
    "Original Baseline": "baseline_prediction",
    "Kaitlyn Regression": "predicted_count",
    "Combined": "combined_prediction",
    "Vera Reference": "ref364",
    "Vera Prior4": "prior4",
    "Vera Growth Median": "growth_median",
    "Vera Growth Regression": "growth_reg"
}

all_models = all_models.dropna(
    subset=["count"] + list(models.values())
)

full_comparison = pd.DataFrame({
    name: evaluate_model(all_models["count"], all_models[column])
    for name, column in models.items()
}).T

print("\nFull Model Comparison")
print(full_comparison.sort_values("MAE").round(2))
print("Matched dates:", len(all_models))

# Export model comparison results
full_comparison.sort_values("MAE").round(2).to_csv(
    "lynna_model_comparison.csv"
)

# Evaluate Vera's weekly market probabilities
weekly = pd.read_csv("weekly_market_rows.csv")

weekly = weekly[weekly["week_ending"].between(
    "2024-12-30", "2025-12-28"
)].copy()

# Apply the team's liquidity criteria
weekly = weekly[
    (weekly["yes_bid"] > 0) &
    (weekly["yes_bid"] < weekly["yes_ask"]) &
    (weekly["yes_ask"] <= 1) &
    (weekly["yes_ask"] - weekly["yes_bid"] <= 0.10)
].copy()

probability_columns = [
    "ref364", "prior4", "growth_median",
    "growth_reg", "market_prob"
]

weekly = weekly.dropna(
    subset=probability_columns + ["outcome"]
)

for model in probability_columns:
    weekly[model + "_brier"] = (
        weekly[model] - weekly["outcome"]
    ) ** 2

weekly_brier = weekly.groupby("entry_day")[
    [m + "_brier" for m in probability_columns]
].mean()

weekly_brier.index = ["Mon", "Tue", "Wed",
                      "Thu", "Fri", "Sat", "Sun"]

print("\nVera Weekly Brier Comparison")
print(weekly_brier.round(4).to_string())

# Match weekly contracts across both models
weekly_match = weekly.copy()

weekly_match["entry_day"] = weekly_match["entry_day"].map({
    0: "Mon", 1: "Tue", 2: "Wed",
    3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"
})

common_contracts = liquid.merge(
    weekly_match,
    on=["ticker", "entry_day"],
    suffixes=("_original", "_vera"),
    validate="one_to_one"
)

print("\nMatching Weekly Contracts")
print(common_contracts.groupby("entry_day").size())
print("Total:", len(common_contracts))

# Verify matching outcomes and market prices
print("\nMarket Data Consistency Check")

print("Outcome mismatches:", (
    common_contracts["outcome_original"] !=
    common_contracts["outcome_vera"]
).sum())

print("Price mismatches:", (
    ~np.isclose(
        common_contracts["market_mid"],
        common_contracts["market_prob"]
    )
).sum())

print("Threshold mismatches:", (
    common_contracts["threshold_original"] !=
    common_contracts["threshold_vera"]
).sum())

# Compare models on identical market observations
fair_comparison = common_contracts.groupby("entry_day").agg(
    Original_Model=("model_brier", "mean"),
    Vera_Model=("growth_reg_brier", "mean"),
    Kalshi=("market_brier", "mean"),
    Contracts=("ticker", "count")
)

fair_comparison = fair_comparison.reindex([
    "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"
])

print("\nMatched Weekly Model Comparison")
print(fair_comparison.round(4))

# Verify matching forecast horizons
print("\nForecast Consistency Check")

print("Date mismatches:", (
    pd.to_datetime(common_contracts["target_date"]) !=
    pd.to_datetime(common_contracts["week_ending"])
).sum())

print("Days known mismatches:", (
    common_contracts["days_known_original"] !=
    common_contracts["days_known_vera"]
).sum())

# Overall weekly Brier score comparison
overall_brier = common_contracts[
    ["model_brier", "growth_reg_brier", "market_brier"]
].mean()

overall_brier.index = [
    "Original Model",
    "Vera Growth Regression",
    "Kalshi"
]

print("\nOverall Weekly Brier Scores")
print(overall_brier.round(5))

improvement = (
    1 - overall_brier["Vera Growth Regression"]
    / overall_brier["Kalshi"]
) * 100

print("Brier Improvement:", round(improvement, 2), "%")

# Check validation sample coverage
print("\nValidation Sample Details")
print("Unique contracts:", common_contracts["ticker"].nunique())
print("Unique weeks:", common_contracts["week_ending"].nunique())
print("First week:", common_contracts["week_ending"].min())
print("Last week:", common_contracts["week_ending"].max())

# Export weekly comparison results
fair_comparison.round(5).to_csv(
    "lynna_weekly_comparison.csv"
)

overall_brier.round(5).to_csv(
    "lynna_overall_brier.csv"
)

# Load Eva's validation predictions
xgb = pd.read_csv("pred_xgb.csv")
xgb = xgb[xgb["split"] == "validation"].copy()

# Standardize signed errors
xgb["signed_error"] = xgb["count"] - xgb["predicted_count"]

print("\nXGBoost Validation Results")
print(evaluate_model(xgb["count"], xgb["predicted_count"]))
print("Validation observations:", len(xgb))

# Load all Eva models
eva = pd.read_csv("eva_all_predictions.csv")
eva = eva[eva["split"] == "validation"].copy()

# Standardize signed errors
eva["signed_error"] = eva["count"] - eva["predicted_count"]

print("\nEva Model Coverage")
print(eva.groupby("model")["date"].nunique())

# Align Eva's predictions by date
eva_wide = eva.pivot(
    index="date",
    columns="model",
    values="predicted_count"
).reset_index()

complete_models = all_models.merge(
    eva_wide,
    on="date",
    validate="one_to_one"
)

print("\nMatched Model Observations")
print(len(complete_models))

# Compare all models on identical validation dates
final_models = {
    **models,
    "Eva Original XGBoost": "xgb_original",
    "Eva Adaptive XGBoost": "xgb_adaptive",
    "Eva Adaptive Ridge": "ridge_adaptive",
    "Eva Adaptive Baseline": "adaptive_baseline",
    "Eva Optimized Ensemble": "ensemble",
    "Eva Equal Weight Ensemble": "ensemble_equal"
}

final_comparison = pd.DataFrame({
    name: evaluate_model(
        complete_models["count"],
        complete_models[column]
    )
    for name, column in final_models.items()
}).T.sort_values("MAE")

print("\nComplete Daily Validation Comparison")
print(final_comparison.round(2))

# Equal-weight ensemble of three main models
complete_models["three_model_ensemble"] = (
    complete_models["growth_reg"]
    + complete_models["predicted_count"]
    + complete_models["xgb_adaptive"]
) / 3

print("\nThree Model Ensemble Results")
print(evaluate_model(
    complete_models["count"],
    complete_models["three_model_ensemble"]
))

final_comparison.loc["Three Model Ensemble"] = evaluate_model(
    complete_models["count"],
    complete_models["three_model_ensemble"]
)

final_comparison = final_comparison.sort_values("MAE")

final_comparison.round(2).to_csv(
    "lynna_complete_model_comparison.csv"
)

from forecast_tsa import published_through

weekly_data = complete_models.copy()
weekly_data["date"] = pd.to_datetime(weekly_data["date"])

weekly_data["week_ending"] = (
    weekly_data["date"]
    + pd.to_timedelta(
        6 - weekly_data["date"].dt.dayofweek,
        unit="D"
    )
)

weekly_models = {
    **final_models,
    "Three Model Ensemble": "three_model_ensemble"
}

weekly_rows = []

for sunday, week in weekly_data.groupby("week_ending"):
    if len(week) != 7:
        continue

    monday = sunday - pd.Timedelta(days=6)

    for entry_day in range(7):
        entry = monday + pd.Timedelta(days=entry_day)
        cutoff = published_through(entry)
        known = week["date"] <= cutoff

        for name, column in weekly_models.items():
            forecast = np.where(
                known,
                week["count"],
                week[column]
            ).mean()

            weekly_rows.append({
                "week_ending": sunday,
                "as_of": entry,
                "entry_day": entry_day,
                "days_known": int(known.sum()),
                "model": name,
                "forecast": forecast,
                "actual": week["count"].mean()
            })

weekly_evaluation = pd.DataFrame(weekly_rows)

# Calculate weekly forecast errors
weekly_evaluation["error"] = (
    weekly_evaluation["actual"]
    - weekly_evaluation["forecast"]
)

weekly_summary = weekly_evaluation.groupby(
    ["model", "days_known"]
).agg(
    MAE=("error", lambda x: x.abs().mean()),
    RMSE=("error", lambda x: np.sqrt((x**2).mean())),
    Bias=("error", "mean"),
    Observations=("error", "count")
).reset_index()

print("\nWeekly Model Comparison")
print(weekly_summary.round(2).to_string(index=False))

weekly_unique = weekly_evaluation.drop_duplicates(
    subset=["model", "week_ending", "days_known"]
)

weekly_summary = weekly_unique.groupby(
    ["model", "days_known"]
).agg(
    MAE=("error", lambda x: x.abs().mean()),
    RMSE=("error", lambda x: np.sqrt((x**2).mean())),
    Bias=("error", "mean"),
    Observations=("error", "count")
).reset_index()

weekly_summary.round(2).to_csv(
    "lynna_weekly_model_metrics.csv",
    index=False
)

# Build historical error samples for calibration
error_samples = {}

for (model, days), group in weekly_unique.groupby(
    ["model", "days_known"]
):
    group = group.sort_values("week_ending")

    for _, row in group.iterrows():
        previous = group[
            group["week_ending"] < row["week_ending"]
        ]["error"].dropna().to_numpy()

        if len(previous) >= 20:
            key = (model, row["week_ending"], days)
            error_samples[key] = previous

print("\nHistorical Error Samples:", len(error_samples))

# Check prediction interval coverage
coverage_rows = []

for _, row in weekly_unique.iterrows():
    key = (
        row["model"],
        row["week_ending"],
        row["days_known"]
    )

    if key not in error_samples:
        continue

    errors = error_samples[key]

    lower = row["forecast"] + np.quantile(errors, 0.10)
    upper = row["forecast"] + np.quantile(errors, 0.90)

    coverage_rows.append({
        "model": row["model"],
        "days_known": row["days_known"],
        "covered": lower <= row["actual"] <= upper
    })

coverage = pd.DataFrame(coverage_rows)

print("\n80% Prediction Interval Coverage")
print(coverage.groupby("model")["covered"].mean().round(4))

coverage_summary = coverage.groupby(
    ["model", "days_known"]
).agg(
    Coverage=("covered", "mean"),
    Observations=("covered", "count")
).reset_index()

coverage_summary.round(4).to_csv(
    "lynna_calibration_results.csv",
    index=False
)

# Prepare matched historical contracts for Brier scoring
historical_contracts = common_contracts[[
    "ticker",
    "week_ending",
    "entry_day",
    "days_known_original",
    "threshold_original",
    "outcome_original",
    "market_mid"
]].copy()

historical_contracts["week_ending"] = pd.to_datetime(
    historical_contracts["week_ending"]
)

print("\nHistorical Contracts:", len(historical_contracts))

# Match contracts with weekly model forecasts
contract_forecasts = historical_contracts.merge(
    weekly_unique[[
        "week_ending",
        "days_known",
        "model",
        "forecast"
    ]],
    left_on=["week_ending", "days_known_original"],
    right_on=["week_ending", "days_known"]
)

print("\nMatched Contract Forecasts:")
print(len(contract_forecasts))

# Calculate probabilities using earlier forecast errors
probability_rows = []

for _, row in contract_forecasts.iterrows():
    key = (
        row["model"],
        row["week_ending"],
        row["days_known"]
    )

    if key not in error_samples:
        continue

    errors = error_samples[key]

    probability = np.mean(
        row["forecast"] + errors
        > row["threshold_original"]
    )

    probability_rows.append({
        **row.to_dict(),
        "model_probability": probability,
        "error_sample_size": len(errors)
    })

historical_probabilities = pd.DataFrame(probability_rows)

print("\nHistorical Probability Observations:")
print(len(historical_probabilities))

# Calculate model and market Brier scores
historical_probabilities["model_brier"] = (
    historical_probabilities["model_probability"]
    - historical_probabilities["outcome_original"]
) ** 2

historical_probabilities["kalshi_brier"] = (
    historical_probabilities["market_mid"]
    - historical_probabilities["outcome_original"]
) ** 2

brier_comparison = historical_probabilities.groupby(
    "model"
).agg(
    Model_Brier=("model_brier", "mean"),
    Kalshi_Brier=("kalshi_brier", "mean"),
    Observations=("model_brier", "count")
)

brier_comparison["Improvement_Pct"] = (
    1 - brier_comparison["Model_Brier"]
    / brier_comparison["Kalshi_Brier"]
) * 100

brier_comparison = brier_comparison.sort_values(
    "Model_Brier"
)

print("\nComplete Brier Score Comparison")
print(brier_comparison.round(5))

# Compare Brier scores by entry day
brier_by_day = historical_probabilities.groupby(
    ["model", "entry_day"]
).agg(
    Model_Brier=("model_brier", "mean"),
    Kalshi_Brier=("kalshi_brier", "mean"),
    Observations=("model_brier", "count")
).reset_index()

brier_by_day["Improvement_Pct"] = (
    1 - brier_by_day["Model_Brier"]
    / brier_by_day["Kalshi_Brier"]
) * 100

print("\nVera Growth Regression by Entry Day")
print(
    brier_by_day[
        brier_by_day["model"] == "Vera Growth Regression"
    ].round(5).to_string(index=False)
)

brier_comparison.round(5).to_csv(
    "lynna_brier_comparison.csv"
)

brier_by_day.round(5).to_csv(
    "lynna_brier_by_entry_day.csv",
    index=False
)

# Record validation-based weekly model selection
weekly_model_choice = "Vera Growth Regression"

model_selection = pd.DataFrame([{
    "target": "Weekly TSA average",
    "selected_model": weekly_model_choice,
    "selection_metric": "Validation Brier Score",
    "model_brier": 0.01497,
    "kalshi_brier": 0.01698,
    "improvement_pct": 11.85249,
    "minimum_error_sample": 20,
    "probability_method": "Empirical signed errors",
    "threshold_rule": "Strictly greater than",
    "validation_end": "2025-12-28",
    "test_start": "2025-12-29",
    "test_end": "2026-12-06"
}])

model_selection.to_csv(
    "lynna_model_selection.csv",
    index=False
)

print("\nSelected Weekly Model:", weekly_model_choice)

# Independent weekly test
vera_test = pd.read_csv("person6_daily_predictions.csv")

vera_test = vera_test[
    (vera_test["split"] == "test")
    & (vera_test["model"] == "growth_reg")
].copy()

vera_test["date"] = pd.to_datetime(vera_test["date"])

vera_test["week_ending"] = (
    vera_test["date"]
    + pd.to_timedelta(
        6 - vera_test["date"].dt.dayofweek,
        unit="D"
    )
)

test_rows = []

for sunday, week in vera_test.groupby("week_ending"):
    if len(week) != 7:
        continue

    for day in range(7):
        entry = sunday - pd.Timedelta(days=6-day)
        cutoff = published_through(entry)
        known = week["date"] <= cutoff

        forecast = np.where(
            known,
            week["count"],
            week["predicted_count"]
        ).mean()

        test_rows.append({
            "week_ending": sunday,
            "entry_day": day,
            "days_known": int(known.sum()),
            "forecast": forecast,
            "actual": week["count"].mean()
        })

weekly_test = pd.DataFrame(test_rows)

weekly_test["error"] = (
    weekly_test["actual"] - weekly_test["forecast"]
)

test_unique = weekly_test.drop_duplicates(
    ["week_ending", "days_known"]
)

test_metrics = test_unique.groupby("days_known").agg(
    MAE=("error", lambda x: x.abs().mean()),
    RMSE=("error", lambda x: np.sqrt((x**2).mean())),
    Bias=("error", "mean"),
    Observations=("error", "count")
)

print("\nIndependent Weekly Test Results")
print(test_metrics.round(2))

test_metrics.round(2).to_csv(
    "lynna_weekly_test_metrics.csv"
)

# Historical errors for the selected model
validation_errors = weekly_unique[
    weekly_unique["model"] == "Vera Growth Regression"
][["week_ending", "days_known", "error"]]

test_errors = pd.concat([
    validation_errors,
    test_unique[["week_ending", "days_known", "error"]]
], ignore_index=True)

# Load test period market contracts
test_contracts = pd.read_csv("weekly_market_rows.csv")
test_contracts["week_ending"] = pd.to_datetime(
    test_contracts["week_ending"]
)

test_contracts = test_contracts[
    test_contracts["week_ending"].between(
        "2025-12-29", "2026-12-06"
    )
    & (test_contracts["yes_bid"] > 0)
    & (test_contracts["yes_bid"] < test_contracts["yes_ask"])
    & (test_contracts["yes_ask"] <= 1)
    & (test_contracts["yes_ask"] - test_contracts["yes_bid"] <= 0.10)
].dropna(subset=["market_prob", "outcome", "threshold"])

test_contracts = test_contracts.merge(
    weekly_test,
    on=["week_ending", "entry_day", "days_known"],
    validate="many_to_one"
)

# Calculate probabilities using earlier errors only
def test_probability(row):
    errors = test_errors.loc[
        (test_errors["week_ending"] < row["week_ending"])
        & (test_errors["days_known"] == row["days_known"]),
        "error"
    ].dropna().to_numpy()

    return np.mean(
        row["forecast"] + errors > row["threshold"]
    ) if len(errors) >= 20 else np.nan

test_contracts["model_probability"] = test_contracts.apply(
    test_probability, axis=1
)

test_contracts = test_contracts.dropna(
    subset=["model_probability"]
)

test_contracts["model_brier"] = (
    test_contracts["model_probability"]
    - test_contracts["outcome"]
) ** 2

test_contracts["market_brier"] = (
    test_contracts["market_prob"]
    - test_contracts["outcome"]
) ** 2

test_brier = test_contracts[
    ["model_brier", "market_brier"]
].mean()

print("\nWeekly Test Brier Scores")
print(test_brier.round(5))

print("Improvement (%):", round(
    100 * (1 - test_brier["model_brier"]
           / test_brier["market_brier"]), 2
))

print("Observations:", len(test_contracts))

test_contracts.to_csv(
    "lynna_weekly_test_results.csv",
    index=False
)

# Daily model selection based on validation MAE
daily_model_choice = "Eva Optimized Ensemble"

daily_selected = pd.read_csv("eva_all_predictions.csv")
daily_selected = daily_selected[
    daily_selected["model"] == "ensemble"
].copy()

daily_selected["date"] = pd.to_datetime(
    daily_selected["date"]
)

daily_selected["error"] = (
    daily_selected["count"]
    - daily_selected["predicted_count"]
)

daily_metrics = []

for split in ["validation", "test"]:
    subset = daily_selected[
        daily_selected["split"] == split
    ]

    daily_metrics.append({
        "Split": split,
        **evaluate_model(
            subset["count"],
            subset["predicted_count"]
        ),
        "Observations": len(subset)
    })

daily_final = pd.DataFrame(daily_metrics)

print("\nSelected Daily Model:", daily_model_choice)
print(daily_final.round(2).to_string(index=False))

daily_final.round(2).to_csv(
    "lynna_daily_final_metrics.csv",
    index=False
)

# Evaluate daily contract probabilities
daily_contracts = pd.read_csv("daily_market_rows.csv")

daily_contracts["target_date"] = pd.to_datetime(
    daily_contracts["target_date"]
)

daily_contracts = daily_contracts[
    daily_contracts["target_date"].between(
        "2025-12-29", "2026-12-06"
    )
].dropna(subset=["market_prob", "outcome", "threshold"])

daily_contracts = daily_contracts.merge(
    daily_selected[["date", "predicted_count"]],
    left_on="target_date",
    right_on="date",
    validate="many_to_one"
)

def daily_probability(row):
    errors = daily_selected.loc[
        daily_selected["date"] <= (
            row["target_date"] - pd.Timedelta(days=8)
        ),
        "error"
    ].dropna().to_numpy()

    if len(errors) < 20:
        return np.nan

    return np.mean(
        row["predicted_count"] + errors >= row["threshold"]
    )

daily_contracts["model_probability"] = daily_contracts.apply(
    daily_probability, axis=1
)

daily_contracts = daily_contracts.dropna(
    subset=["model_probability"]
)

daily_contracts["model_brier"] = (
    daily_contracts["model_probability"]
    - daily_contracts["outcome"]
) ** 2

daily_contracts["market_brier"] = (
    daily_contracts["market_prob"]
    - daily_contracts["outcome"]
) ** 2

daily_brier = daily_contracts[
    ["model_brier", "market_brier"]
].mean()

print("\nDaily Test Brier Scores")
print(daily_brier.round(5))

print("Improvement (%):", round(
    100 * (1 - daily_brier["model_brier"]
           / daily_brier["market_brier"]), 2
))

print("Observations:", len(daily_contracts))

daily_contracts.to_csv(
    "lynna_daily_test_results.csv",
    index=False
)

# Final evaluation summary
final_results = pd.DataFrame([
    {
        "Target": "Weekly",
        "Model": weekly_model_choice,
        "Model_Brier": test_brier["model_brier"],
        "Kalshi_Brier": test_brier["market_brier"],
        "Observations": len(test_contracts)
    },
    {
        "Target": "Daily",
        "Model": daily_model_choice,
        "Model_Brier": daily_brier["model_brier"],
        "Kalshi_Brier": daily_brier["market_brier"],
        "Observations": len(daily_contracts)
    }
])

final_results["Improvement_Pct"] = (
    1 - final_results["Model_Brier"]
    / final_results["Kalshi_Brier"]
) * 100

final_results.round(5).to_csv(
    "lynna_final_evaluation.csv",
    index=False
)

print("\nFinal Evaluation Summary")
print(final_results.round(5).to_string(index=False))

from pathlib import Path

# Candidate inputs, without market prices
candidate_file = Path("candidate_inputs.csv")

columns = [
    "ticker", "type", "exact_rule", "target_date",
    "threshold", "as_of_et", "data_through",
    "forecast", "days_known", "model"
]

if not candidate_file.exists():
    pd.DataFrame(columns=columns).to_csv(
        candidate_file, index=False
    )

candidates = pd.read_csv(candidate_file)
probability_results = []

for _, row in candidates.iterrows():
    target = pd.Timestamp(row["target_date"]).normalize()
    cutoff = pd.Timestamp(row["as_of_et"])
    published = pd.Timestamp(row["data_through"]).normalize()

    if published < target - pd.Timedelta(days=7):
        raise ValueError("Forecast inputs need updating")

    if row["type"] == "weekly":
        if row["model"] != weekly_model_choice:
            raise ValueError("Incorrect weekly model")

        errors = test_errors.loc[
            (test_errors["week_ending"] <= published)
            & (test_errors["week_ending"] < target)
            & (test_errors["days_known"] == row["days_known"]),
            "error"
        ].dropna().to_numpy()

        simulations = row["forecast"] + errors
        wins = simulations > row["threshold"]

    elif row["type"] == "daily":
        if row["model"] != daily_model_choice:
            raise ValueError("Incorrect daily model")

        errors = daily_selected.loc[
            (daily_selected["date"] <= published)
            & (daily_selected["date"] <=
               target - pd.Timedelta(days=8)),
            "error"
        ].dropna().to_numpy()

        simulations = row["forecast"] + errors
        wins = simulations >= row["threshold"]

    else:
        raise ValueError("Unknown contract type")

    if len(errors) < 20:
        raise ValueError("Insufficient historical errors")

    p_yes = float(np.mean(wins))

    probability_results.append({
        **row.to_dict(),
        "p_yes": p_yes,
        "p_no": 1 - p_yes,
        "error_sample_size": len(errors),
        "historical_MAE": np.abs(errors).mean(),
        "lower_80": np.quantile(simulations, 0.10),
        "upper_80": np.quantile(simulations, 0.90)
    })

if probability_results:
    stamp = pd.Timestamp.now(tz="UTC").strftime(
        "%Y%m%d_%H%M%S"
    )

    folder = Path("frozen_probabilities") / stamp
    folder.mkdir(parents=True, exist_ok=False)

    pd.DataFrame(probability_results).to_csv(
        folder / "probabilities.csv", index=False
    )

    print("Frozen probabilities saved:", folder)

else:
    print("\nProbability generator ready.")
    print("Waiting for verified candidate inputs.")