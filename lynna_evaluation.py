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