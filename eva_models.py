
import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("features.csv", parse_dates=["date"])
df = df.sort_values("date")

# Chronological splits
train = df[df["split"] == "train"].copy()
val = df[df["split"] == "validation"].copy()

# Inspect data
print("FEATURES:")
print(df.columns.tolist())

print("\nMISSING VALUES:")
print(df.isna().sum().sum())

print("\nTRAINING PERIOD:")
print(train["date"].min(), train["date"].max())

print("\nVALIDATION PERIOD:")
print(val["date"].min(), val["date"].max())

# Seasonal baseline
y_val = val["count"]
baseline = val["lag_364"]

mae = mean_absolute_error(y_val, baseline)
rmse = np.sqrt(mean_squared_error(y_val, baseline))

print("\nBASELINE PERFORMANCE:")
print(f"MAE:  {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")


# ==========================================
# EXPERIMENT 1: STANDARD XGBOOST
# ==========================================

features_original = [
    "day_of_week",
    "month",
    "is_thanksgiving",
    "is_christmas",
    "is_new_year",
    "is_easter",
    "lag_7",
    "lag_364",
    "prior_4_same_weekday_mean"
]

# Construct predictor matrices and targets
X_train = train[features_original]
y_train = train["count"]

X_val = val[features_original]
y_val = val["count"]

# Initialize model
model_xgb = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=300,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.9,
    reg_lambda=1,
    random_state=42,
    n_jobs=4
)

# Train
model_xgb.fit(X_train, y_train)

# Generate predictions
pred_train = model_xgb.predict(X_train)
pred_val = model_xgb.predict(X_val)

# Evaluate
train_mae = mean_absolute_error(y_train, pred_train)
val_mae = mean_absolute_error(y_val, pred_val)

train_rmse = np.sqrt(
    mean_squared_error(y_train, pred_train)
)

val_rmse = np.sqrt(
    mean_squared_error(y_val, pred_val)
)

improvement = 100 * (mae - val_mae) / mae

print("\nSTANDARD XGBOOST:")
print(f"Training MAE:    {train_mae:,.2f}")
print(f"Training RMSE:   {train_rmse:,.2f}")
print(f"Validation MAE:  {val_mae:,.2f}")
print(f"Validation RMSE: {val_rmse:,.2f}")
print(f"MAE improvement: {improvement:.2f}%")

# Feature importance (gain-based)
importance = pd.Series(
    model_xgb.feature_importances_,
    index=features_original
).sort_values(ascending=False)

print("\nFEATURE IMPORTANCE:")
print(importance)


# ==========================================
# EXPERIMENT 2: SEASONAL RESIDUAL XGBOOST
# ==========================================

features_expanded = features_original + [
    "yoy_ratio_28",
    "lag_364_x_yoy",
    "near_new_year",
    "near_easter",
    "near_memorial_day",
    "near_july_4",
    "near_labor_day",
    "near_thanksgiving",
    "near_christmas",
    "days_to_nearest_holiday",
    "after_holiday"
]

# Transformed training target
z_train = np.log(
    train["count"] / train["lag_364"]
)

residual_predictions = {}
residual_models = {}

for name, features in [
    ("Original features", features_original),
    ("Expanded features", features_expanded)
]:

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=1,
        random_state=42,
        n_jobs=4
    )

    model.fit(train[features], z_train)

    # Reconstruct passenger counts
    pred_train_res = (
        train["lag_364"] *
        np.exp(model.predict(train[features]))
    )

    pred_val_res = (
        val["lag_364"] *
        np.exp(model.predict(val[features]))
    )

    tr_mae = mean_absolute_error(
        train["count"], pred_train_res
    )

    va_mae = mean_absolute_error(
        val["count"], pred_val_res
    )

    va_rmse = np.sqrt(mean_squared_error(
        val["count"], pred_val_res
    ))

    bias = np.mean(pred_val_res - val["count"])

    improvement = 100 * (mae - va_mae) / mae

    residual_predictions[name] = pred_val_res
    residual_models[name] = model

    print(f"\nRESIDUAL XGBOOST: {name}")
    print(f"Training MAE:    {tr_mae:,.2f}")
    print(f"Validation MAE:  {va_mae:,.2f}")
    print(f"Validation RMSE: {va_rmse:,.2f}")
    print(f"Validation bias: {bias:,.2f}")
    print(f"MAE improvement: {improvement:.2f}%")

    importance = pd.Series(
        model.feature_importances_,
        index=features
    ).sort_values(ascending=False)

    print("\nTOP 5 FEATURES:")
    print(importance.head(5))


# ==========================================
# DIAGNOSTIC: ANNUAL GROWTH SHIFT
# ==========================================

diagnostic = df[df["split"].isin(
    ["train", "validation"]
)].copy()

diagnostic["year"] = diagnostic["date"].dt.year

diagnostic["annual_growth"] = (
    diagnostic["count"] /
    diagnostic["lag_364"] - 1
)

print("\nANNUAL GROWTH DIAGNOSTIC (%):")

print(
    diagnostic.groupby("year")["annual_growth"]
    .agg(["mean", "median", "std", "size"])
    .assign(
        mean=lambda x: x["mean"] * 100,
        median=lambda x: x["median"] * 100,
        std=lambda x: x["std"] * 100
    )
    .round(2)
)

print("\nBIAS COMPARISON:")

for name, predictions in {
    "Seasonal baseline": baseline,
    "Standard XGB": pred_val,
    **residual_predictions
}.items():
    bias = np.mean(
        np.asarray(predictions) - y_val.to_numpy()
    )
    print(f"{name}: {bias:,.2f}")


# ==========================================
# EXPERIMENT 3: RESIDUAL RIDGE
# ==========================================

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# More parsimonious, relative-growth features
def ridge_features(data):
    X = data[features_expanded].copy()

    # Convert absolute historical counts to ratios
    X["lag_7_ratio"] = (
        data["lag_7"] / data["lag_364"]
    )

    X["prior_4_ratio"] = (
        data["prior_4_same_weekday_mean"] /
        data["lag_364"]
    )

    X = X.drop(columns=[
        "lag_7",
        "lag_364",
        "prior_4_same_weekday_mean",
        "lag_364_x_yoy"
    ])

    # Treat calendar categories as categorical
    X = pd.get_dummies(
        X,
        columns=["day_of_week", "month"],
        dtype=float
    )

    return X

Xtr_ridge = ridge_features(train)

Xva_ridge = ridge_features(val).reindex(
    columns=Xtr_ridge.columns,
    fill_value=0
)

ridge_results = []
ridge_models = {}
ridge_predictions = {}

for alpha in [0.1, 1, 10, 50, 100, 500]:

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=alpha)
    )

    model.fit(Xtr_ridge, z_train)

    p_train = (
        train["lag_364"] *
        np.exp(model.predict(Xtr_ridge))
    )

    p_val = (
        val["lag_364"] *
        np.exp(model.predict(Xva_ridge))
    )

    ridge_models[alpha] = model
    ridge_predictions[alpha] = p_val

    ridge_results.append({
        "alpha": alpha,
        "train_MAE": mean_absolute_error(
            train["count"], p_train
        ),
        "val_MAE": mean_absolute_error(
            y_val, p_val
        ),
        "val_RMSE": np.sqrt(
            mean_squared_error(y_val, p_val)
        ),
        "bias": np.mean(p_val - y_val)
    })

ridge_results = pd.DataFrame(
    ridge_results
).sort_values("val_MAE")

print("\nRIDGE RESULTS:")
print(ridge_results.round(2).to_string(index=False))


# ==========================================
# EXPERIMENT 4: REGULARIZED XGBOOST SEARCH
# ==========================================

from itertools import product

search_results = []
search_models = {}
search_predictions = {}

for target, depth, trees, penalty in product(
    ["raw", "log_ratio"],
    [1, 2, 3],
    [50, 150, 300],
    [1, 10, 50]
):

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=trees,
        max_depth=depth,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=penalty,
        random_state=42,
        n_jobs=4
    )

    target_train = (
        y_train if target == "raw"
        else z_train
    )

    model.fit(
        train[features_expanded],
        target_train
    )

    p_train = model.predict(
        train[features_expanded]
    )

    p_val = model.predict(
        val[features_expanded]
    )

    if target == "log_ratio":
        p_train = (
            train["lag_364"] * np.exp(p_train)
        )
        p_val = (
            val["lag_364"] * np.exp(p_val)
        )

    key = (target, depth, trees, penalty)

    search_models[key] = model
    search_predictions[key] = p_val

    search_results.append({
        "target": target,
        "depth": depth,
        "trees": trees,
        "lambda": penalty,
        "train_MAE": mean_absolute_error(
            y_train, p_train
        ),
        "val_MAE": mean_absolute_error(
            y_val, p_val
        ),
        "val_RMSE": np.sqrt(
            mean_squared_error(y_val, p_val)
        ),
        "bias": np.mean(
            np.asarray(p_val) - y_val.to_numpy()
        )
    })

search_results = pd.DataFrame(
    search_results
).sort_values("val_MAE")

print("\nTOP 10 XGBOOST CONFIGURATIONS:")
print(
    search_results.head(10)
    .round(2)
    .to_string(index=False)
)


# ==========================================
# EXPERIMENT 5: ADAPTIVE GROWTH MODELS
# ==========================================

adaptive_train = train["lag_364_x_yoy"]
adaptive_val = val["lag_364_x_yoy"]

# Target: deviation from adaptive baseline
r_train = np.log(
    y_train / adaptive_train
)

# Relative predictors
Xtr_adaptive = ridge_features(train)

Xva_adaptive = ridge_features(val).reindex(
    columns=Xtr_adaptive.columns,
    fill_value=0
)

# Recency weights
age = (
    train["date"].max() - train["date"]
).dt.days.to_numpy()

adaptive_results = []
adaptive_models = {}
adaptive_predictions = {}

def record_adaptive(name, model, p_train, p_val):

    adaptive_models[name] = model
    adaptive_predictions[name] = p_val

    adaptive_results.append({
        "model": name,
        "train_MAE": mean_absolute_error(
            y_train, p_train
        ),
        "val_MAE": mean_absolute_error(
            y_val, p_val
        ),
        "val_RMSE": np.sqrt(
            mean_squared_error(y_val, p_val)
        ),
        "bias": np.mean(p_val - y_val)
    })

# Adaptive baseline
record_adaptive(
    "Adaptive baseline",
    None,
    adaptive_train,
    adaptive_val
)

# Ridge and XGBoost with recency weighting
for half_life in [None, 365, 180, 90]:

    weights = (
        np.ones(len(train))
        if half_life is None
        else 0.5 ** (age / half_life)
    )

    weights = weights / weights.mean()

    for alpha in [1, 10, 100]:

        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=alpha)
        )

        model.fit(
            Xtr_adaptive,
            r_train,
            ridge__sample_weight=weights
        )

        p_train = adaptive_train * np.exp(
            model.predict(Xtr_adaptive)
        )

        p_val = adaptive_val * np.exp(
            model.predict(Xva_adaptive)
        )

        record_adaptive(
            f"Ridge a={alpha}, HL={half_life}",
            model, p_train, p_val
        )

    for depth in [1, 2]:

        model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=150,
            max_depth=depth,
            learning_rate=0.03,
            reg_lambda=50,
            subsample=0.8,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=4
        )

        model.fit(
            Xtr_adaptive,
            r_train,
            sample_weight=weights
        )

        p_train = adaptive_train * np.exp(
            model.predict(Xtr_adaptive)
        )

        p_val = adaptive_val * np.exp(
            model.predict(Xva_adaptive)
        )

        record_adaptive(
            f"XGB d={depth}, HL={half_life}",
            model, p_train, p_val
        )

adaptive_results = pd.DataFrame(
    adaptive_results
).sort_values("val_MAE")

print("\nADAPTIVE MODEL RESULTS:")
print(
    adaptive_results.round(2)
    .to_string(index=False))


# ==========================================
# EXPERIMENT 6: ENSEMBLE OPTIMIZATION
# ==========================================

p_xgb = np.asarray(
    adaptive_predictions["XGB d=2, HL=None"]
)

p_ridge = np.asarray(
    adaptive_predictions["Ridge a=100, HL=365"]
)

p_base = baseline.to_numpy()

ensemble_results = []

# Search weights in increments of 5%
for i in range(21):
    for j in range(21 - i):

        w_xgb = i / 20
        w_ridge = j / 20
        w_base = (20 - i - j) / 20

        p_ensemble = (
            w_xgb * p_xgb
            + w_ridge * p_ridge
            + w_base * p_base
        )

        ensemble_results.append({
            "XGB": w_xgb,
            "Ridge": w_ridge,
            "Baseline": w_base,
            "MAE": mean_absolute_error(
                y_val, p_ensemble
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_val, p_ensemble
                )
            ),
            "bias": np.mean(
                p_ensemble - y_val.to_numpy()
            )
        })

ensemble_results = pd.DataFrame(
    ensemble_results
).sort_values("MAE")

print("\nTOP 10 ENSEMBLES:")
print(
    ensemble_results.head(10)
    .round(2)
    .to_string(index=False)
)

# Compare forecast error correlations
errors = pd.DataFrame({
    "XGB": p_xgb - y_val.to_numpy(),
    "Ridge": p_ridge - y_val.to_numpy(),
    "Baseline": p_base - y_val.to_numpy()
})

print("\nERROR CORRELATIONS:")
print(errors.corr().round(3))

# Equal-weight benchmark
p_equal = (p_xgb + p_ridge + p_base) / 3

print("\nEQUAL-WEIGHT ENSEMBLE:")
print(f"MAE: {mean_absolute_error(y_val, p_equal):,.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_val, p_equal)):,.2f}")
print(f"Bias: {np.mean(p_equal - y_val.to_numpy()):,.2f}")


# ==========================================
# FINAL TEST EVALUATION
# ==========================================

test = df[df["split"] == "test"].copy()

y_test = test["count"]

Xte_adaptive = ridge_features(test).reindex(
    columns=Xtr_adaptive.columns,
    fill_value=0
)

# Retrieve frozen models
final_xgb = adaptive_models["XGB d=2, HL=None"]
final_ridge = adaptive_models["Ridge a=100, HL=365"]

# Seasonal and adaptive baselines
test_base = test["lag_364"].to_numpy()
test_adaptive = test["lag_364_x_yoy"].to_numpy()

# Original assigned XGBoost
test_original_xgb = model_xgb.predict(
    test[features_original]
)

# Adaptive models
test_xgb = test_adaptive * np.exp(
    final_xgb.predict(Xte_adaptive)
)

test_ridge = test_adaptive * np.exp(
    final_ridge.predict(Xte_adaptive)
)

# Frozen ensemble weights
test_ensemble = (
    0.40 * test_ridge
    + 0.60 * test_base
)

test_equal = (
    test_xgb + test_ridge + test_base
) / 3

test_predictions = {
    "Seasonal baseline": test_base,
    "Adaptive baseline": test_adaptive,
    "Original XGB": test_original_xgb,
    "Adaptive XGB": test_xgb,
    "Adaptive Ridge": test_ridge,
    "Optimized ensemble": test_ensemble,
    "Equal-weight ensemble": test_equal
}

test_results = []

for name, p in test_predictions.items():

    test_results.append({
        "model": name,
        "MAE": mean_absolute_error(y_test, p),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, p)
        ),
        "bias": np.mean(p - y_test.to_numpy())
    })

test_results = pd.DataFrame(
    test_results
).sort_values("MAE")

print("\nFINAL TEST RESULTS:")
print(
    test_results.round(2)
    .to_string(index=False)
)


# ==========================================
# EXPORT FINAL PREDICTIONS
# ==========================================

val_predictions = {
    "Seasonal baseline": p_base,
    "Adaptive baseline": adaptive_val,
    "Original XGB": pred_val,
    "Adaptive XGB": p_xgb,
    "Adaptive Ridge": p_ridge,
    "Optimized ensemble": (
        0.40 * p_ridge + 0.60 * p_base
    ),
    "Equal-weight ensemble": p_equal
}

export_names = {
    "Seasonal baseline": "seasonal_baseline",
    "Adaptive baseline": "adaptive_baseline",
    "Original XGB": "xgb_original",
    "Adaptive XGB": "xgb_adaptive",
    "Adaptive Ridge": "ridge_adaptive",
    "Optimized ensemble": "ensemble",
    "Equal-weight ensemble": "ensemble_equal"
}

all_exports = []

for name, file_name in export_names.items():

    parts = []

    for data, predictions in [
        (val, val_predictions[name]),
        (test, test_predictions[name])
    ]:

        out = data[["date", "split", "count"]].copy()

        out["predicted_count"] = np.asarray(
            predictions
        )

        out["signed_error"] = (
            out["predicted_count"] - out["count"]
        )

        parts.append(out)

    result = pd.concat(
        parts, ignore_index=True
    )

    result.to_csv(
        f"pred_{file_name}.csv",
        index=False
    )

    result["model"] = file_name
    all_exports.append(result)

pd.concat(
    all_exports, ignore_index=True
).to_csv(
    "eva_all_predictions.csv",
    index=False
)

# Export validation and test metrics
metrics = []

for split_name, actual, predictions in [
    ("validation", y_val, val_predictions),
    ("test", y_test, test_predictions)
]:

    for name, p in predictions.items():

        metrics.append({
            "model": name,
            "split": split_name,
            "MAE": mean_absolute_error(actual, p),
            "RMSE": np.sqrt(
                mean_squared_error(actual, p)
            ),
            "bias": np.mean(
                np.asarray(p) - actual.to_numpy()
            )
        })

pd.DataFrame(metrics).to_csv(
    "eva_model_metrics.csv",
    index=False
)

# Export feature importance
for name, model, features in [
    ("original", model_xgb, features_original),
    ("adaptive", final_xgb, Xtr_adaptive.columns)
]:

    pd.Series(
        model.feature_importances_,
        index=features,
        name="gain_importance"
    ).sort_values(
        ascending=False
    ).to_csv(
        f"xgb_{name}_importance.csv",
        index_label="feature"
    )

# Original requested deliverable
pd.read_csv(
    "pred_xgb_original.csv"
).to_csv(
    "pred_xgb.csv",
    index=False
)

print("\nEXPORT COMPLETE")
print("Rows per model:", len(val) + len(test))
print("Models exported:", len(export_names))
