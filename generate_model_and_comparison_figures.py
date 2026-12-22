"""
Generate report-ready TSA model-comparison figures and tables.

Outputs:
    model_comparison_outputs/
        model_comparison_figure.png
        model_comparison_figure.pdf
        count_accuracy_table.png
        count_accuracy_table.pdf
        probability_accuracy_table.png
        probability_accuracy_table.pdf
        count_accuracy.csv
        probability_accuracy.csv
        matched_contracts.csv
        model_name_guide.csv
        MODEL_NAME_GUIDE.md
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1. PINNED INPUTS
# ---------------------------------------------------------------------

RAW_REPO = "https://raw.githubusercontent.com/jewles-0/marketchallenge"

EVA_COMMIT = "106d2951cabeb2b61978e9371ea1fe4b39b83570"
QUOTES_COMMIT = "50065f50c3ba37e66609a33e9b04dec14b40130a"
HISTORY_COMMIT = "e229bf92e44ec4d63e07db24504d3cf77932c81b"
VERA_COMMIT = "bffe558bdb64bca54f2009548818513a595fe86b"

SOURCES = {
    "stored_metrics":
        f"{RAW_REPO}/{EVA_COMMIT}/eva_model_metrics.csv",

    "weighted_ensemble":
        f"{RAW_REPO}/{EVA_COMMIT}/pred_ensemble.csv",

    "growth_adjusted_baseline":
        f"{RAW_REPO}/{EVA_COMMIT}/pred_adaptive_baseline.csv",

    "seasonal_baseline":
        f"{RAW_REPO}/{EVA_COMMIT}/pred_seasonal_baseline.csv",

    "noon_quotes":
        f"{RAW_REPO}/{QUOTES_COMMIT}/"
        "confidence_thresholds/daily_noon_quotes.csv",

    "kalshi_history":
        f"{RAW_REPO}/{HISTORY_COMMIT}/kalshi_history.csv",

    "person6_predictions":
        f"{RAW_REPO}/{VERA_COMMIT}/person6_daily_predictions.csv",
}


# ---------------------------------------------------------------------
# 2. GENERIC MODEL-NAMING GUIDE
# ---------------------------------------------------------------------
#
# The report-facing name identifies the general statistical or machine-
# learning method. Person names and internal experiment labels are
# excluded from the report-facing name.
#
# More detailed distinctions, such as whether the target is a raw count
# or residual, are recorded in the guide rather than placed in every
# chart label.
# ---------------------------------------------------------------------

MODEL_NAME_GUIDE = pd.DataFrame(
    [
        {
            "repository_name": "Seasonal baseline",
            "generic_method_name": "Seasonal naïve baseline",
            "method_family": "Baseline forecasting",
            "definition": (
                "Uses the passenger count from 364 days earlier, "
                "preserving the weekday."
            ),
        },
        {
            "repository_name": "Adaptive baseline",
            "generic_method_name": "Growth-adjusted seasonal baseline",
            "method_family": "Baseline forecasting",
            "definition": (
                "Multiplies the 364-day seasonal forecast by the "
                "trailing 28-day year-over-year growth ratio."
            ),
        },
        {
            "repository_name": "Original XGB",
            "generic_method_name": "Gradient-boosted decision trees",
            "method_family": "Tree-based machine learning",
            "definition": (
                "Uses XGBoost to predict raw passenger counts from "
                "calendar, holiday, and lag features."
            ),
        },
        {
            "repository_name": "Adaptive XGB",
            "generic_method_name": (
                "Residual gradient-boosted decision trees"
            ),
            "method_family": "Tree-based machine learning",
            "definition": (
                "Uses XGBoost to estimate a multiplicative correction "
                "to the growth-adjusted seasonal baseline."
            ),
        },
        {
            "repository_name": "Adaptive Ridge",
            "generic_method_name": "Ridge regression",
            "method_family": "Regularized linear regression",
            "definition": (
                "Uses recency-weighted Ridge regression to estimate a "
                "log residual around the growth-adjusted baseline."
            ),
        },
        {
            "repository_name": "Optimized ensemble",
            "generic_method_name": "Validation-weighted ensemble",
            "method_family": "Ensemble learning",
            "definition": (
                "Validation-selected weighted average: 60% seasonal "
                "naïve baseline and 40% Ridge regression forecast."
            ),
        },
        {
            "repository_name": "Equal-weight ensemble",
            "generic_method_name": "Equal-weight ensemble",
            "method_family": "Ensemble learning",
            "definition": (
                "Arithmetic mean of the seasonal baseline, Ridge "
                "regression, and residual gradient-boosted tree forecasts."
            ),
        },
        {
            "repository_name": "growth_reg",
            "generic_method_name": "Multiple linear regression (OLS)",
            "method_family": "Linear regression",
            "definition": (
                "No-intercept OLS model for log year-over-year growth "
                "using recent growth and holiday-shift indicators."
            ),
        },
        {
            "repository_name": "Kalshi midpoint",
            "generic_method_name": (
                "Market-implied probability benchmark"
            ),
            "method_family": "Market benchmark",
            "definition": (
                "Uses the midpoint of the observed YES bid and ask. "
                "This is a benchmark, not a fitted model."
            ),
        },
    ]
)

GENERIC_NAMES = dict(
    zip(
        MODEL_NAME_GUIDE["repository_name"],
        MODEL_NAME_GUIDE["generic_method_name"],
    )
)


# ---------------------------------------------------------------------
# 3. OUTPUT SETTINGS
# ---------------------------------------------------------------------

OUTPUT_DIR = Path("model_comparison_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 120,
    }
)


# ---------------------------------------------------------------------
# 4. LOAD DATA
# ---------------------------------------------------------------------

def load_inputs():
    print("Downloading pinned input files...")

    data = {
        name: pd.read_csv(url)
        for name, url in SOURCES.items()
    }

    print("Finished downloading inputs.")
    return data


# ---------------------------------------------------------------------
# 5. PASSENGER-COUNT ACCURACY
# ---------------------------------------------------------------------

def calculate_count_metrics(predictions):
    test = predictions.loc[
        predictions["split"].eq("test")
    ].copy()

    actual = pd.to_numeric(test["count"], errors="raise")
    predicted = pd.to_numeric(
        test["predicted_count"], errors="raise"
    )

    error = predicted - actual

    return {
        "test_dates": len(test),
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
    }


def build_count_accuracy_table(data):
    specifications = [
        (
            "Optimized ensemble",
            "weighted_ensemble",
        ),
        (
            "Adaptive baseline",
            "growth_adjusted_baseline",
        ),
        (
            "Seasonal baseline",
            "seasonal_baseline",
        ),
    ]

    rows = []

    for repository_name, input_name in specifications:
        metrics = calculate_count_metrics(data[input_name])

        rows.append(
            {
                "repository_name": repository_name,
                "method": GENERIC_NAMES[repository_name],
                **metrics,
            }
        )

    result = pd.DataFrame(rows)

    # Check the recalculation against the stored metrics.
    stored = data["stored_metrics"].copy()
    stored = stored.loc[stored["split"].eq("test")]
    stored = stored.set_index("model")

    for row in result.itertuples(index=False):
        if row.repository_name not in stored.index:
            print(
                f"WARNING: {row.repository_name} is missing "
                "from eva_model_metrics.csv"
            )
            continue

        stored_mae = float(
            stored.loc[row.repository_name, "MAE"]
        )
        stored_rmse = float(
            stored.loc[row.repository_name, "RMSE"]
        )

        if not np.isclose(
            row.MAE, stored_mae, rtol=0, atol=1e-6
        ):
            print(
                f"WARNING: MAE differs for "
                f"{row.repository_name}"
            )

        if not np.isclose(
            row.RMSE, stored_rmse, rtol=0, atol=1e-6
        ):
            print(
                f"WARNING: RMSE differs for "
                f"{row.repository_name}"
            )

    return result


# ---------------------------------------------------------------------
# 6. CONTRACT-PROBABILITY ACCURACY
# ---------------------------------------------------------------------

def prepare_forecast_file(frame):
    result = frame[
        ["date", "count", "predicted_count"]
    ].copy()

    result["date"] = pd.to_datetime(result["date"])
    result["count"] = pd.to_numeric(
        result["count"], errors="coerce"
    )
    result["predicted_count"] = pd.to_numeric(
        result["predicted_count"], errors="coerce"
    )

    result = result.dropna()
    result = result.sort_values("date")

    if result["date"].duplicated().any():
        raise ValueError(
            "A forecast file contains duplicate dates."
        )

    return result


def build_quote_panel(data):
    quotes = data["noon_quotes"].copy()
    history = data["kalshi_history"].copy()

    if history["ticker"].duplicated().any():
        raise ValueError(
            "kalshi_history.csv contains duplicate tickers."
        )

    quotes = quotes.rename(
        columns={"result": "quote_result"}
    )

    history = history.rename(
        columns={"result": "settled_result"}
    )

    history_columns = [
        "ticker",
        "target_date",
        "threshold",
        "close_time",
        "settled_result",
        "settled_value",
        "settlement_ts",
    ]

    panel = quotes.merge(
        history[history_columns],
        on="ticker",
        how="left",
        validate="many_to_one",
    )

    panel["age_minutes"] = pd.to_numeric(
        panel["age_minutes"], errors="coerce"
    )
    panel["bid"] = pd.to_numeric(
        panel["bid"], errors="coerce"
    )
    panel["ask"] = pd.to_numeric(
        panel["ask"], errors="coerce"
    )
    panel["strike"] = pd.to_numeric(
        panel["threshold"], errors="coerce"
    )

    panel["target_date"] = pd.to_datetime(
        panel["target_date"], errors="coerce"
    )

    panel["close_ts"] = pd.to_datetime(
        panel["close_time"],
        utc=True,
        errors="coerce",
    )

    # The quote file represents noon New York time on the target date.
    panel["observation_ts"] = (
        pd.to_datetime(
            panel["date"].astype(str) + " 12:00"
        )
        .dt.tz_localize("America/New_York")
        .dt.tz_convert("UTC")
    )

    eligible = (
        panel["status"].eq("received")
        & panel["age_minutes"].between(
            0, 120, inclusive="both"
        )
        & panel["bid"].gt(0)
        & panel["bid"].le(panel["ask"])
        & panel["ask"].lt(1)
        & panel["observation_ts"].lt(
            panel["close_ts"]
        )
        & panel["settled_result"].isin(
            ["yes", "no"]
        )
    )

    panel = panel.loc[eligible].copy()

    panel["outcome"] = (
        panel["settled_result"].eq("yes").astype(int)
    )

    panel["market_probability"] = (
        panel["bid"] + panel["ask"]
    ) / 2

    return panel


def simulate_yes_probability(
    target_date,
    strike,
    forecasts,
):
    target_forecast = forecasts.loc[
        forecasts["date"].eq(target_date),
        "predicted_count",
    ]

    if len(target_forecast) != 1:
        raise ValueError(
            f"Expected one forecast for "
            f"{target_date.date()}, found "
            f"{len(target_forecast)}."
        )

    # Historical information must be dated no later than
    # target minus eight calendar days.
    cutoff = target_date - pd.Timedelta(days=8)

    historical = forecasts.loc[
        forecasts["date"].le(cutoff)
        & forecasts["predicted_count"].ne(0)
    ].copy()

    ratios = (
        historical["count"]
        / historical["predicted_count"]
    )

    ratios = ratios.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if ratios.empty:
        raise ValueError(
            f"No historical ratios are available for "
            f"{target_date.date()}."
        )

    simulated_counts = (
        float(target_forecast.iloc[0])
        * ratios.to_numpy()
    )

    probability = np.mean(
        simulated_counts >= strike
    )

    probability = float(
        np.clip(probability, 0.01, 0.99)
    )

    return probability, len(ratios)


def build_probability_accuracy_table(data):
    full_panel = build_quote_panel(data)

    eligible_before_matching = len(full_panel)
    eligible_dates_before_matching = (
        full_panel["target_date"].nunique()
    )

    vera = data["person6_predictions"].loc[
        data["person6_predictions"]["model"].eq(
            "growth_reg"
        )
    ].copy()

    forecasts = {
        "ensemble_probability":
            prepare_forecast_file(
                data["weighted_ensemble"]
            ),

        "regression_probability":
            prepare_forecast_file(vera),

        "baseline_probability":
            prepare_forecast_file(
                data["growth_adjusted_baseline"]
            ),
    }

    common_dates = set.intersection(
        *[
            set(frame["date"])
            for frame in forecasts.values()
        ]
    )

    unmatched_dates = sorted(
        set(full_panel["target_date"])
        - common_dates
    )

    panel = full_panel.loc[
        full_panel["target_date"].isin(
            common_dates
        )
    ].copy()

    for probability_column, forecast_frame in (
        forecasts.items()
    ):
        calculated = panel.apply(
            lambda row: simulate_yes_probability(
                target_date=row["target_date"],
                strike=row["strike"],
                forecasts=forecast_frame,
            ),
            axis=1,
        )

        panel[probability_column] = [
            item[0] for item in calculated
        ]

        ratio_column = probability_column.replace(
            "probability", "historical_ratio_count"
        )

        panel[ratio_column] = [
            item[1] for item in calculated
        ]

    specifications = [
        (
            "Kalshi midpoint",
            "market_probability",
        ),
        (
            "Optimized ensemble",
            "ensemble_probability",
        ),
        (
            "growth_reg",
            "regression_probability",
        ),
        (
            "Adaptive baseline",
            "baseline_probability",
        ),
    ]

    rows = []

    for repository_name, probability_column in (
        specifications
    ):
        brier = np.mean(
            (
                panel[probability_column]
                - panel["outcome"]
            )
            ** 2
        )

        rows.append(
            {
                "repository_name": repository_name,
                "method": GENERIC_NAMES[
                    repository_name
                ],
                "contracts": len(panel),
                "target_dates":
                    panel["target_date"].nunique(),
                "Brier_score": brier,
            }
        )

    ratio_columns = [
        column
        for column in panel.columns
        if column.endswith(
            "historical_ratio_count"
        )
    ]

    diagnostics = {
        "total_quote_rows":
            len(data["noon_quotes"]),

        "eligible_contracts_before_matching":
            eligible_before_matching,

        "eligible_dates_before_matching":
            eligible_dates_before_matching,

        "matched_contracts":
            len(panel),

        "matched_dates":
            panel["target_date"].nunique(),

        "unmatched_dates": [
            date.strftime("%Y-%m-%d")
            for date in unmatched_dates
        ],

        "minimum_historical_ratio_count":
            int(
                panel[ratio_columns]
                .min()
                .min()
            ),

        "maximum_historical_ratio_count":
            int(
                panel[ratio_columns]
                .max()
                .max()
            ),
    }

    return pd.DataFrame(rows), panel, diagnostics


# ---------------------------------------------------------------------
# 7. FIGURE HELPERS
# ---------------------------------------------------------------------

def clean_axis(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(
        axis="x",
        alpha=0.20,
        linewidth=0.8,
    )
    axis.set_axisbelow(True)


def save_visual_table(
    display_frame,
    filename,
    title,
    column_widths=None,
):
    rows = len(display_frame)

    height = max(2.2, 0.55 * rows + 1.5)

    fig, axis = plt.subplots(
        figsize=(10, height)
    )
    axis.axis("off")
    axis.set_title(
        title,
        loc="left",
        pad=14,
        fontweight="bold",
    )

    table = axis.table(
        cellText=display_frame.values,
        colLabels=display_frame.columns,
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=column_widths,
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.55)

    for (row, column), cell in (
        table.get_celld().items()
    ):
        cell.set_linewidth(0.5)
        cell.set_edgecolor("#C7C7C7")

        if row == 0:
            cell.set_facecolor("#D9E2F3")
            cell.set_text_props(
                weight="bold"
            )
        else:
            cell.set_facecolor(
                "#FFFFFF"
                if row % 2
                else "#F3F3F3"
            )

        if column > 0:
            cell.get_text().set_ha("right")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def create_combined_figure(
    count_accuracy,
    probability_accuracy,
):
    fig, (axis1, axis2) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    # Panel A: count accuracy
    y = np.arange(len(count_accuracy))
    bar_height = 0.32

    mae_bars = axis1.barh(
        y - bar_height / 2,
        count_accuracy["MAE"] / 1000,
        height=bar_height,
        label="MAE",
        color="#4472C4",
    )

    rmse_bars = axis1.barh(
        y + bar_height / 2,
        count_accuracy["RMSE"] / 1000,
        height=bar_height,
        label="RMSE",
        color="#ED7D31",
    )

    axis1.set_yticks(
        y,
        count_accuracy["method"],
    )
    axis1.invert_yaxis()

    axis1.set_xlabel(
        "Error (thousands of passengers)"
    )
    axis1.set_title(
        "A. Passenger-count accuracy\n"
        "(343 held-out dates)",
        loc="left",
        fontweight="bold",
    )
    axis1.legend(frameon=False)

    axis1.bar_label(
        mae_bars,
        fmt="%.1f",
        padding=3,
        fontsize=8,
    )
    axis1.bar_label(
        rmse_bars,
        fmt="%.1f",
        padding=3,
        fontsize=8,
    )

    clean_axis(axis1)

    # Panel B: probability accuracy
    colors = [
        "#4472C4",
        "#A5A5A5",
        "#A5A5A5",
        "#A5A5A5",
    ]

    bars = axis2.barh(
        np.arange(
            len(probability_accuracy)
        ),
        probability_accuracy["Brier_score"],
        color=colors,
    )

    axis2.set_yticks(
        np.arange(
            len(probability_accuracy)
        ),
        probability_accuracy["method"],
    )
    axis2.invert_yaxis()

    axis2.set_xlabel(
        "Brier score (lower is better)"
    )
    axis2.set_title(
        "B. Contract probability accuracy\n"
        "(264 contracts across 56 dates)",
        loc="left",
        fontweight="bold",
    )

    axis2.bar_label(
        bars,
        fmt="%.4f",
        padding=3,
        fontsize=8,
    )

    clean_axis(axis2)

    fig.suptitle(
        "Held-out TSA model comparison",
        fontweight="bold",
        fontsize=14,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "model_comparison_figure.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR
        / "model_comparison_figure.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------------------
# 8. MODEL-NAMING GUIDE
# ---------------------------------------------------------------------

def write_model_name_guide():
    MODEL_NAME_GUIDE.to_csv(
        OUTPUT_DIR / "model_name_guide.csv",
        index=False,
    )

    lines = [
        "# Model Naming Guide",
        "",
        "Use the model's general statistical or "
        "machine-learning method as the report-facing name.",
        "",
        "## Naming rules",
        "",
        "1. Identify the core method family: baseline, "
        "linear regression, Ridge regression, "
        "gradient-boosted trees, ensemble, or market benchmark.",
        "2. Add a modifier only when two models use the same "
        "method but different targets, such as `residual`.",
        "3. Do not use a teammate's name as the model name.",
        "4. Do not place hyperparameters in the display name; "
        "record them in the method description.",
        "5. Label Kalshi as a market benchmark rather than "
        "as a fitted model.",
        "",
        "## Approved names",
        "",
        "| Repository name | Generic method name | "
        "Method family | Definition |",
        "|---|---|---|---|",
    ]

    for row in MODEL_NAME_GUIDE.itertuples(
        index=False
    ):
        lines.append(
            f"| {row.repository_name} "
            f"| {row.generic_method_name} "
            f"| {row.method_family} "
            f"| {row.definition} |"
        )

    lines.extend(
        [
            "",
            "Shorter labels may be used on figure axes, "
            "but the caption or surrounding text should "
            "use the approved generic method name.",
            "",
        ]
    )

    (
        OUTPUT_DIR / "MODEL_NAME_GUIDE.md"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------
# 9. MAIN
# ---------------------------------------------------------------------

def main():
    data = load_inputs()

    count_accuracy = build_count_accuracy_table(
        data
    )

    (
        probability_accuracy,
        matched_contracts,
        diagnostics,
    ) = build_probability_accuracy_table(data)

    # Save exact numeric tables.
    count_accuracy.to_csv(
        OUTPUT_DIR / "count_accuracy.csv",
        index=False,
    )

    probability_accuracy.to_csv(
        OUTPUT_DIR / "probability_accuracy.csv",
        index=False,
    )

    matched_contracts.to_csv(
        OUTPUT_DIR / "matched_contracts.csv",
        index=False,
    )

    write_model_name_guide()

    # Create the main two-panel comparison figure.
    create_combined_figure(
        count_accuracy,
        probability_accuracy,
    )

    # Create visual count-accuracy table.
    count_display = count_accuracy[
        ["method", "test_dates", "MAE", "RMSE"]
    ].copy()

    count_display.columns = [
        "Method",
        "Test dates",
        "MAE",
        "RMSE",
    ]

    count_display["MAE"] = (
        count_display["MAE"]
        .map(lambda value: f"{value:,.0f}")
    )

    count_display["RMSE"] = (
        count_display["RMSE"]
        .map(lambda value: f"{value:,.0f}")
    )

    save_visual_table(
        count_display,
        filename="count_accuracy_table",
        title=(
            "Passenger-count accuracy "
            "(lower is better)"
        ),
        column_widths=[
            0.48,
            0.14,
            0.16,
            0.16,
        ],
    )

    # Create visual Brier-score table.
    probability_display = (
        probability_accuracy[
            [
                "method",
                "contracts",
                "target_dates",
                "Brier_score",
            ]
        ].copy()
    )

    probability_display.columns = [
        "Method",
        "Contracts",
        "Dates",
        "Brier score",
    ]

    probability_display["Brier score"] = (
        probability_display[
            "Brier score"
        ].map(lambda value: f"{value:.4f}")
    )

    save_visual_table(
        probability_display,
        filename="probability_accuracy_table",
        title=(
            "Contract probability accuracy "
            "(lower is better)"
        ),
        column_widths=[
            0.55,
            0.13,
            0.12,
            0.16,
        ],
    )

    print("\nPASSENGER-COUNT ACCURACY")
    print(
        count_accuracy[
            ["method", "test_dates", "MAE", "RMSE"]
        ].to_string(index=False)
    )

    print("\nCONTRACT PROBABILITY ACCURACY")
    print(
        probability_accuracy[
            [
                "method",
                "contracts",
                "target_dates",
                "Brier_score",
            ]
        ].to_string(index=False)
    )

    print("\nDIAGNOSTICS")
    for name, value in diagnostics.items():
        print(f"{name}: {value}")

    print(
        "\nInterpretation note: this is a "
        "retrospective comparison of quoted "
        "bid-ask midpoints, not a test of "
        "achievable fills."
    )

    print(
        f"\nAll outputs were written to: "
        f"{OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()