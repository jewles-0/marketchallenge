#!/usr/bin/env python3
"""
Create report-ready validation tables for the strict >96% midpoint strategy.

Run from the repository root:

    python confidence_thresholds/create_96_validation.py

The script first reruns the existing frozen-data confidence-threshold
audit and then creates:

    confidence_thresholds/results/
        validation_96_summary.csv
        threshold_cutoff_comparison.csv
        selection_buyability_audit.csv

        table1_validation_summary.png
        table1_validation_summary.pdf

        table2_cutoff_comparison.png
        table2_cutoff_comparison.pdf

        table3_selection_buyability_audit.png
        table3_selection_buyability_audit.pdf

        validation_tables_combined.pdf
        validation_report_notes.md
"""

from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "results"

ANALYSIS_SCRIPT = SCRIPT_DIR / "analyze_confidence.py"
SUMMARY_FILE = RESULTS_DIR / "threshold_summary.csv"
SELECTED_FILE = RESULTS_DIR / "selected_events.csv"

THRESHOLD = 0.96

TESTED_THRESHOLDS = [
    0.90,
    0.92,
    0.94,
    0.95,
    0.96,
    0.97,
    0.98,
    0.985,
    0.99,
]

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


# ---------------------------------------------------------------------
# Rerun the original historical audit
# ---------------------------------------------------------------------

def rerun_historical_audit():
    """Regenerate all existing confidence-threshold results."""

    if not ANALYSIS_SCRIPT.exists():
        raise FileNotFoundError(
            f"Could not find {ANALYSIS_SCRIPT}"
        )

    print(
        "Rerunning the original "
        "confidence-threshold audit..."
    )

    subprocess.run(
        [
            sys.executable,
            str(ANALYSIS_SCRIPT),
        ],
        cwd=REPO_ROOT,
        check=True,
    )

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"The audit did not create {SUMMARY_FILE}"
        )

    if not SELECTED_FILE.exists():
        raise FileNotFoundError(
            f"The audit did not create {SELECTED_FILE}"
        )


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def threshold_match(
    series,
    threshold,
):
    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    return np.isclose(
        numeric,
        threshold,
        rtol=0,
        atol=1e-10,
    )


def get_summary_row(
    summary,
    period,
    quote_filter,
    threshold=THRESHOLD,
):
    """Return one threshold-summary row."""

    match = summary.loc[
        summary["period"].eq(period)
        & summary["quote_filter"].eq(
            quote_filter
        )
        & threshold_match(
            summary["threshold"],
            threshold,
        )
    ].copy()

    if len(match) != 1:
        raise ValueError(
            f"Expected one row for {period}, "
            f"{quote_filter}, threshold={threshold}; "
            f"found {len(match)}."
        )

    return match.iloc[0]


def selected_rows(
    selected,
    periods,
    quote_filter,
    threshold=THRESHOLD,
):
    """Return selected-event rows for one rule."""

    return selected.loc[
        selected["period"].isin(
            periods
        )
        & selected["quote_filter"].eq(
            quote_filter
        )
        & threshold_match(
            selected["threshold"],
            threshold,
        )
    ].copy()


def string_boolean_true(series):
    """Handle Boolean columns whether read as bools or strings."""

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .eq("true")
    )


def display_integer(value):
    if pd.isna(value):
        return "—"

    return f"{int(value):,}"


def display_decimal(
    value,
    places=5,
):
    if pd.isna(value):
        return "—"

    return f"{float(value):.{places}f}"


def display_percentage(
    value,
    places=2,
):
    if pd.isna(value):
        return "—"

    return f"{100 * float(value):.{places}f}%"


def display_threshold(value):
    percentage = 100 * float(value)

    if percentage.is_integer():
        return f">{percentage:.0f}%"

    return f">{percentage:.1f}%"


def save_figure(
    fig,
    basename,
):
    """Save one figure as both PNG and PDF."""

    png_path = (
        RESULTS_DIR
        / f"{basename}.png"
    )

    pdf_path = (
        RESULTS_DIR
        / f"{basename}.pdf"
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    print(
        f"Created {png_path}"
    )

    print(
        f"Created {pdf_path}"
    )


# ---------------------------------------------------------------------
# Table 1 data: selected-event validation results
# ---------------------------------------------------------------------

def format_validation_row(
    source,
    sample,
    sample_type,
):
    selected_events = int(
        source["selected_events"]
    )

    incorrect = int(
        source["wrong_selections"]
    )

    correct = (
        selected_events
        - incorrect
    )

    return {
        "sample":
            sample,

        "sample_type":
            sample_type,

        "total_events":
            int(
                source["total_events"]
            ),

        "selected_events":
            selected_events,

        "correct_selections":
            correct,

        "incorrect_selections":
            incorrect,

        "observed_win_rate":
            (
                correct
                / selected_events
                if selected_events > 0
                else np.nan
            ),

        "mean_midpoint_confidence":
            float(
                source["mean_confidence"]
            ),

        "midpoint_brier":
            float(
                source[
                    "realized_raw_brier"
                ]
            ),

        "rounded_100_brier":
            float(
                source[
                    "realized_rounded_brier"
                ]
            ),

        "expected_midpoint_brier":
            float(
                source[
                    (
                        "midpoint_assumed_"
                        "expected_raw_brier"
                    )
                ]
            ),

        "expected_rounded_100_brier":
            float(
                source[
                    (
                        "midpoint_assumed_"
                        "expected_rounded_brier"
                    )
                ]
            ),
    }


def selected_weighted_average(
    rows,
    column,
):
    weights = np.array(
        [
            row["selected_events"]
            for row in rows
        ],
        dtype=float,
    )

    values = np.array(
        [
            row[column]
            for row in rows
        ],
        dtype=float,
    )

    return float(
        np.average(
            values,
            weights=weights,
        )
    )


def build_validation_summary(
    summary,
):
    """Build selected-event validation and evaluation results."""

    weekly_2025 = format_validation_row(
        source=get_summary_row(
            summary=summary,
            period=(
                "weekly_2025_validation"
            ),
            quote_filter=(
                "interior_age_unknown"
            ),
        ),
        sample=(
            "2025 weekly validation"
        ),
        sample_type="Validation",
    )

    weekly_2026 = format_validation_row(
        source=get_summary_row(
            summary=summary,
            period=(
                "weekly_2026_evaluation"
            ),
            quote_filter=(
                "interior_age_unknown"
            ),
        ),
        sample=(
            "2026 weekly evaluation"
        ),
        sample_type="Evaluation",
    )

    daily_2026 = format_validation_row(
        source=get_summary_row(
            summary=summary,
            period=(
                "daily_2026_exploratory"
            ),
            quote_filter=(
                "interior_age120"
            ),
        ),
        sample=(
            "2026 daily exploratory"
        ),
        sample_type="Exploratory",
    )

    weekly_rows = [
        weekly_2025,
        weekly_2026,
    ]

    combined_selected = sum(
        row["selected_events"]
        for row in weekly_rows
    )

    combined_correct = sum(
        row["correct_selections"]
        for row in weekly_rows
    )

    combined_incorrect = sum(
        row["incorrect_selections"]
        for row in weekly_rows
    )

    combined_weekly = {
        "sample":
            "Combined weekly sample",

        "sample_type":
            "Combined",

        "total_events":
            sum(
                row["total_events"]
                for row in weekly_rows
            ),

        "selected_events":
            combined_selected,

        "correct_selections":
            combined_correct,

        "incorrect_selections":
            combined_incorrect,

        "observed_win_rate":
            (
                combined_correct
                / combined_selected
            ),

        "mean_midpoint_confidence":
            selected_weighted_average(
                weekly_rows,
                "mean_midpoint_confidence",
            ),

        "midpoint_brier":
            selected_weighted_average(
                weekly_rows,
                "midpoint_brier",
            ),

        "rounded_100_brier":
            selected_weighted_average(
                weekly_rows,
                "rounded_100_brier",
            ),

        "expected_midpoint_brier":
            selected_weighted_average(
                weekly_rows,
                "expected_midpoint_brier",
            ),

        "expected_rounded_100_brier":
            selected_weighted_average(
                weekly_rows,
                "expected_rounded_100_brier",
            ),
    }

    return pd.DataFrame(
        [
            weekly_2025,
            weekly_2026,
            combined_weekly,
            daily_2026,
        ]
    )


# ---------------------------------------------------------------------
# Table 2 data: cutoff comparison and availability
# ---------------------------------------------------------------------

def weighted_summary_metric(
    rows,
    column,
):
    selected_counts = pd.to_numeric(
        rows["selected_events"],
        errors="coerce",
    ).fillna(0)

    total_selected = int(
        selected_counts.sum()
    )

    if total_selected == 0:
        return np.nan

    metric = pd.to_numeric(
        rows[column],
        errors="coerce",
    )

    valid = (
        selected_counts.gt(0)
        & metric.notna()
    )

    if not valid.any():
        return np.nan

    return float(
        np.average(
            metric.loc[valid],
            weights=selected_counts.loc[
                valid
            ],
        )
    )


def threshold_summary_rows(
    summary,
    periods,
    quote_filter,
    threshold,
):
    return summary.loc[
        summary["period"].isin(
            periods
        )
        & summary["quote_filter"].eq(
            quote_filter
        )
        & threshold_match(
            summary["threshold"],
            threshold,
        )
    ].copy()


def build_cutoff_comparison(
    summary,
):
    """
    Compare event availability and realized results at every cutoff.
    """

    weekly_periods = [
        "weekly_2025_validation",
        "weekly_2026_evaluation",
    ]

    rows = []

    for cutoff in TESTED_THRESHOLDS:
        weekly = threshold_summary_rows(
            summary=summary,
            periods=weekly_periods,
            quote_filter=(
                "interior_age_unknown"
            ),
            threshold=cutoff,
        )

        daily = threshold_summary_rows(
            summary=summary,
            periods=[
                "daily_2026_exploratory"
            ],
            quote_filter=(
                "interior_age120"
            ),
            threshold=cutoff,
        )

        weekly_available = int(
            pd.to_numeric(
                weekly["selected_events"],
                errors="coerce",
            ).fillna(0).sum()
        )

        weekly_incorrect = int(
            pd.to_numeric(
                weekly["wrong_selections"],
                errors="coerce",
            ).fillna(0).sum()
        )

        daily_available = int(
            pd.to_numeric(
                daily["selected_events"],
                errors="coerce",
            ).fillna(0).sum()
        )

        daily_incorrect = int(
            pd.to_numeric(
                daily["wrong_selections"],
                errors="coerce",
            ).fillna(0).sum()
        )

        rows.append(
            {
                "cutoff":
                    cutoff,

                "weekly_available_events":
                    weekly_available,

                "weekly_incorrect_selections":
                    (
                        weekly_incorrect
                        if weekly_available > 0
                        else np.nan
                    ),

                "weekly_midpoint_brier":
                    weighted_summary_metric(
                        weekly,
                        "realized_raw_brier",
                    ),

                "weekly_100_brier":
                    weighted_summary_metric(
                        weekly,
                        (
                            "realized_rounded_"
                            "brier"
                        ),
                    ),

                "daily_available_events":
                    daily_available,

                "daily_incorrect_selections":
                    (
                        daily_incorrect
                        if daily_available > 0
                        else np.nan
                    ),

                "daily_midpoint_brier":
                    weighted_summary_metric(
                        daily,
                        "realized_raw_brier",
                    ),

                "daily_100_brier":
                    weighted_summary_metric(
                        daily,
                        (
                            "realized_rounded_"
                            "brier"
                        ),
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ---------------------------------------------------------------------
# Table 3 data: all contracts vs selected contracts and buyability
# ---------------------------------------------------------------------

def build_one_audit_row(
    summary,
    selected,
    periods,
    quote_filter,
    sample_name,
):
    """
    Compare every qualifying contract with the final one-per-event
    selections.
    """

    summary_rows = []

    for period in periods:
        summary_rows.append(
            get_summary_row(
                summary=summary,
                period=period,
                quote_filter=quote_filter,
                threshold=THRESHOLD,
            )
        )

    summary_frame = pd.DataFrame(
        summary_rows
    )

    chosen = selected_rows(
        selected=selected,
        periods=periods,
        quote_filter=quote_filter,
        threshold=THRESHOLD,
    )

    prices = pd.to_numeric(
        chosen["price"],
        errors="coerce",
    )

    selected_are_buyable = (
        string_boolean_true(
            chosen["buyable"]
        ).all()
    )

    minimum_price = (
        float(prices.min())
        if len(prices) > 0
        else np.nan
    )

    maximum_price = (
        float(prices.max())
        if len(prices) > 0
        else np.nan
    )

    return {
        "sample":
            sample_name,

        "qualifying_quote_observations":
            int(
                pd.to_numeric(
                    summary_frame[
                        "eligible_quotes"
                    ],
                    errors="coerce",
                ).fillna(0).sum()
            ),

        "unique_qualifying_contracts":
            int(
                pd.to_numeric(
                    summary_frame[
                        "eligible_tickers"
                    ],
                    errors="coerce",
                ).fillna(0).sum()
            ),

        "incorrect_qualifying_contracts":
            int(
                pd.to_numeric(
                    summary_frame[
                        "wrong_tickers"
                    ],
                    errors="coerce",
                ).fillna(0).sum()
            ),

        "events_with_wrong_contract":
            int(
                pd.to_numeric(
                    summary_frame[
                        "events_with_wrong_quote"
                    ],
                    errors="coerce",
                ).fillna(0).sum()
            ),

        "selected_events":
            int(
                pd.to_numeric(
                    summary_frame[
                        "selected_events"
                    ],
                    errors="coerce",
                ).fillna(0).sum()
            ),

        "incorrect_selections":
            int(
                pd.to_numeric(
                    summary_frame[
                        "wrong_selections"
                    ],
                    errors="coerce",
                ).fillna(0).sum()
            ),

        "all_selected_quoted_buyable":
            bool(
                selected_are_buyable
            ),

        "minimum_selected_price":
            minimum_price,

        "maximum_selected_price":
            maximum_price,
    }


def build_selection_buyability_audit(
    summary,
    selected,
):
    """Build the contract-level and selected-event audit table."""

    weekly_2025 = (
        build_one_audit_row(
            summary=summary,
            selected=selected,
            periods=[
                "weekly_2025_validation"
            ],
            quote_filter=(
                "interior_age_unknown"
            ),
            sample_name=(
                "2025 weekly validation"
            ),
        )
    )

    weekly_2026 = (
        build_one_audit_row(
            summary=summary,
            selected=selected,
            periods=[
                "weekly_2026_evaluation"
            ],
            quote_filter=(
                "interior_age_unknown"
            ),
            sample_name=(
                "2026 weekly evaluation"
            ),
        )
    )

    combined_weekly = (
        build_one_audit_row(
            summary=summary,
            selected=selected,
            periods=[
                "weekly_2025_validation",
                "weekly_2026_evaluation",
            ],
            quote_filter=(
                "interior_age_unknown"
            ),
            sample_name=(
                "Combined weekly sample"
            ),
        )
    )

    daily = build_one_audit_row(
        summary=summary,
        selected=selected,
        periods=[
            "daily_2026_exploratory"
        ],
        quote_filter=(
            "interior_age120"
        ),
        sample_name=(
            "2026 daily exploratory"
        ),
    )

    return pd.DataFrame(
        [
            weekly_2025,
            weekly_2026,
            combined_weekly,
            daily,
        ]
    )


# ---------------------------------------------------------------------
# Table 1 figure
# ---------------------------------------------------------------------

def make_validation_summary_figure(
    validation,
):
    """Create the main validation table for the report."""

    combined = validation.loc[
        validation["sample"].eq(
            "Combined weekly sample"
        )
    ].iloc[0]

    report_rows = validation.loc[
        validation["sample"].isin(
            [
                "2025 weekly validation",
                "2026 weekly evaluation",
                "2026 daily exploratory",
            ]
        )
    ].copy()

    order = {
        "2025 weekly validation": 0,
        "2026 weekly evaluation": 1,
        "2026 daily exploratory": 2,
    }

    report_rows["order"] = (
        report_rows["sample"].map(
            order
        )
    )

    report_rows = (
        report_rows.sort_values(
            "order"
        )
    )

    display = pd.DataFrame(
        {
            "Sample":
                report_rows["sample"],

            "Qualified\nevents": (
                report_rows[
                    "selected_events"
                ].astype(int).astype(str)
                + "/"
                + report_rows[
                    "total_events"
                ].astype(int).astype(str)
            ),

            "Correct": (
                report_rows[
                    "correct_selections"
                ].astype(int).astype(str)
                + "/"
                + report_rows[
                    "selected_events"
                ].astype(int).astype(str)
            ),

            "Mean\nmidpoint":
                report_rows[
                    "mean_midpoint_confidence"
                ].map(
                    display_percentage
                ),

            "Midpoint\nBrier":
                report_rows[
                    "midpoint_brier"
                ].map(
                    display_decimal
                ),

            "100%\nBrier":
                report_rows[
                    "rounded_100_brier"
                ].map(
                    display_decimal
                ),
        }
    )

    fig = plt.figure(
        figsize=(11, 5.2),
    )

    grid = fig.add_gridspec(
        2,
        1,
        height_ratios=[
            0.9,
            2.6,
        ],
        hspace=0.10,
    )

    summary_axis = fig.add_subplot(
        grid[0]
    )

    table_axis = fig.add_subplot(
        grid[1]
    )

    summary_axis.axis("off")
    table_axis.axis("off")

    fig.text(
        0.04,
        0.955,
        (
            "Historical validation of the "
            "strict >96% midpoint rule"
        ),
        fontsize=16,
        fontweight="bold",
        ha="left",
        va="top",
    )

    fig.text(
        0.04,
        0.902,
        (
            "At most one market-favored "
            "contract was selected per "
            "underlying TSA event."
        ),
        fontsize=10,
        color="#5B5B5B",
        ha="left",
        va="top",
    )

    background = plt.Rectangle(
        (0, 0.12),
        1,
        0.74,
        transform=(
            summary_axis.transAxes
        ),
        facecolor="#EAF0F7",
        edgecolor="none",
    )

    summary_axis.add_patch(
        background
    )

    for x_position in [
        1 / 3,
        2 / 3,
    ]:
        summary_axis.plot(
            [
                x_position,
                x_position,
            ],
            [
                0.24,
                0.74,
            ],
            transform=(
                summary_axis.transAxes
            ),
            color="#B8C4D1",
            linewidth=1,
        )

    summary_items = [
        (
            "COMBINED WEEKLY RESULT",
            (
                f"{int(combined.correct_selections)}"
                f"/{int(combined.selected_events)} "
                "correct"
            ),
        ),
        (
            "MEAN MIDPOINT",
            display_percentage(
                combined[
                    "mean_midpoint_confidence"
                ]
            ),
        ),
        (
            "REALIZED BRIER",
            (
                f"{combined.midpoint_brier:.5f}"
                "  →  "
                f"{combined.rounded_100_brier:.5f}"
            ),
        ),
    ]

    for x_position, (
        label,
        value,
    ) in zip(
        [
            1 / 6,
            1 / 2,
            5 / 6,
        ],
        summary_items,
    ):
        summary_axis.text(
            x_position,
            0.63,
            label,
            transform=(
                summary_axis.transAxes
            ),
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#5B6573",
        )

        summary_axis.text(
            x_position,
            0.36,
            value,
            transform=(
                summary_axis.transAxes
            ),
            ha="center",
            fontsize=14,
            fontweight="bold",
            color="#1F4E79",
        )

    table = table_axis.table(
        cellText=display.values,
        colLabels=display.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[
            0.30,
            0.13,
            0.13,
            0.15,
            0.14,
            0.12,
        ],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.85)

    for (
        row_index,
        column_index,
    ), cell in table.get_celld().items():

        cell.set_linewidth(0.5)
        cell.set_edgecolor("#C5C5C5")

        if row_index == 0:
            cell.set_facecolor("#1F4E79")
            cell.set_text_props(
                color="white",
                weight="bold",
            )

        else:
            cell.set_facecolor(
                "#F3F6F9"
                if row_index % 2 == 0
                else "#FFFFFF"
            )

            if column_index == 0:
                cell.get_text().set_ha(
                    "left"
                )
                cell.get_text().set_weight(
                    "bold"
                )

            if column_index == 5:
                cell.get_text().set_weight(
                    "bold"
                )
                cell.get_text().set_color(
                    "#1F4E79"
                )

    fig.text(
        0.04,
        0.055,
        (
            "Lower Brier scores are better. "
            "The daily sample is exploratory. "
            "Weekly quote age was unavailable."
        ),
        fontsize=8.5,
        color="#555555",
    )

    fig.text(
        0.04,
        0.025,
        (
            "This is a retrospective midpoint "
            "comparison, not a test of "
            "achievable fills."
        ),
        fontsize=8.5,
        color="#555555",
        style="italic",
    )

    fig.subplots_adjust(
        left=0.04,
        right=0.96,
        top=0.85,
        bottom=0.11,
    )

    return fig


# ---------------------------------------------------------------------
# Table 2 figure
# ---------------------------------------------------------------------

def make_cutoff_comparison_figure(
    comparison,
):
    """Create the cutoff-availability comparison table."""

    display = pd.DataFrame(
        {
            "Strict\ncutoff":
                comparison["cutoff"].map(
                    display_threshold
                ),

            "Weekly\navailable":
                comparison[
                    "weekly_available_events"
                ].map(
                    display_integer
                ),

            "Weekly\nincorrect":
                comparison[
                    "weekly_incorrect_selections"
                ].map(
                    display_integer
                ),

            "Weekly 100%\nBrier":
                comparison[
                    "weekly_100_brier"
                ].map(
                    display_decimal
                ),

            "Daily\navailable":
                comparison[
                    "daily_available_events"
                ].map(
                    display_integer
                ),

            "Daily\nincorrect":
                comparison[
                    "daily_incorrect_selections"
                ].map(
                    display_integer
                ),

            "Daily 100%\nBrier":
                comparison[
                    "daily_100_brier"
                ].map(
                    display_decimal
                ),
        }
    )

    fig, axis = plt.subplots(
        figsize=(10.5, 6.2),
    )

    axis.axis("off")

    fig.text(
        0.04,
        0.955,
        (
            "Threshold sensitivity and "
            "event availability"
        ),
        fontsize=16,
        fontweight="bold",
        ha="left",
        va="top",
    )

    fig.text(
        0.04,
        0.905,
        (
            "The 96% cutoff was the lowest "
            "weekly cutoff with no historical "
            "selection errors."
        ),
        fontsize=10,
        color="#5B5B5B",
        ha="left",
        va="top",
    )

    table = axis.table(
        cellText=display.values,
        colLabels=display.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[
            0.13,
            0.14,
            0.14,
            0.16,
            0.13,
            0.13,
            0.16,
        ],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.62)

    thresholds = comparison[
        "cutoff"
    ].to_numpy()

    for (
        row_index,
        column_index,
    ), cell in table.get_celld().items():

        cell.set_linewidth(0.5)
        cell.set_edgecolor("#C5C5C5")

        if row_index == 0:
            cell.set_facecolor("#1F4E79")
            cell.set_text_props(
                color="white",
                weight="bold",
            )
            continue

        cutoff = thresholds[
            row_index - 1
        ]

        if np.isclose(
            cutoff,
            THRESHOLD,
            rtol=0,
            atol=1e-10,
        ):
            cell.set_facecolor("#D9EAD3")
            cell.set_text_props(
                weight="bold"
            )

        else:
            cell.set_facecolor(
                "#F3F6F9"
                if row_index % 2 == 0
                else "#FFFFFF"
            )

    fig.text(
        0.04,
        0.065,
        (
            "Weekly results combine the 2025 "
            "validation and 2026 evaluation samples. "
            "Daily results are exploratory and use "
            "the 120-minute quote-age limit."
        ),
        fontsize=8.5,
        color="#555555",
    )

    fig.text(
        0.04,
        0.030,
        (
            "Available means that the rule selected "
            "one qualifying contract for the event. "
            "A dash means that no events qualified."
        ),
        fontsize=8.5,
        color="#555555",
        style="italic",
    )

    fig.subplots_adjust(
        left=0.04,
        right=0.96,
        top=0.84,
        bottom=0.12,
    )

    return fig


# ---------------------------------------------------------------------
# Table 3 figure
# ---------------------------------------------------------------------

def price_range_text(row):
    if pd.isna(
        row["minimum_selected_price"]
    ):
        return "—"

    minimum = int(
        round(
            100
            * row["minimum_selected_price"]
        )
    )

    maximum = int(
        round(
            100
            * row["maximum_selected_price"]
        )
    )

    if minimum == maximum:
        return f"{minimum}¢"

    return f"{minimum}–{maximum}¢"


def make_selection_audit_figure(
    audit,
):
    """
    Show that some qualifying contracts failed even though the selected
    one-per-event contracts were all correct and quoted as buyable.
    """

    display = pd.DataFrame(
        {
            "Sample":
                audit["sample"],

            "Qualifying quote\nobservations":
                audit[
                    "qualifying_quote_observations"
                ].map(
                    display_integer
                ),

            "Unique qualifying\ncontracts":
                audit[
                    "unique_qualifying_contracts"
                ].map(
                    display_integer
                ),

            "Incorrect qualifying\ncontracts":
                audit[
                    "incorrect_qualifying_contracts"
                ].map(
                    display_integer
                ),

            "Events\nselected":
                audit[
                    "selected_events"
                ].map(
                    display_integer
                ),

            "Incorrect\nselections":
                audit[
                    "incorrect_selections"
                ].map(
                    display_integer
                ),

            "All selected quoted\nbuyable?":
                audit[
                    "all_selected_quoted_buyable"
                ].map(
                    lambda value:
                    "Yes" if value else "No"
                ),

            "Selected-side\nprice range":
                audit.apply(
                    price_range_text,
                    axis=1,
                ),
        }
    )

    fig, axis = plt.subplots(
        figsize=(13.5, 5.6),
    )

    axis.axis("off")

    fig.text(
        0.03,
        0.955,
        (
            "Contract-level audit of the "
            "strict >96% rule"
        ),
        fontsize=16,
        fontweight="bold",
        ha="left",
        va="top",
    )

    fig.text(
        0.03,
        0.905,
        (
            "Not every contract above 96% was correct. "
            "The perfect result applies only after the "
            "one-contract-per-event selection rule."
        ),
        fontsize=10,
        color="#5B5B5B",
        ha="left",
        va="top",
    )

    table = axis.table(
        cellText=display.values,
        colLabels=display.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[
            0.22,
            0.13,
            0.13,
            0.14,
            0.10,
            0.10,
            0.13,
            0.11,
        ],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.85)

    for (
        row_index,
        column_index,
    ), cell in table.get_celld().items():

        cell.set_linewidth(0.5)
        cell.set_edgecolor("#C5C5C5")

        if row_index == 0:
            cell.set_facecolor("#1F4E79")
            cell.set_text_props(
                color="white",
                weight="bold",
            )

        else:
            if row_index == 3:
                cell.set_facecolor("#EAF0F7")

            else:
                cell.set_facecolor(
                    "#F3F6F9"
                    if row_index % 2 == 0
                    else "#FFFFFF"
                )

            if column_index == 0:
                cell.get_text().set_ha(
                    "left"
                )
                cell.get_text().set_weight(
                    "bold"
                )

            if column_index in [
                2,
                3,
                4,
                5,
            ]:
                cell.get_text().set_weight(
                    "bold"
                )

    fig.text(
        0.03,
        0.060,
        (
            "A contract can appear in multiple weekly "
            "quote observations, so quote observations "
            "and unique contracts are reported separately."
        ),
        fontsize=8.5,
        color="#555555",
    )

    fig.text(
        0.03,
        0.028,
        (
            "Quoted as buyable means that the recorded "
            "selected-side price was strictly between "
            "$0 and $1. Historical order-book depth was "
            "not available, so actual fills cannot be verified."
        ),
        fontsize=8.5,
        color="#555555",
        style="italic",
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.97,
        top=0.84,
        bottom=0.12,
    )

    return fig


# ---------------------------------------------------------------------
# Report notes
# ---------------------------------------------------------------------

def write_report_notes(
    validation,
    comparison,
    audit,
):
    combined_validation = (
        validation.loc[
            validation["sample"].eq(
                "Combined weekly sample"
            )
        ].iloc[0]
    )

    combined_audit = (
        audit.loc[
            audit["sample"].eq(
                "Combined weekly sample"
            )
        ].iloc[0]
    )

    notes = f"""# Notes for the Validation on Past Events section

## Table 1: Selected-event validation

The strict >96% procedure selected {int(combined_validation.selected_events)} contracts across the combined 2025 weekly validation and 2026 weekly evaluation samples. All {int(combined_validation.correct_selections)} selected contracts were correct. The average midpoint confidence was {100 * combined_validation.mean_midpoint_confidence:.2f}%. The original midpoint Brier score was {combined_validation.midpoint_brier:.5f}, compared with {combined_validation.rounded_100_brier:.5f} after reporting the selected probability as 100%.

This result applies to the complete one-contract-per-event procedure. It does not mean that every contract above 96% was correct.

## Table 2: Choice of cutoff

The 96% cutoff was the lowest tested weekly cutoff with no historical selection errors. The 97% cutoff also had a rounded Brier score of zero, but it produced fewer weekly opportunities. Therefore, 96% should be described as the selected availability-accuracy tradeoff, not as a statistically proven universal optimum.

## Table 3: Contract-level and buyability audit

Across the combined weekly validation and evaluation samples, {int(combined_audit.unique_qualifying_contracts)} distinct contracts exceeded the 96% confidence cutoff. {int(combined_audit.incorrect_qualifying_contracts)} of those individual contracts were wrong. After applying the chronological one-contract-per-event selection rule, {int(combined_audit.selected_events)} contracts remained and none were wrong.

Every selected contract had a recorded interior bid-ask quote and was quoted as buyable at a selected-side price between {int(round(100 * combined_audit.minimum_selected_price))} and {int(round(100 * combined_audit.maximum_selected_price))} cents. However, historical order-book depth was unavailable, so the analysis does not establish that an actual order would have filled.

## Interpretation limitation

The frozen daily quote archive ends before the December 15 counterexample. That event is therefore not included in these numerical backtests. It should be reported as later out-of-sample evidence that a side priced above 96% can still lose.
"""

    output_path = (
        RESULTS_DIR
        / "validation_report_notes.md"
    )

    output_path.write_text(
        notes,
        encoding="utf-8",
    )

    print(
        f"Created {output_path}"
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rerun_historical_audit()

    summary = pd.read_csv(
        SUMMARY_FILE
    )

    selected = pd.read_csv(
        SELECTED_FILE
    )

    validation = (
        build_validation_summary(
            summary
        )
    )

    comparison = (
        build_cutoff_comparison(
            summary
        )
    )

    audit = (
        build_selection_buyability_audit(
            summary=summary,
            selected=selected,
        )
    )

    # Save exact numeric tables.
    validation.to_csv(
        RESULTS_DIR
        / "validation_96_summary.csv",
        index=False,
    )

    comparison.to_csv(
        RESULTS_DIR
        / "threshold_cutoff_comparison.csv",
        index=False,
    )

    audit.to_csv(
        RESULTS_DIR
        / "selection_buyability_audit.csv",
        index=False,
    )

    # Build all three figures.
    table1 = (
        make_validation_summary_figure(
            validation
        )
    )

    table2 = (
        make_cutoff_comparison_figure(
            comparison
        )
    )

    table3 = (
        make_selection_audit_figure(
            audit
        )
    )

    figures = [
        (
            "table1_validation_summary",
            table1,
        ),
        (
            "table2_cutoff_comparison",
            table2,
        ),
        (
            "table3_selection_buyability_audit",
            table3,
        ),
    ]

    # Save each table individually.
    for basename, figure in figures:
        save_figure(
            figure,
            basename,
        )

    # Save all three in one combined PDF.
    combined_pdf = (
        RESULTS_DIR
        / "validation_tables_combined.pdf"
    )

    with PdfPages(
        combined_pdf
    ) as pdf:
        for _, figure in figures:
            pdf.savefig(
                figure,
                bbox_inches="tight",
            )

    print(
        f"Created {combined_pdf}"
    )

    for _, figure in figures:
        plt.close(
            figure
        )

    write_report_notes(
        validation=validation,
        comparison=comparison,
        audit=audit,
    )

    print(
        "\nTABLE 1: SELECTED-EVENT VALIDATION"
    )

    print(
        validation.to_string(
            index=False
        )
    )

    print(
        "\nTABLE 2: CUTOFF COMPARISON"
    )

    print(
        comparison.to_string(
            index=False
        )
    )

    print(
        "\nTABLE 3: SELECTION AND BUYABILITY AUDIT"
    )

    print(
        audit.to_string(
            index=False
        )
    )

    print(
        "\nREPORT OUTPUTS"
    )

    output_files = [
        "table1_validation_summary.pdf",
        "table2_cutoff_comparison.pdf",
        "table3_selection_buyability_audit.pdf",
        "validation_tables_combined.pdf",
        "validation_report_notes.md",
    ]

    for filename in output_files:
        print(
            RESULTS_DIR
            / filename
        )


if __name__ == "__main__":
    main()