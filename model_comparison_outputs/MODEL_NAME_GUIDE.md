# Model Naming Guide

Use the model's general statistical or machine-learning method as the report-facing name.

## Naming rules

1. Identify the core method family: baseline, linear regression, Ridge regression, gradient-boosted trees, ensemble, or market benchmark.
2. Add a modifier only when two models use the same method but different targets, such as `residual`.
3. Do not use a teammate's name as the model name.
4. Do not place hyperparameters in the display name; record them in the method description.
5. Label Kalshi as a market benchmark rather than as a fitted model.

## Approved names

| Repository name | Generic method name | Method family | Definition |
|---|---|---|---|
| Seasonal baseline | Seasonal naïve baseline | Baseline forecasting | Uses the passenger count from 364 days earlier, preserving the weekday. |
| Adaptive baseline | Growth-adjusted seasonal baseline | Baseline forecasting | Multiplies the 364-day seasonal forecast by the trailing 28-day year-over-year growth ratio. |
| Original XGB | Gradient-boosted decision trees | Tree-based machine learning | Uses XGBoost to predict raw passenger counts from calendar, holiday, and lag features. |
| Adaptive XGB | Residual gradient-boosted decision trees | Tree-based machine learning | Uses XGBoost to estimate a multiplicative correction to the growth-adjusted seasonal baseline. |
| Adaptive Ridge | Ridge regression | Regularized linear regression | Uses recency-weighted Ridge regression to estimate a log residual around the growth-adjusted baseline. |
| Optimized ensemble | Validation-weighted ensemble | Ensemble learning | Validation-selected weighted average: 60% seasonal naïve baseline and 40% Ridge regression forecast. |
| Equal-weight ensemble | Equal-weight ensemble | Ensemble learning | Arithmetic mean of the seasonal baseline, Ridge regression, and residual gradient-boosted tree forecasts. |
| growth_reg | Multiple linear regression (OLS) | Linear regression | No-intercept OLS model for log year-over-year growth using recent growth and holiday-shift indicators. |
| Kalshi midpoint | Market-implied probability benchmark | Market benchmark | Uses the midpoint of the observed YES bid and ask. This is a benchmark, not a fitted model. |

Shorter labels may be used on figure axes, but the caption or surrounding text should use the approved generic method name.
