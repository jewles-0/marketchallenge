# Eva — advanced machine learning models

Script: `eva_models.py`, run from the repository root. It reads `features.csv`, trains on the
train split, scores the validation and test splits, and writes all outputs to the root.

```bash
python3 eva_models.py
```

## Models

| Model | Method |
|---|---|
| Seasonal baseline | Count from 364 days earlier (same weekday) |
| Adaptive baseline | Seasonal baseline × trailing 28-day year-over-year growth |
| Original XGB | XGBoost on raw counts from calendar, holiday and lag features |
| Adaptive XGB | XGBoost predicting a multiplicative correction to the adaptive baseline |
| Adaptive Ridge | Recency-weighted Ridge regression on the log residual around the adaptive baseline |
| Optimized ensemble | Validation-weighted average: 60% seasonal baseline + 40% Ridge |
| Equal-weight ensemble | Mean of seasonal baseline, Ridge and adaptive XGB |

Report-facing names are in `model_comparison_outputs/MODEL_NAME_GUIDE.md`.

## Daily results (passengers)

| Model | Validation MAE | Test MAE |
|---|---|---|
| Optimized ensemble | 77,069 | 81,749 |
| Adaptive baseline | 83,970 | 81,197 |
| Adaptive XGB | 82,016 | 85,118 |
| Adaptive Ridge | 83,817 | 88,871 |
| Seasonal baseline | 81,593 | 90,475 |
| Original XGB | 125,018 | 124,529 |

Full metrics are in `eva_model_metrics.csv`, and the predictions are in `eva_all_predictions.csv` and `pred_*.csv`.
Feature importance is in `xgb_original_importance.csv` and `xgb_adaptive_importance.csv`.
Predicting a correction to a strong baseline (the "adaptive" models) works far better than predicting raw counts.
Even the best model's probabilities still score worse than the Kalshi midpoint (see `model_comparison_outputs/`).
