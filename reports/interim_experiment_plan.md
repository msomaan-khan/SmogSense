# Interim architecture and experiment plan

## Research question
Can weather fusion, explicit missingness information and robust optimization improve 6-, 12- and 24-hour PM2.5 forecasts and extreme-event detection in Lahore on chronologically unseen data?

## Proposed models
Use persistence, daily seasonal persistence and XGBoost as reference models. Compare a two-layer LSTM (64 hidden units, dropout 0.1) with a temporal Transformer (72 hourly tokens, linear embedding width 64, learned positional embeddings, two encoder layers, four attention heads, feed-forward width 128, dropout 0.1). Pool the final token and use a linear head for the three horizons. All tokens precede or equal the forecast origin; no future observations enter attention. These are starting configurations, not trained models.

Standardize continuous inputs using training statistics only; fill missing standardized PM2.5 with zero and retain the binary missingness mask. Keep missing targets masked in loss and metrics. Construct windows within each chronological split. Use only calendar and available past pollution for the conservative configuration. Historical weather fusion is retrospective until issue-time availability is established; verify station reporting latency as well.

## Loss and training
Start with masked MSE, compare Huber (delta 1 in standardized target units), then quantile loss at 0.1, 0.5 and 0.9. Pinball loss is max(q * (y - prediction), (q - 1) * (y - prediction)). Average over observed targets and quantiles. Use a monotonic quantile head (median with nonnegative offsets) and nonnegative physical predictions. Use AdamW, learning rate 0.001, batch size 64, maximum 50 epochs, validation early stopping patience 7, seed 42; select on validation MAE and record configurations. Invert target scaling before reporting metrics.

## Controlled experiments
Keep splits, forecast origins, architecture and training budget fixed within each ablation. Compare weather on/off (retrospective unless availability verified), mask on/off (same fill), MSE versus Huber, and quantile versus point forecasts as an additional experiment. Compare all three horizons. Use common valid targets and common origins for model comparisons; separately report availability and performance during outages, including contiguous 6/12/24-hour artificial input gaps. Do not impute evaluation targets. Report MAE, RMSE, extreme recall at training threshold 270 µg/m³, and 80% interval coverage and width for quantiles. Inspect seasonal errors, high pollution events and missingness strata on validation; freeze choices before final test evaluation.

## Audit
Static review of both notebooks: chronological splits, backward lags and rolling windows, forward targets excluded from features, training-only extreme threshold, training-only XGBoost fit and validation-only scoring. No saved error outputs found. Full-series exploratory plots and percentiles were inspected before splitting; do not use test statistics for tuning. The common baseline mask excludes missing current and seasonal readings, so it does not measure outage robustness. At 24 hours persistence and daily seasonal persistence are identical by definition. Weather reanalysis and station reporting latency prevent claiming verified issue-time performance. Rerun a pollution-only baseline and verify timestamp availability before operational comparisons. No execution or private dataset hash verification was performed in this audit.
