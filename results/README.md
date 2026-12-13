# Validation results

Use [the five-model table](five_model_validation_comparison.csv) for comparisons across model families. The three sets of scores below use different forecast times.

| Evaluation | 6 h | 12 h | 24 h | Inclusion rule |
|---|---:|---:|---:|---|
| [02](baseline_comparison.csv) and [03](weather_ablation.csv) | 6,151 | 6,152 | 6,262 | Observed target, current PM2.5 and seasonal reference |
| [04 LSTM](lstm_validation_results.csv) | 6,471 | 6,465 | 6,453 | Observed target in an eligible 72-hour window |
| [04 matched](five_model_validation_comparison.csv) | 6,098 | 6,093 | 6,191 | Both conditions above |

For horizon h the seasonal reference is PM2.5 at t + h − 24. Windows stay within the validation split and leave room for all three horizons. Point forecasts are clipped at zero. We count hourly exceedances at or above 270 µg/m³. Consecutive hours can belong to the same pollution episode.

## Evidence

- [Pollution-only XGBoost](pollution_only_results.csv) and [weather ablation](weather_ablation.csv) reproduce Notebook 03's displayed four-decimal values. Its weather rows use the rounded Notebook 02 scores. The [pollution configuration](../checkpoints/pollution_config.json) comes from Notebook 04's printed checkpoint metadata. JSON null represents the missing-value NaN setting.
- [Training history](lstm_training_history.csv) and [learning curves](lstm_learning_curves.png) show the best pooled MAE of 45.9055 µg/m³ at epoch 4. This metric weights every observed target equally across horizons before filtering to common forecasts.
- [Persistence comparison](lstm_baseline_comparison.csv) and [five-model comparison](five_model_validation_comparison.csv) share the same rows. [Extreme detection](extreme_event_analysis.csv) records precision, recall, F1 and confusion counts.
- [Error by pollution level](extreme_bias_analysis.csv) uses prediction minus observation for bias. At 24 hours the LSTM underestimated 82.10% of extreme readings. A prediction can underestimate the concentration and still exceed the warning threshold.
- [Seasonal results](seasonal_failure_analysis.csv) group by target time in Asia/Karachi. Validation covers partial seasons. Spring has 15 extreme observations per horizon and summer has only two. Interpret zero recall in those groups cautiously.

![LSTM seasonal MAE and recall with extreme observation counts](lstm_seasonal_heatmaps.png)

Notebook 04 tables and figures come from the audited Kaggle export. The example time series remains in [Notebook 04](../notebooks/04_SmogSense_LSTM.ipynb). Only aggregate CSVs are included here.
