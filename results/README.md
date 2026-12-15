# Validation results

All results through Notebook 07 use validation data. The test period is reserved. MAE, RMSE and interval width are in µg/m³. Precision, recall and F1 in the CSVs are fractions. PICP is prediction interval coverage in percent.

## Natural sensor gaps

The [automatic routing evaluation](07/natural_hybrid_evaluation.csv) compares all strategies on the same eligible targets. We average the nine seed × horizon scores equally. [Overall summary](07/natural_hybrid_summary.csv) · [Warning counts](07/natural_warning_counts.csv)

| Hybrid horizon | Targets per seed | MAE | RMSE | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 6 h | 6,441 | 42.86 | 67.60 | 54.16% | 88.26% | 67.12% |
| 12 h | 6,411 | 45.90 | 71.77 | 52.99% | 85.25% | 65.35% |
| 24 h | 6,365 | 45.70 | 72.08 | 52.58% | 88.05% | 65.84% |

Each seed contributes 19,217 valid origin–horizon pairs across 6,639 eligible windows. The 57,651 records repeat the same targets for three seeds. The router excluded 111 windows with more than 24 consecutive missing readings.

- **Point forecast.** The hybrid and E12E had almost the same MAE (44.8205 and 44.8327). E12E had marginally lower RMSE (70.4803 versus 70.4838). For short gaps, the static quantile median beat the hybrid on MAE (41.62 versus 44.26). For 6–24 hour gaps, switching to that median reduced MAE from 49.56 to 46.84.
- **Warnings.** The quantile rule reduced mean misses from 1,189 to 426 per seed and increased false alarms from 1,416 to 2,544. The 105 observed targets per seed during moderate gaps included zero extremes. Recall and the reported F1 are undefined in this group. Blank cells should remain missing.
- **Interpretation.** These counts refer to forecast targets. The same hour can be predicted at different horizons. The short-gap and moderate-gap groups have limited support.

![Natural outage forecasting and warning performance](07/final_hybrid_comparison.png)

## Uncertainty and outages

The [seed 42 correction](07/corrected_pooled_metrics.csv) uses original observations. Four boundary cases changed after removing inverse-scaling round-off. Use **81.6752%** for pooled interval coverage. The [training plot](07/quantile_training_analysis.png) retains the earlier displayed value. The [multi-seed evaluation](07/multiseed_quantile_evaluation.csv) reports each seed and horizon on 19,389 valid targets per seed before the routing filter.

[Calibration](07/quantile_calibration.csv) · [Reliability plot](07/quantile_calibration.png) · [Extreme errors](07/quantile_extreme_analysis.csv) · [Example week](07/quantile_prediction_intervals.png) · [Warning weight sweep](07/warning_score_summary.csv) · [Precision–recall plot](07/warning_optimization.png)

**Controlled outages** hide the most recent readings on 18,382 matched pairs per seed and scenario. Each duration receives equal weight in the [12-configuration leaderboard](07/final_model_leaderboard.csv). These scores describe stress tests and cannot be compared directly with the natural-gap averages.

| Simulated gap | Hybrid MAE | RMSE | Recall | F1 | PICP | Mean width |
|---|---:|---:|---:|---:|---:|---:|
| 0 h | 44.93 | 70.72 | 87.15% | 66.23% | 82.04% | 153.08 |
| 6 h | 48.44 | 77.35 | 84.82% | 64.50% | 81.89% | 165.55 |
| 12 h | 48.98 | 77.73 | 85.44% | 64.32% | 81.46% | 170.12 |
| 24 h | 51.68 | 80.67 | 83.98% | 62.93% | 80.38% | 175.61 |

The hybrid had the lowest mean MAE (48.5082). E13C had the lowest RMSE (76.0357). Hybrid and quantile warnings tied on F1 (0.6449). The wider intervals help explain why coverage stayed near 80% as errors grew. Interval agreement checks whether a point forecast lies inside the interval. PICP checks whether the observed value lies inside.

[432 comparisons](07/final_cross_model_results.csv) · [Hybrid by outage](07/hybrid_outage_summary.csv) · [Seed stability](07/hybrid_stability.csv) · [Warning ablation](07/warning_robustness_overall.csv)

![P50, P90 and optimized warning rules across simulated outages](07/warning_robustness_ablation.png)

## Notebook 06 · Optimization

The [seed 42 sweep](06/combined_experiment_results.csv) covers 11 individual runs and five ensembles. [Horizon averages](06/combined_average_results.csv) favor E12A for MAE, E12E for RMSE and E12C for F1. The [controlled missingness comparison](06/controlled_mask_effect.csv) at learning rate 0.0003 found a 12.61% MAE reduction with a mask during 24-hour simulated outages, with a small MAE increase at zero outage. This matched pair used seed 42.

[Optimization figure](06/experiment_optimization_comparison.png) · [Multi-seed ensemble runs](06/multi_seed_ensemble_results.csv) · [360 robustness comparisons](06/complete_robustness_comparison.csv) · [Outage figure](06/sensor_outage_robustness.png) · [E13C natural routing](06/automatic_routing_summary.csv) · [Routing figure](06/final_adaptive_forecasting.png)

## Notebook 05 · Temporal Transformer

The [six-model comparison](05/six_model_validation_comparison.csv) uses the same 6,098 / 6,093 / 6,191 targets as Notebook 04. The Transformer achieved the lowest 6-hour MAE (44.14) while LSTM had higher 6-hour recall (70.51% versus 57.51%). [All valid targets](05/transformer_validation_results.csv) · [Selected failure analysis](05/selected_failure_analysis.csv) · [Learning curves](05/transformer_learning_curves.png)

![Six-model matched validation results](05/six_model_heatmaps.png)

The 05 CSVs reproduce rounded notebook displays. The 06 and 07 tables and plots are selected aggregate exports from the final Kaggle archives. Use the [experiment guide](../notebooks/README.md) to regenerate private outputs.

## Notebooks 02–04 · Historical comparisons

The early baselines and LSTM evaluations use different forecast times.

| Evaluation | 6 h | 12 h | 24 h | Inclusion rule |
|---|---:|---:|---:|---|
| [02](baseline_comparison.csv) and [03](weather_ablation.csv) | 6,151 | 6,152 | 6,262 | Observed target, current PM2.5 and seasonal reference |
| [04 LSTM](lstm_validation_results.csv) | 6,471 | 6,465 | 6,453 | Observed target in an eligible 72-hour window |
| [04 matched](five_model_validation_comparison.csv) | 6,098 | 6,093 | 6,191 | Both conditions above |

For horizon h the seasonal reference is PM2.5 at t + h − 24. Windows stay within the validation split and leave room for all three horizons. Point forecasts are clipped at zero. We count hourly exceedances at or above 270 µg/m³. Consecutive hours can belong to the same pollution episode.

### Evidence

- [Pollution-only XGBoost](pollution_only_results.csv) and [weather ablation](weather_ablation.csv) reproduce Notebook 03's displayed four-decimal values. Its weather rows use the rounded Notebook 02 scores. The [pollution configuration](../checkpoints/pollution_config.json) comes from Notebook 04's printed checkpoint metadata. JSON null represents the missing-value NaN setting.
- [Training history](lstm_training_history.csv) and [learning curves](lstm_learning_curves.png) show the best pooled MAE of 45.9055 µg/m³ at epoch 4. This metric weights every observed target equally across horizons before filtering to common forecasts.
- [Persistence comparison](lstm_baseline_comparison.csv) and [five-model comparison](five_model_validation_comparison.csv) share the same rows. [Extreme detection](extreme_event_analysis.csv) records precision, recall, F1 and confusion counts.
- [Error by pollution level](extreme_bias_analysis.csv) uses prediction minus observation for bias. At 24 hours the LSTM underestimated 82.10% of extreme readings. A prediction can underestimate the concentration and still exceed the warning threshold.
- [Seasonal results](seasonal_failure_analysis.csv) group by target time in Asia/Karachi. Validation covers partial seasons. Spring has 15 extreme observations per horizon and summer has only two. Interpret zero recall in those groups cautiously.

![LSTM seasonal MAE and recall with extreme observation counts](lstm_seasonal_heatmaps.png)

Notebook 04 tables and figures come from the audited Kaggle export. The example time series remains in [Notebook 04](../notebooks/04_SmogSense_LSTM.ipynb). Only aggregate CSVs are included here.
