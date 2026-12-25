# Reading the SmogSense results

[Project overview](../README.md) · [Development comparisons](../EXPERIMENTS.md) · [Reproduction guide](../REPRODUCING.md)

| Question | Evidence | Unit of evaluation |
|---|---|---|
| Can we forecast an extreme day at one station? | [Final test](#final-test) | 229 evenings |
| Does the frozen daily model travel well? | [Transfer by station](17/v2_transfer_stations.csv) | 3,864 station-days |
| How accurate are the hourly forecasts? | [Independent evaluation](#independent-evaluation) | Forecasts at 6, 12 and 24 hours |
| Why were hourly false alarms so frequent? | [Retrospective audit](#data-and-error-audit) | Same test records, different warning rules |
| Which inputs helped? | [Daily ablations](#daily-transformer-and-ablations) and [hourly ablations](17/hourly_ablations.csv) | Matched comparisons |

MAE, RMSE and interval width use µg/m³. Precision measures the share of warnings that were correct. Recall measures the share of events we caught. F1 balances the two. Prediction interval coverage measures how often the observation fell between the bounds.

Notebooks 02–07 describe V1 development. Notebook 17 evaluates the frozen V1 models. Notebook 13 covers the V2 holdouts. The V2 transfer analysis in Notebook 17 reuses a period we had explored before.

## Independent evaluation

[Notebook 13](../notebooks/13_SmogSense_Independent_Evaluation.ipynb) verified [validation replay](13/validation_replay.csv) before scoring the [frozen system](../checkpoints/selection.json). The temporal test covers 28 September through 22 November 2026. Spatial transfer uses local history from College Road and Honda Gateway, with neighbours restricted to development sites.

| Group | MAE | RMSE | Bias | Recall | F1 | Coverage | MAE at 24 h outage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temporal | 37.27 | 53.69 | −11.64 | 76.58% | 0.240 | 70.46% | 44.88 |
| Spatial | 27.75 | 42.40 | −2.83 | 90.04% | 0.485 | 81.05% | 32.72 |
| Spatial, later dates | 36.93 | 52.87 | −13.04 | 76.12% | 0.231 | 69.28% | 44.49 |

The first six metrics retain natural gaps. The last column hides the trailing 24 hours of local observations. Temporal interval coverage fell to 56.10% at that gap. Negative bias means concentrations were underestimated. Of 2,139 temporal extreme forecast records, 501 were missed. The warning rule also generated 9,896 false alarms. Counts can repeat one observation across horizons.

[Full metrics](13/test_metrics.csv) use horizon 0 for pooled results. [Paired intervals](13/paired_intervals.csv) use 2,000 circular bootstrap samples of 72-hour blocks. Both reference comparisons favour the selected system in each group. The later spatial group is contained in the full spatial group. Two sites provide limited evidence for geographic transfer.

[Protocol](13/protocol.json) · [Stations](13/station_metrics.csv) · [Natural gaps](13/natural_missingness.csv) · [Temporal availability](13/Temporal_availability.csv) · [Spatial availability](13/Spatial_availability.csv)

![Independent evaluation by horizon and outage](13/independent_evaluation.png)

## Final test

[Notebook 17](../notebooks/17_SmogSense_Final_Test.ipynb) scored the frozen models on the V1 test and trained nothing. Every hourly model first [reproduced its validation score](17/validation_replay.csv). [Protocol](17/final_protocol.json) · [Opening record](17/test_opened.json)

The LSTM caught 86 of 97 smog days with 22 false alarms. The [planned comparison](17/primary_result.json) gave F1 scores of 0.839 for the LSTM and 0.833 for the mean rule. The 95% interval for the difference (−0.036 to +0.047) includes zero. [All daily scores](17/daily_test.csv) · [Intervals](17/daily_intervals.csv) · [Months](17/daily_by_month.csv) · [Outages](17/daily_outage.csv) · [With stuck readings](17/daily_test_with_stuck.csv)

### Where the daily warning struggled

The LSTM missed all three positive days across July and August. In November it caught all 29 smog days and raised one false alarm. In February it caught 6 of 11 smog days across just 16 scored evenings. With so few events in some months, the [counts](17/daily_by_month.csv) are more informative than the ranking of monthly F1 scores.

The [case studies](17/cases.csv) illustrate the main failure pattern. The model issued a high score before the air cleared on 27 December, but a much lower one before a sharp peak on 17 October.

### Hourly comparisons on V1

| Hourly ablation on the test | Change in MAE when removed (95% interval) |
|---|---:|
| Weather, XGBoost | +1.1 (0.3 to 2.1) |
| Weather, Transformer | −3.8 (−6.6 to −1.3) |
| Missing flags, Transformer | +2.8 (0.6 to 5.3) |
| Missing flags, Huber Transformer with three seeds | +1.0 (0.3 to 1.7) |
| Robust loss, Transformer | +0.6 (−1.5 to 2.1) |

Positive values mean the part helped. The flags matter more [during outages](17/hourly_flags_outage.csv). With six hidden hours, removing them raised MAE by 6.2 µg/m³. [Hourly scores](17/hourly_test.csv) were worse than on validation for every method. The quantile warning caught 87.5% of extreme hours at 51.2% precision, and its P10–P90 interval covered 81.8%.

### Daily transfer to twelve stations

On twelve V2 stations the LSTM beat the mean rule by 0.035 in F1 ([intervals](17/v2_transfer_differences.csv), [stations](17/v2_transfer_stations.csv)). The period had been explored before, so this is a transfer check.

### Three decisions from the V1 test

The LSTM caught 16 of 20 smog starts at the cutoff chosen for starts. The examples below show the daily warning decisions at the main cutoff.

![A caught smog start, a false alarm and a missed smog day](17/cases.png)

## Data and error audit

[Notebook 14](../notebooks/14_SmogSense_Data_Error_Audit.ipynb) uses the saved Notebook 13 predictions and trains nothing. All its V2 comparisons came after the test was opened.

The network's MAE of 37.27 is 5.92 µg/m³ lower than repeating the same hour of the previous day (95% interval 3.13–8.78). The gain is 11.80 against the 24-hour mean, which is a weaker [reference](14/v2_baselines.csv).

Most false alarms trace back to the warning head. Its average precision is 0.219, against 0.429 for the quantile upper bound. The 0.20 cutoff added to the problem because it was tuned on models with smaller class weights. Correcting it raises precision only to 19.1%. [Warning rules](14/v2_warning_rules.csv) · [Errors by month, provider and horizon](14/v2_error_slices.csv)

![Precision and recall of each warning rule, and false alarms by observed pollution level](14/v2_warning_audit.png)

The notebook also checks [V1 quality](14/v1_quality.csv) and [monthly coverage](14/v1_monthly.csv), then defines the daily labels. Missing target hours exclude about a third of the V1 training days. [Daily support](14/v1_daily_support.csv) · [Protocol](14/daily_protocol.json)

## Daily warning baselines

[Notebook 15](../notebooks/15_SmogSense_Daily_Baselines.ipynb) asks whether any hour in the next 24 will reach 270 µg/m³. Models train only on data before each season, and cutoffs come from earlier seasons. The [comparison](15/daily_comparison.csv) covers 618 days and 214 smog days.

The LSTM has the highest precision (84.2%) and logistic regression the highest F1 (0.798). A tuned cutoff on the 24-hour mean reaches 0.791, and every [paired interval](15/paired_differences.csv) against it includes zero. Results [vary by season](15/daily_by_season.csv), with the lowest scores in 2022–23, when long sensor gaps left 31 smog days.

A [smog start](15/smog_starts.csv) is a smog day after 24 hours without an extreme reading. There were 56 in these seasons. The methods caught 41–52% of them, and 45–68% of their start alerts were false.

These scores describe one station and were used for development. They can't be compared with the hourly warnings above. The [final test](#final-test) covers later days.

![Precision and recall on all days and on smog starts](15/daily_baselines.png)

## Daily Transformer and ablations

[Notebook 16](../notebooks/16_SmogSense_Daily_Transformer.ipynb) used the same 618 development days as Notebook 15. In the [daily comparison](16/daily_transformer.csv), the Transformer without weather reached 90.2% recall and 68.2% precision. Its F1 of 0.777 fell below the mean rule (0.791) and the LSTM (0.792). The [frozen settings](16/frozen_system.json) designate the LSTM for the primary comparison against the mean rule in Notebook 17.

Removing weather increased average precision by 0.117 (95% interval 0.058 to 0.179). The [training and new season scores](16/training_against_new.csv) show a smaller gap without weather. We added a second round after seeing the first. Without weather, each remaining [ablation interval](16/ablation_differences.csv) for average precision included zero.

![Changes in average precision, training and new season performance, and simulated sensor outages](16/transformer_ablations.png)

The right panel shows why we kept missingness flags. When we hid the last 12 hours, [average precision with flags](16/outage_flag_effect.csv) was 0.834 versus 0.740 without them. [F1 at fixed cutoffs](16/outage.csv) changed little. The [peak errors](16/peak_errors.csv) show a trade-off. Robust loss reduced overall peak MAE from 88 to 83 µg/m³ but increased underestimation on smog days from 77 to 99 µg/m³.

[Season scores](16/by_season.csv) · [Seed scores](16/seed_scores.csv) · [Paired comparisons](16/candidate_differences.csv)

The private [Kaggle run](https://www.kaggle.com/code/huzaifaahadi/16-smogsense-daily-transformer?scriptVersionId=387893569) retains the weights, individual predictions and full archive manifest. The archive SHA-256 is `dfb5cbb0d0a500e6e1800c5d0addc24bc09f975f9e99496f2114a9bf5833df42`.

## Model selection

[Notebook 12](../notebooks/12_SmogSense_Final_Model_Selection.ipynb) matched 36,838 validation records. JEPA achieved the lowest [mean seed MAE](12/ranking.csv) at 16.3847. Averaging the three forecasts produced [ensemble MAE](12/ensemble_scores.csv) of 16.2546 versus 16.3822 for the scratch control. The [72-hour paired interval](12/paired_bootstrap.csv) for the difference was −0.404 to +0.145 µg/m³. This leaves the benefit of pretraining uncertain. [Near-duplicate schedules](12/near_duplicates.csv) are repeated evidence.

Winter folds 1–2 selected the joint warning score cutoff of 0.20. [Later winter folds](12/winter_later_folds.csv) showed low precision. The adjusted interval-only ensemble had the lowest average interval score in the [later validation comparison](12/interval_check.csv), with mean coverage of 72.25% versus 80% nominal. [Latency](12/latency.csv) measures individual networks on CUDA and excludes preprocessing.

[Validation outages](12/stress.csv) · [Seed scores](12/seed_scores.csv) · [Subgroups](12/subgroups.csv) · [Replay](12/replay_audit.csv)

![Model selection and winter diagnostics](12/selection.png)

## Multi-station experiments

The [08 archive](../notebooks/08_SmogSense_Data_Enhancement.ipynb) supplies the aggregate tables in 08. Files in 09 reproduce the displayed precision of [Notebook 09](../notebooks/09-smogsense-patchtst.ipynb), including its embedded figure. Full-precision predictions and model weights stay in the private Kaggle export.

### 08 · Recovery and delay

[Target audit](08/target_integrity_audit.csv) · [Feature sets](08/feature_configuration_audit.csv) · [Recovery methods](08/spatial_recovery_summary.csv) · [Delay sensitivity](08/reporting_delay_summary.csv)

Distance weighting achieved mean reconstruction MAE of 9.76 µg/m³ with simultaneous observations, 10.93 with a one-hour delay and 18.94 with a six-hour delay. This measures reconstruction at the missing hour. Forecasting future hours is a separate task. Estimates were available for 9,240 of 9,245 missing development inputs. Availability alone says nothing about their accuracy.

### 09 · Forecasting and warnings

| Evidence | Interpretation |
|---|---|
| [11 tuning trials](09/tuning.csv) | P1G reduced internal MAE from 16.5674 to 15.4200. The last 28 training days contained zero extremes. |
| [9 runs](09/standard_runs.csv) and [seed summary](09/stability.csv) | P2 averaged 16.7625 MAE versus 17.0732 for P1 and 17.0123 for P3. One shared epoch limits conclusions about convergence. |
| [Baselines](09/comparison.csv) | The strongest simple baseline was a 24-hour moving average at 17.6392. P1_PatchTST is the earlier seed-42 validation-selected model. The three mean rows use a fixed budget. |
| [Origin gaps](09/missingness.csv) | For 1,375 records per seed with a missing origin reading, P3 achieved MAE 18.201 versus P2 at 18.240. The difference is small. |
| [12 winter runs](09/winter_folds.csv) and [pooled metrics](09/winter_pooled.csv) | P3 had the highest pooled recall and F1. Its recall fell from 80.52% in fold 2 to 8.74% in fold 3. Each model scored 4,688 extreme horizon records, with repeated targets across horizons. |

Winter models used five epochs on expanding windows with seed 42. The recipe was chosen using later development data, so these are retrospective diagnostics. Standard validation and winter scores cannot be combined into a single ranking. Neither test split has been scored.

### 11 Multi-task learning

[Standard validation](11/standard_summary.csv) averages seeds 42, 123 and 2026. Each run covers the same 36,838 forecast records. [Paired seed differences](11/seed_deltas.csv) show how the changes vary across runs.

| Metric | Single-task control | Joint |
|---|---:|---:|
| Point MAE (µg/m³) | 16.5270 | 17.1306 |
| Point RMSE (µg/m³) | 23.5931 | 24.1181 |
| P10–P90 coverage | 59.96% | 65.51% |
| Mean width (µg/m³) | 34.06 | 41.81 |
| Interval score (lower is better) | 88.58 | 87.41 |

Joint training widened the intervals and reduced the interval score, but coverage remained 14.49 percentage points below nominal. Only three distinct station-hours qualified as extreme, so standard validation cannot establish warning reliability.

[Winter validation](11/winter_macro.csv) gives equal weight to four walk-forward folds using seed 42. Each row compares the relevant single-task head with the joint model.

| Metric | Single-task control | Joint |
|---|---:|---:|
| MAE (µg/m³) | 56.51 | 55.74 |
| Recall | 39.26% | 32.32% |
| F1 | 0.2659 | 0.2405 |
| Average precision | 0.3378 | 0.3518 |
| Interval coverage | 65.83% | 68.61% |

The joint model ranked extreme observations slightly better by average precision. At the fixed 0.5 cutoff it missed more extremes on average by recall. F1 is averaged after computing it within each fold. Winter evidence covers one seed. Notebook 11 excluded both holdouts.

[Fold differences](11/winter_deltas.csv) · [All 112 metric rows](11/all_metrics.csv) · [Settings](../checkpoints/multitask.json)

![Single-task and joint validation comparisons](11/joint_comparison.png)

### 10 JEPA pretraining

[Notebook 10](../notebooks/10_SmogSense_JEPA.ipynb) used 4,702 training windows and three seeds. The scratch controls reproduced the five-epoch P2 results from 09B. Each of six runs had 36,838 matched validation forecasts. Positive gains mean lower MAE after pretraining.

| Seed | Scratch | JEPA | MAE reduction (µg/m³) |
|---|---:|---:|---:|
| 42 | 16.5723 | 16.1497 | +0.4225 |
| 123 | 16.0466 | 16.3123 | −0.2657 |
| 2026 | 16.9622 | 16.6922 | +0.2700 |

Mean MAE fell from 15.3027 to 15.1966 at 6 hours, 16.5737 to 16.3473 at 12 hours and 17.7213 to 17.6273 at 24 hours. When the origin reading was missing, mean MAE fell from 18.8762 to 18.6222. These are naturally missing readings. This experiment did not simulate outage lengths or assess winter warnings.

![JEPA training loss, cosine diagnostics, paired gains and horizon errors](10/jepa_comparison.png)

[Runs](10/runs.csv) · [Summary](10/summary.csv) · [Pairs](10/paired.csv) · [Pretraining](10/pretraining.csv) · [Horizons](10/by_Horizon.csv) · [Stations](10/by_Sensor_ID.csv) · [Origin gaps](10/by_missing_mask.csv)

Pretraining used extra compute and required fully observed target blocks. This favors better-covered periods. Three seeds describe initialization variability. Repeated use of the same validation period limits conclusions about generalization.

### 09B training duration

[Notebook 09B](../notebooks/09B_SmogSense_Extended.ipynb) held the P1G settings fixed and varied the number of epochs. Each of nine [tuning runs](09B/tuning.csv) used the last 28 days of training for early stopping. The selected schedules were replayed on full training data. Seven selected schedules matched the one-epoch control, giving 20 unique refits across 27 comparisons.

![MAE and internally selected epochs for each feature set and seed](09B/duration.png)

P2 improved from 16.7625 to 16.5270 MAE with five epochs. The [paired gains](09B/paired_mae.csv) were 0.75%, 1.86% and 1.60% for seeds 42, 123 and 2026. P1 and P3 had slightly higher mean errors after five epochs. The internal period contained no extreme targets and the standard validation period had just three. This experiment does not establish winter warning performance. The five-epoch P2 result is a candidate for future comparisons on V2. Test evaluation remains deferred.

[Aggregate scores](09B/summary.csv) · [Matched runs](09B/matched_runs.csv) · [Horizon errors](09B/horizons.csv) · [One-epoch reproduction](09B/reproduction.csv)

The tables use the private 09B final export. Standard deviations are across three seeds. Each run uses the same 36,838 forecast records. The one-epoch MAEs reproduce Notebook 09 within rounding precision.

## Dataset V1 · Historical results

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
