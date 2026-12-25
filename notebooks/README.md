# Kaggle run order

[Project overview](../README.md) · [Reproduction guide](../REPRODUCING.md) · [Result tables](../results/README.md)

All 18 notebooks include saved outputs. To review the study, start with [17](17_SmogSense_Final_Test.ipynb) for the final test or [14](14_SmogSense_Data_Error_Audit.ipynb) for the warning failure. Neither requires a Kaggle account to read here.

| Stage | What to follow |
|---|---|
| 01–07 | Build the single-station dataset, compare hourly baselines, then test uncertainty and outages. |
| 08–13, including 09B | Select twelve stations, compare spatial models, freeze the system and evaluate two holdouts. |
| 14–16 | Audit the hourly failures, define daily labels, compare models and freeze cutoffs. |
| 17 | Replay validation before scoring the frozen V1 models and checking transfer to V2. |

## Inputs and dependencies

For an authorized reproduction, start each notebook in a fresh working directory. Use the same private [Lahore splits](../data/README.md#storage-and-reproducibility) for 02–07. The later daily experiments ran on CPU. A GPU helps with the earlier neural training runs.

| Notebook | Additional input and purpose |
|---|---|
| [01 · Preprocessing](01_SmogSense_Data_Preprocessing.ipynb) | Add `OPENAQ_API_KEY` in Kaggle Secrets for collection. Align hourly readings and weather, audit gaps and freeze splits. |
| [02 · Baselines](02_SmogSense_Baselines.ipynb) | Persistence, seasonal persistence and weather-enabled XGBoost. Retain the baseline export. |
| [03 · Pollution only](03_SmogSense_Pollution_Only_Baseline.ipynb) | Remove weather from XGBoost. Combine the exports from 02 and 03 in the private baseline input. |
| [04 · LSTM](04_SmogSense_LSTM.ipynb) | Attach [baseline checkpoints](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-baseline-checkpoints). Train the LSTM and align the five forecasts. |
| [05 · Temporal Transformer](05_SmogSense_Temporal_Transformer.ipynb) | Attach [04 results](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-lstm-results) with exactly one `results/all_model_validation_predictions.csv`. Compare six models on matched targets. |
| [06 · Optimization](06_SmogSense_Optimization.ipynb) | Train variants on the frozen splits, then evaluate ensembles, outages and adaptive routing. Retain `SmogSense_06_Optimization_Final.zip`. |
| [07 · Uncertainty](07_SmogSense_Uncertainty.ipynb) | Attach [06 results](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-optimization-results). Train quantile models, validate warnings, evaluate the hybrid and export `SmogSense_07_Quantile_Hybrid_Final.zip`. |
| [08 · Data enhancement](08_SmogSense_Data_Enhancement.ipynb) | Audit V1, build V2 from OpenAQ and export `SmogSense_08_Data_Enhancement_Final.zip`. |
| [09 · PatchTST](09-smogsense-patchtst.ipynb) | Attach [Dataset V2](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-lahore-multi-station-dataset-v2). Compare temporal, spatial and recovery features. Export `SmogSense_09_PatchTST_Final.zip`. |
| [09B · Training duration](09B_SmogSense_Extended.ipynb) | Use the same extracted V2 dataset and GPU. No 09 weights required. Run all 13 cells and retain `SmogSense_09B_Extended_Final.zip` privately. |
| [10 · JEPA](10_SmogSense_JEPA.ipynb) | Attach extracted V2 and enable a GPU. Run all 14 code cells. No 09B weights or secrets are required. Keep `SmogSense_10_JEPA_Final.zip` private. |
| [11 · Multi-task learning](11_SmogSense_Multitask.ipynb) | Compares three single-task controls with joint learning on V2 across 12 standard and 16 winter runs. [Results](../results/11/all_metrics.csv) |
| [12 · Model selection](12_SmogSense_Final_Model_Selection.ipynb) | Combine exports from 08, 09, 09B, 10 and 11. Compare matched forecasts, check replay and freeze seven weights. [Selection](../results/12/ranking.csv) |
| [13 · Independent evaluation](13_SmogSense_Independent_Evaluation.ipynb) | Use the original 08 and frozen 12 exports. Check replay before evaluating the two holdouts. [Test results](../results/13/test_metrics.csv) |
| [14 · Data and error audit](14_SmogSense_Data_Error_Audit.ipynb) | Attach the V1 dataset and the 13 export. No training. Checks data quality, baselines and warning errors, then defines the daily labels. [Results](../results/14/v2_warning_rules.csv) |
| [15 · Daily baselines](15_SmogSense_Daily_Baselines.ipynb) | Attach the V1 dataset and the output of 14. Compares simple rules, logistic regression, gradient boosting and an LSTM. CPU is enough. [Results](../results/15/daily_comparison.csv) |
| [16 · Daily Transformer](16_SmogSense_Daily_Transformer.ipynb) | Attach V1 and the outputs of 14 and 15. Run all cells on CPU with internet off. Compare ablations and simulated outages, then freeze the models and cutoffs for 17. |
| [17 · Final test](17_SmogSense_Final_Test.ipynb) | Attach V1, the V2 evaluation dataset, the frozen 02–07 models and the outputs of 14 and 16. Trains nothing. The closing text was added after the run. [Results](../results/17/daily_test.csv) |

## Running 08 and 09

- **08** needs the original Lahore data, internet and an OpenAQ API key in Kaggle Secrets for live collection. Use the frozen V2 release to reproduce 09 because station feeds change.
- **09** needs one extracted V2 input with its manifest and original subfolders. Run all 20 code cells on a GPU. The V1 archives and API key are unnecessary. For recovery attach one trusted 09 backup with matching settings. Cell 1 copies missing checkpoint files. A saved notebook alone contains no fitted weights.
- Cells 1–10 establish baselines. Cells 11–15 tune within training. Cells 16–17 run the nine standard and twelve winter fits. Cells 18–20 report results and verify the export. Keep the final ZIP privately and preserve the executed notebook.
- One epoch in Cell 16 follows the selected temporal recipe. Five epochs in Cell 17 are fixed. 09B compares both budgets with internally selected schedules on standard validation.

## Before running 07

Extract the 06 archive so that `checkpoints/` and `results/` sit directly under the dataset root. The notebook searches for one copy each of `complete_robustness_comparison.csv`, `multi_seed_ensemble_predictions.csv`, `final_model_selection.json` and `ensemble_config.json`. Avoid attaching duplicate exports. If your dataset path differs, update the input roots including the final ZIP audit.

Keep the scaler and all seed-specific configurations with the private weights. Use the [checkpoint inventory](../checkpoints/README.md) to distinguish 06's E8 fallback from the 07 quantile fallback. The [validation guide](../results/README.md) explains the different sample counts.

The [dashboard](../dashboard/README.md) shows aggregates from Notebooks 13, 14, 16 and 17 in public mode and runs the published logistic regression. The private files add the LSTM, the test replay and the hourly networks.
