# Kaggle run order

Start each notebook in a fresh working directory. The links below point to executed notebooks with saved outputs. Use the same private [Lahore splits](../data/README.md#storage-and-reproducibility) for 02–07. Use a GPU for the PyTorch runs.

| Notebook | Additional input and purpose |
|---|---|
| [01 · Preprocessing](01_SmogSense_Data_Preprocessing.ipynb) | Add `OPENAQ_API_KEY` in Kaggle Secrets for collection. Align hourly readings and weather, audit gaps and freeze splits. |
| [02 · Baselines](02_SmogSense_Baselines.ipynb) | Persistence, seasonal persistence and weather-enabled XGBoost. Retain the baseline export. |
| [03 · Pollution only](03_SmogSense_Pollution_Only_Baseline.ipynb) | Remove weather from XGBoost. Combine the exports from 02 and 03 in the private baseline input. |
| [04 · LSTM](04_SmogSense_LSTM.ipynb) | Attach [baseline checkpoints](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-baseline-checkpoints). Train the LSTM and align the five forecasts. |
| [05 · Temporal Transformer](05_SmogSense_Temporal_Transformer.ipynb) | Attach [04 results](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-lstm-results) with exactly one `results/all_model_validation_predictions.csv`. Compare six models on matched targets. |
| [06 · Optimization](06_SmogSense_Optimization.ipynb) | Train variants on the frozen splits, then evaluate ensembles, outages and adaptive routing. Retain `SmogSense_06_Optimization_Final.zip`. |
| [07 · Uncertainty](07_SmogSense_Uncertainty.ipynb) | Attach [06 results](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-optimization-results). Train quantile models, validate warnings, evaluate the hybrid and export `SmogSense_07_Quantile_Hybrid_Final.zip`. |

## Before running 07

Extract the 06 archive so that `checkpoints/` and `results/` sit directly under the dataset root. The notebook searches for one copy each of `complete_robustness_comparison.csv`, `multi_seed_ensemble_predictions.csv`, `final_model_selection.json` and `ensemble_config.json`. Avoid attaching duplicate exports. If your dataset path differs, update the input roots including the final ZIP audit.

Keep the scaler and all seed-specific configurations with the private weights. Use the [checkpoint inventory](../checkpoints/README.md) to distinguish 06's E8 fallback from the 07 quantile fallback. The [validation guide](../results/README.md) explains the different sample counts.

Future experiments are specified in the [architecture plan](../ARCHITECTURE.md#planned-comparisons).
