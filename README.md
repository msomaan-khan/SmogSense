# SmogSense

**How well can we forecast Lahore’s PM2.5 levels 6, 12 and 24 hours ahead, and how often do we catch extreme pollution?**

NUST SEECS · CS-419 Deep Learning · DL-06  
Huzaifa Ahadi (534539) and Muhammad Somaan Khan (501534)

We completed the data pipeline, persistence baselines, two XGBoost configurations and a multi-horizon LSTM. **All scores below are from validation.** We are reserving the chronological test period for evaluation after we freeze the experiments.

## What we found

The pollution-only LSTM achieved the lowest mean absolute error (MAE) at 6 and 24 hours. At 12 hours, XGBoost with weather had lower MAE, while the LSTM caught more extreme hours. The LSTM detected **736 of 1,077** extreme hours against **571** for weather-enabled XGBoost, with **532 versus 320** false alarms.

| Model | 6 h MAE | 12 h MAE | 24 h MAE | 6 h recall | 12 h recall | 24 h recall |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 62.39 | 77.01 | 55.27 | 51.43% | 37.51% | **57.44%** |
| Seasonal persistence | 55.23 | 55.10 | 55.27 | 57.88% | 57.29% | **57.44%** |
| XGBoost with weather | 44.92 | **45.89** | 46.92 | 60.92% | 53.02% | 56.80% |
| XGBoost without weather | 46.34 | 47.85 | 47.48 | 59.82% | 52.09% | 54.06% |
| LSTM without weather | **44.45** | 47.39 | **46.35** | **70.51%** | **68.34%** | 56.26% |

MAE is in µg/m³. We compared all models at the same forecast times within each horizon, using 6,098, 6,093 and 6,191 observations respectively. The training 90th percentile of 270 µg/m³ defines an extreme hour for this experiment. At 24 hours both persistence rules use the same reading.

![Validation MAE, RMSE, extreme recall and F1 by forecast horizon](results/five_model_performance.png)

[Results and evaluation protocol](results/README.md) · [Full comparison](results/five_model_validation_comparison.csv) · [Warning counts](results/extreme_event_analysis.csv)

## Data and model

We aligned hourly [OpenAQ](https://openaq.org/) observations from the US Diplomatic Post Lahore station with [Open-Meteo](https://open-meteo.com/) weather. Of 50,703 hours from May 2019 to March 2025, 37,468 had valid PM2.5 readings (73.90%). We split the series chronologically into 35,492 training, 7,605 validation and 7,606 test hours.

The LSTM reads 72 hours of standardized PM2.5, a missingness flag and four local calendar features. We fitted the scaler on observed training values, filled missing standardized inputs with zero and excluded missing targets from the loss. Two 64-unit LSTM layers feed a linear head with three outputs. We restored epoch 4 after early stopping at epoch 11.

The station represents one location. Retrospective weather release times and station reporting delays remain unverified. The common comparison excludes some outages. Read the [data notes](data/README.md) for coverage, attribution, access and operational limitations.

## Reproduce the work on Kaggle

Use a separate working session for each notebook. If you already have the frozen splits and both checkpoint sets, start at 04.

| Notebook | Inputs and purpose |
|---|---|
| [01 · Preprocessing](notebooks/01_SmogSense_Data_Preprocessing.ipynb) | Set the Kaggle secret `OPENAQ_API_KEY` to repeat collection. Audit coverage and create chronological splits. |
| [02 · Baselines](notebooks/02_SmogSense_Baselines.ipynb) | Attach the private Lahore dataset. Evaluate persistence and train weather-enabled XGBoost. |
| [03 · Weather ablation](notebooks/03_SmogSense_Pollution_Only_Baseline.ipynb) | Use the same splits to train pollution-only XGBoost. |
| [04 · LSTM](notebooks/04_SmogSense_LSTM.ipynb) | Attach both [private inputs](data/README.md#storage-and-reproducibility). Train on a GPU, restore the best weights and compare all five models. |

The notebooks contain the original experiments and saved outputs. For local checks from the repository root, activate a Python virtual environment and run:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The [LSTM configuration](checkpoints/lstm_config.json) records the training environment. Keep model weights, private data and row-level predictions outside Git.

## Work in progress

We plan to compare a temporal Transformer with the LSTM, isolate weather and missingness effects, compare MSE with Huber loss, evaluate quantile intervals and simulate sensor outages. Final testing and the Streamlit dashboard remain pending. We are also maintaining the [observation log](data/observation_log.csv) separately from training data.

AI assistance supported coding, debugging and documentation. The reported measurements come from the saved experiment outputs.
