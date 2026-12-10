# SmogSense
Robust and Uncertainty-Aware Deep Learning for PM2.5 Forecasting in Pakistan.

**NUST CS-419 — DL-06 | Work in progress**

## Research question
Do weather features, missingness-aware inputs and robust loss functions improve Lahore PM2.5 forecasting and robustness to sensor outages compared with persistence and neural baselines?

## Roadmap
1. Acquire and audit real hourly Lahore PM2.5 observations (station, units, dates, license, gaps).
2. Combine historical PM2.5 and weather; avoid future observed weather unavailable at forecast time.
3. Freeze chronological train/validation/test splits and fit preprocessing on training only.
4. Evaluate persistence, seasonal naive, and gradient boosting baselines.
5. Train LSTM and temporal Transformer models for 6-, 12- and 24-hour forecasts.
6. Test weather fusion, missingness indicators, Huber vs MSE loss and masking augmentation with controlled ablations.
7. Evaluate MAE, RMSE, extreme-event recall, missing-sensor robustness, and quantile prediction coverage.
8. Build a Streamlit demonstration and document reproducible results.

## Quick start
```bash
python -m venv .venv
pip install -r requirements.txt
pytest -q
```

Start with `notebooks/01_SmogSense_Data_Preprocessing.ipynb` for the station coverage audit, weather synchronization, chronological splits, and initial persistence baseline. The complete notebook is prepared in Kaggle and will be pushed separately.

## Structure
- `notebooks/` — dataset inspection and model experiments
- `src/smogsense/` — reusable code
- `tests/` — unit tests
- `data/raw/`, `data/processed/` — local data (do not commit raw data without permission)
- `reports/`, `results/` — evidence and findings
- `dashboard/` — Streamlit prototype

## Academic integrity
Acknowledge public notebooks, license compatible reuse, disclose AI assistance and report only actual reproducible experiments. This repository has **no trained model or verified accuracy results yet**.
