# SmogSense interim architecture and experiment plan

> **Progress update · 22 December 2026.** [Notebooks 08–11](../results/README.md#multi-station-experiments) have since completed development evaluation. The dated plan below records the interim stage. See the [current roadmap](README.md) for remaining experiments.

**CS 419 · DL-06 · 16 December 2026**  
[Notebooks 01–07](../notebooks/README.md) are complete. All model scores below come from validation. The chronological test period remains reserved for final evaluation.

## Research questions

1. How much do weather inputs, missingness indicators and robust losses improve Lahore PM2.5 forecasts at 6, 12 and 24 hours?
2. Can quantile forecasts detect more extreme hours during sensor outages, and how many additional false alarms does that produce?

## Data and leakage controls

[Notebook 01](../notebooks/01_SmogSense_Data_Preprocessing.ipynb) aligned OpenAQ sensor 25135 with Open-Meteo historical weather on an hourly UTC grid. The station covers several winters, but one site cannot establish citywide performance. Of 50,703 hours, 37,468 had numeric PM2.5 readings. Another 8,997 had null values and 4,238 had no source record.

| Frozen split | UTC dates | Hours |
|---|---|---:|
| Training | 22 May 2019 – 9 Jun 2023 | 35,492 |
| Validation | 9 Jun 2023 – 21 Apr 2024 | 7,605 |
| Test | 21 Apr 2024 – 4 Mar 2025 | 7,606 |

See [data documentation](../data/README.md) for exact hourly boundaries and restricted dataset access. Each window uses 72 hours through the forecast origin. Training observations determine scaling and the extreme threshold of **270 µg/m³**. A missing standardized input takes zero and an optional binary flag. A separate target mask always excludes missing labels from training and evaluation.

Archived weather release times and station reporting delays remain unverified. Weather comparisons are retrospective. The [supplementary observation log](../data/observation_log.csv) contains published city AQI snapshots outside the training period. These provide context only and never serve as hourly PM2.5 labels.

## Completed experiments

| Notebooks | Investigation | Evidence |
|---|---|---|
| 02–05 | Persistence, daily seasonal persistence, XGBoost with and without weather, LSTM and temporal Transformer | [Six-model comparison](../results/05/six_model_validation_comparison.csv) |
| 06 | Eleven Transformer variants, five ensembles, three adaptive strategies and simulated outages | [Optimization results](../results/06/) |
| 07 | Quantile forecasting, warning selection, hybrid routing and natural outages | [Uncertainty and hybrid results](../results/07/) |

The LSTM uses two recurrent layers with 64 hidden units. The Transformer uses 64-dimensional embeddings, two encoder layers, four attention heads, a 128-unit feedforward block and 0.1 dropout. The point head maps the final token to three horizons. The quantile head produces ordered P10, P50 and P90 estimates per horizon.

We compared masked MSE, Huber loss with δ = 1 in standardized units, and losses with triple weight on extremes. The quantile model minimizes masked pinball loss, averaging `max(q × u, (q − 1) × u)` over observed targets and quantiles, where `u = actual − prediction`. We selected point checkpoints by validation MAE and quantile checkpoints by validation pinball loss.

### Controlled comparisons

The initial comparison uses seed 42 and 18,382 matched origin–horizon pairs. MAE values below are in µg/m³, averaged equally across horizons.

| Change | Validation finding |
|---|---|
| Add historical weather | Transformer MAE fell from 46.74 to 46.52. The gain was small. |
| Replace MSE with Huber | MAE fell from 46.74 to 45.91, but 12-hour recall fell from 60.54% to 47.08%. |
| Add the input flag at learning rate 0.0003 with Huber loss | With no added gap, MAE rose from 45.30 to 45.60. With a 24-hour gap, it fell from 60.52 to 52.89. |
| Vary the forecast horizon | The Transformer led on 6-hour MAE, weather XGBoost at 12 hours and the LSTM at 24 hours. Both persistence rules coincide at 24 hours. |

## Current forecasting and warning policy

The [hybrid](../ARCHITECTURE.md) counts consecutive missing hours at the end of each input window. It uses the E12E ensemble for 0–5 hours (40% E9, 30% E11, 30% E6), the quantile median for 6–24 hours and withholds forecasts beyond 24 hours. The quantile model supplies the central 80% interval and every eligible warning.

**Issue a warning when 0.45 × P50 + 0.55 × P90 ≥ 270 µg/m³.** The score measures concentration. We selected the P90 weight from [21 candidates](../results/07/warning_score_summary.csv) using mean validation F1 on seed 42, then held it fixed across seeds and outages. Weights 0.50 and 0.55 gave nearly identical F1 scores of 0.6563 and 0.6564.

### Natural outages and warning costs

[Eligible validation results](../results/07/natural_hybrid_summary.csv) average three horizons and seeds 42, 123 and 2026. Each seed has 19,217 observed targets across 6,639 eligible windows (98.36% coverage).

| Strategy | MAE | RMSE | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| E12E | 44.8327 | 70.4803 | 60.11% | 64.20% | 0.6196 |
| Quantile Transformer | 45.2730 | 73.0236 | 53.25% | 87.18% | 0.6610 |
| SmogSense Hybrid | 44.8205 | 70.4838 | 53.25% | 87.18% | 0.6610 |

The warning rule accounts for the recall gain. Relative to E12E, it detected about 763 more extreme targets and generated about 1,128 additional false alarms per seed. Routing improved MAE by only 0.0122 µg/m³. Just 54 windows switched models and 111 were withheld. None of the 105 observed targets in switched windows were extreme, so recall in that group is undefined.

In a separate [controlled outage experiment](../results/07/hybrid_outage_summary.csv), increasing the simulated gap from zero to 24 hours raised MAE from 44.93 to 51.68. Interval coverage shifted from 82.04% to 80.38% as mean width increased from 153.08 to 175.61 µg/m³.

## Next experiments

**Notebook 08 — data audit and expansion.** Preserve the frozen splits. Check new station IDs, units, averaging periods, timestamps, receipt times and overlap before combining sources. Collect independent PM2.5 observations with documented provenance where feasible. Confirm reuse permissions before redistribution. Review provider flags separately from missing values. The interim audit excluded 201 flagged validation targets per seed with predictions fixed. MAE changed from 44.82 to 44.90 and recall remained 87.18%. Retraining sensitivity remains open.

| Planned model | Controlled comparison | Question |
|---|---|---|
| PatchTST | Temporal patches versus hourly tokens with the same history | Can patching reduce forecast error or inference cost? |
| JEPA-style pretraining | Pretrained versus randomly initialized encoder with the same downstream head | Does learning from training-only context improve robustness to missing hours? |
| Multi-task model | Joint forecasting and extreme classification versus forecasting alone | Can a warning head improve precision at comparable recall? |

Use the same forecast origins, observed labels, horizons and seeds within each comparison. Record training budgets and inference cost. Evaluate natural gaps separately from simulated 0-, 6-, 12- and 24-hour gaps. Report MAE, RMSE, extreme MAE, precision, recall, F1, alert counts, coverage and abstentions. For interval forecasts also report width and interval score.

Earlier choices share validation data. Check sensitivity on successive time blocks and report seed variability. Freeze preprocessing, checkpoints, ensemble weights, warning rules and routing before a single final test evaluation. Inspect seasonal failures and demonstrate the three horizons, uncertainty intervals and insufficient-data state in the planned dashboard.
