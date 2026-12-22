# SmogSense architecture

## Dataset V1 · Hybrid validation system

[Notebook 07](notebooks/07_SmogSense_Uncertainty.ipynb) runs the policy below for each seed independently. The router selects the point estimate. The quantile model supplies the interval and alert for every eligible forecast.

```mermaid
flowchart TD
    A["72 hourly readings and calendar features"] --> B["Count trailing missing hours"]
    B -->|Over 24| C["Insufficient data"]
    B -->|0 to 24| D["Quantile Transformer"]
    B -->|0 to 5| E["E12E ensemble"]
    E --> F["Point estimate"]
    D -->|P50 for 6 to 24 hour gaps| F
    D --> G["P10 to P90 interval"]
    D --> H["Weighted P50 and P90 warning"]
    F --> I["6, 12 and 24 hour forecasts"]
    G --> I
    H --> I
```

The input clock uses local hour and month encoded as sine and cosine. We standardize PM2.5 using observed training values and fill missing standardized readings with zero. A separate target mask excludes unavailable observations from training and scoring. E9 and E11 omit the **input** missingness flag but still mask missing **targets**.

| Component | Inputs and objective | Role |
|---|---|---|
| E9 | Five features, Huber loss, learning rate 0.001 | 40% of E12E |
| E11 | Five features, Huber loss, learning rate 0.0003 | 30% of E12E |
| E6 | Six features including missingness, MSE with 3× extreme weight | 30% of E12E |
| Quantile Transformer | Six features, masked pinball loss, learning rate 0.0003 | Three ordered quantiles per horizon |

The encoders use 64-dimensional embeddings, four attention heads, two layers, a 128-unit feedforward block and 0.1 dropout. E12E combines forecasts from the same seed. Reported stability statistics average evaluations over seeds 42, 123 and 2026.

For each horizon we compute **0.45 × P50 + 0.55 × P90** in µg/m³ and trigger at **≥ 270**. This score is a concentration-based decision rule. It does not estimate an exceedance probability. We selected the weight by mean validation F1 over 21 candidates on seed 42 and held it fixed for the other seeds and outage experiments.

[Ensemble weights](checkpoints/ensemble_config.json) · [Routing policy](checkpoints/smogsense_hybrid_config.json) · [Warning selection](checkpoints/warning_config.json)

## Dataset V2 · PatchTST

[Notebook 09](notebooks/09-smogsense-patchtst.ipynb) predicts 6, 12 and 24 hours ahead for each development station. A shared encoder processes each channel independently before attention pooling and feature fusion.

```mermaid
flowchart TD
 A["72 hours of local history and calendar features"] --> B["P1 · 8 channels"]
 A --> C["P2 · 12 channels"]
 A --> D["P3 · 11 channels"]
 E["Other development stations at t − 1 hour"] --> C
 E --> D
 B --> F["Mask-aware RevIN and 11 overlapping patches per channel"]
 C --> F
 D --> F
 F --> G["Two Transformer layers → attention pooling → feature fusion"]
 G --> H["Three point forecasts rescaled to µg/m³"]
```

P2 adds the neighbour estimate, availability, neighbour fraction and missing duration. P3 substitutes the estimate at missing local inputs and retains the missing flag. RevIN computes local statistics only from observed history. Calendar features keep their original encoding. Missing targets contribute no loss. The V2 warning applies the threshold to point forecasts directly.

The selected P1G configuration uses 12-hour patches at stride 6, 64 embedding dimensions, four heads, dropout 0.2 and masked Huber loss. [Run settings](checkpoints/patchtst_v2.json) distinguish standard validation from exploratory winter folds.

## Notebook 09B · Training duration

Each feature set and seed used its own internal MAE run with up to 50 epochs and patience seven. We replayed the selected learning rates from scratch on the full training period and compared them with one and five epochs at 0.0003. Identical schedules shared a checkpoint. The [five-epoch P2 control](results/09B/summary.csv) led standard validation. The [internally selected schedules](checkpoints/patchtst_09B_schedules.json) chose one epoch for all P2 seeds. Keep these results separate from the single-seed winter analysis.

## Notebook 10 · JEPA pretraining

The [time-series adaptation](notebooks/10_SmogSense_JEPA.ipynb) of [JEPA](https://arxiv.org/abs/2301.08243) uses local PM2.5 within each station’s training period. Each 72-hour example contains 48 context hours with at least 36 observed readings and 24 fully observed hidden hours. Scaling uses context only. Seven context patches and three hidden patches exclude the boundary-crossing patch.

A predictor maps online context embeddings to three target embeddings. The target encoder receives no gradients and tracks the online weights with EMA momentum 0.996. Smooth L1 prediction loss and a variance penalty train the online branch. Only the patch embedding, Transformer layers and encoder normalization transfer to P2. Both arms start with identical downstream heads within each seed and fine-tune all parameters for five epochs.

[Settings](checkpoints/jepa.json) · [Matched evaluation](results/README.md#10-jepa-pretraining)

## Notebook 11 · Multi-task learning

[Notebook 11](notebooks/11_SmogSense_Multitask.ipynb) uses a shared spatial PatchTST encoder with 12 input features, 72 hours of history, mask-aware RevIN and 12-hour patches at stride 6. Each head predicts at 6, 12 and 24 hours. Missing targets are excluded from the losses.

| Head | Objective | Joint loss weight |
|---|---|---:|
| Point | Huber regression | 1.0 |
| Warning | Weighted binary cross-entropy for PM2.5 ≥ 270 µg/m³ | 0.1 |
| Interval | Pinball loss for P10, P50 and P90 | 0.5 |

Each single-task control trains one objective. All four models use five epochs. The warning score cutoff is 0.5. [Configuration](checkpoints/multitask.json) · [Evaluation](results/README.md#11-multi-task-learning)

## Planned comparisons

| Candidate | Starting design | Question and control |
|---|---|---|
| Hourly V2 control | Use matched inputs, loss and training budgets with an hourly Transformer. | Does patching itself help? |

## Selection protocol

- Reuse issue-time features, original observed targets, chronological splits and the 270 µg/m³ threshold. Exclude archived future weather. Match origin and target timestamps within each horizon before ranking.
- Report forecast errors, extreme MAE, precision, recall, F1 and alert counts. For interval models include coverage, width and interval score. Separate naturally observed gaps from controlled 0/6/12/24-hour simulations.
- Compare seed variability and inference cost. Select point forecasts and warnings separately where justified. Keep the current system if new candidates offer no useful improvement.
- Freeze preprocessing, checkpoints, ensemble weights, warning thresholds and outage rules before opening test results. Document coverage, abstentions, seasonal failures and limitations in the final report.
