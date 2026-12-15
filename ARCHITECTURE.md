# SmogSense architecture

## Current validation system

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

## Planned comparisons

These designs are candidates for validation. None contributes to the published hybrid scores.

```mermaid
flowchart TD
    A["Frozen chronological splits"] --> B["Training windows only"]
    B --> C["08 PatchTST"]
    B --> D["09 JEPA pretraining and forecasting"]
    B --> E["10 Multi-task Transformer"]
    C --> F["11 Matched validation and outage tests"]
    D --> F
    E --> F
    G["07 Hybrid reference"] --> F
    F --> H["Freeze models, routing and warnings"]
    H --> I["12 Held-out chronological evaluation"]
    H --> J["Dashboard inference"]
```

| Candidate | Starting design | Question and control |
|---|---|---|
| 08 · PatchTST | Divide 72 hours into 11 overlapping 12-hour patches at stride 6 without padding. Encode patches and predict three horizons. | Does patching reduce MAE and RMSE against an hourly Transformer with matched inputs and loss? |
| 09 · Time-series JEPA | Train a context encoder and predictor to estimate target embeddings from held-out temporal segments. Update the stop-gradient target encoder by exponential moving average. Fine-tune a three-horizon head. | Compare pretrained and randomly initialized versions of the same encoder, especially during outages. Keep all pretraining targets inside the training split. |
| 10 · Multi-task Transformer | Share an encoder across a Huber regression head, weighted binary cross-entropy exceedance head and pinball quantile head. Mask missing targets in every loss. | Compare with single-task heads and tune loss weights and warning thresholds on validation. Measure precision, missed extremes and false alarms alongside F1. |

## Selection protocol

- Reuse issue-time features, original observed targets, chronological splits and the 270 µg/m³ threshold. Exclude archived future weather. Match origin and target timestamps within each horizon before ranking.
- Report forecast errors, extreme MAE, precision, recall, F1 and alert counts. For interval models include coverage, width and interval score. Separate naturally observed gaps from controlled 0/6/12/24-hour simulations.
- Compare seed variability and inference cost. Select point forecasts and warnings separately where justified. Keep the current system if new candidates offer no useful improvement.
- Freeze preprocessing, checkpoints, ensemble weights, warning thresholds and outage rules before opening test results. Document coverage, abstentions, seasonal failures and limitations in the final report.
