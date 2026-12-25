# Model configurations and private weights

This directory publishes settings. Run the [notebooks](../notebooks/README.md) or obtain authorized access to their private exports for fitted weights and scalers.

| Stage | Configuration |
|---|---|
| 02–04 | [Weather baseline](config.json), [pollution baseline](pollution_config.json), [LSTM](lstm_config.json) |
| 05 | [Temporal Transformer settings](transformer_config.json) transcribed from the executed notebook |
| 06 | [11 training configurations](optimization_configs.json) collected from seed 42 JSON files, [ensembles](ensemble_config.json), [E13C simulated policy](e13c_adaptive_config.json) |
| 07 | [Seed 42 quantile configuration](quantile_config.json), [warning rule](warning_config.json), [hybrid policy](smogsense_hybrid_config.json) |

## Restore V2 PatchTST

[Notebook 09 settings](patchtst_v2.json) summarize the selected recipe. Use the private `SmogSense_09_PatchTST_Final.zip` and check `manifest09.csv`. Match the feature set, fold and seed in `results/checkpoint_audit09.csv`. Rebuild with Cell 14's `make_local` and load the saved state strictly as in Cell 20. Preserve feature order and the training statistics in each checkpoint. The fixed-budget runs record the last epoch in the best-epoch field.

## Restore the hybrid

Use the private 07 final archive with its own `artifact_manifest.csv`. Verify each listed file's byte count and SHA256 before loading it. Only load trusted weights and scalers. The recorded quantile checkpoint hash belongs to the original seed 42 run.

- Each seed uses E6, E9, E11 and one Quantile Transformer. There are 12 weight files across seeds 42, 123 and 2026. The 06 export includes E8 for E13C. The 07 hybrid replaces that fallback with P50.
- For the point models, append `_best.pt` to the experiment name for seed 42, or `_seed_123_best.pt` and `_seed_2026_best.pt` for other seeds.
- Quantile weights are `quantile_transformer_best.pt`, `quantile_seed_123_best.pt` and `quantile_seed_2026_best.pt`. Use `quantile_config.json` for seed 42 and the corresponding seed-specific JSON for each other run.
- Use `pm25_scaler.joblib` fitted on observed training values. Restore the exact feature order from the model configuration. Follow Notebook 07 for model definitions, clipping, inverse transformation, routing and alert calculation.
- The metrics in the warning configuration describe weight selection on seed 42. See the [results guide](../results/README.md) for three-seed evaluation.

## Notebook 09B

Use the private `SmogSense_09B_Extended_Final.zip` and verify `manifest09B.json`. Map each [comparison](../results/09B/matched_runs.csv) to its checkpoint by filename. The [selected schedules](patchtst_09B_schedules.json) give one learning rate per epoch. One and Five use a constant 0.0003. Rebuild with `factory09b` using the checkpoint feature set, model configuration and seed. Shared filenames indicate reused fits.

## Notebook 10

Check the private `SmogSense_10_JEPA_Final.zip` against `manifest10.json`. The [JEPA settings](jepa.json) specify the model, seed list and pretraining schedule. Use the six supervised checkpoints for inference. Build the matching architecture with `build10(FEATURE, MC, seed, False)` and load the full supervised model state strictly, as in Cell 14. The three pretraining files are for transfer and recovery only.

## Notebook 11

[Multi-task configuration](multitask.json) records the feature order, model dimensions, normalization, loss weights, thresholds and seeds. The private SmogSense_11_Multitask_Final.zip contains 28 checkpoints. Verify the files against manifest11.json before reuse. [Validation metrics](../results/11/all_metrics.csv) identify each run by fold, arm and seed. Horizon 0 pools the three forecast horizons.

## Frozen V2 selection

[selection.json](selection.json) records the model roles, thresholds, feature order, training statistics and interval adjustments. [Source checkpoint inventory](../results/12/checkpoint_index.csv) lists the comparison models as well as the seven selected weights. Notebook 13 uses the private SmogSense_12_Model_Selection_Final.zip with its manifest and inference module. The [dashboard](../dashboard/README.md#private-hourly-demo) uses the compact weights. No fitted weights are included in this repository.
