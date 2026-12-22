# Reports and remaining work

The [interim report](SmogSense_Interim_Huzaifa&Somaan_.docx) and [interim experiment plan](interim_experiment_plan.md) record the earlier project stage. For the completed work through Notebook 11, see the [current architecture](../ARCHITECTURE.md) and [validation evidence](../results/README.md).

## Proposed milestones

| Stage | Deliverable |
|---|---|
| 08–09 · Completed | [V2 data and PatchTST evidence](../results/README.md#multi-station-experiments). The standard comparison used one epoch. |
| 09B · Completed | [Training duration](../results/README.md#09b-training-duration) compared 27 conditions. Carry five-epoch P2 forward as a validation reference. |
| 10 · Completed | [JEPA comparison](../results/README.md#10-jepa-pretraining) reduced mean validation MAE by 0.86% across three seeds. Retain both initializations as references. |
| 11 · Completed | [Multi-task evaluation](../results/README.md#11-multi-task-learning) improved interval coverage but increased standard MAE and reduced winter F1 relative to the respective controls. |
| 12 · Planned | Freeze selections on matched development samples. Score temporal and spatial holdouts separately. Report failures, coverage and inference cost. |
| Prototype | Demonstrate [6/12/24-hour forecasts](../dashboard/README.md) on unseen inputs and document inference time. |
| Final submission | Address interim feedback, document changes to the dataset and local evidence, and package the report, source, settings, checkpoints and reproduction instructions. |

Continue the [observation log](../data/observation_log.csv) with dated, attributable evidence. Confirm that the evidence meets the course requirement. Keep observations separate from model training. Both team members should verify AI-assisted work, document contributions and prepare for individual explanations and live debugging.
