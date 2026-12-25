# Reports and remaining work

The [interim report](SmogSense_Interim_Huzaifa&Somaan_.docx) and [interim experiment plan](interim_experiment_plan.md) record the earlier project stage. For the completed work through Notebook 13, see the [current architecture](../ARCHITECTURE.md) and [evaluation evidence](../results/README.md).

## Project milestones

| Stage | Deliverable |
|---|---|
| 08–09 · Completed | [V2 data and PatchTST evidence](../results/README.md#multi-station-experiments). The standard comparison used one epoch. |
| 09B · Completed | [Training duration](../results/README.md#09b-training-duration) compared 27 conditions. Carry five-epoch P2 forward as a validation reference. |
| 10 · Completed | [JEPA comparison](../results/README.md#10-jepa-pretraining) reduced mean validation MAE by 0.86% across three seeds. Retain both initializations as references. |
| 11 · Completed | [Multi-task evaluation](../results/README.md#11-multi-task-learning) improved interval coverage but increased standard MAE and reduced winter F1 relative to the respective controls. |
| 12 · Completed | [Frozen selection](../checkpoints/selection.json) covers the JEPA ensemble, joint warning head and adjusted quantile intervals. |
| 13 · Completed | [Independent tests](../results/README.md#independent-evaluation) cover later dates, unseen stations and simulated outages. |
| 14 · Completed | [Data and error audit](../results/README.md#data-and-error-audit) replaces the weak MAE reference and explains the low warning precision. |
| 15 · Completed | [Daily warning baselines](../results/README.md#daily-warning-baselines) compare simple rules, tabular models and an LSTM over three later seasons. |
| 16 · Completed | [Daily Transformer and ablations](../results/README.md#daily-transformer-and-ablations). The LSTM remains the main entry. |
| 17 · Completed | [Final test](../results/README.md#final-test) of the frozen models on the V1 test, with a transfer check on twelve stations. |
| Dashboard · Local prototype | [Streamlit](../dashboard/README.md) supports public results and a private demo. Windows presentation setup still needs confirmation. |
| Final submission | Address interim feedback, document changes to the dataset and local evidence, and package the report, source, settings, checkpoints and reproduction instructions. |

Continue the [observation log](../data/observation_log.csv) with dated, attributable evidence. Confirm that the evidence meets the course requirement. Keep observations separate from model training. Both team members should verify AI-assisted work, document contributions and prepare for individual explanations and live debugging.
