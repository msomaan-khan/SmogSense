# Reports and project history

[Project overview](../README.md) · [Final results](../results/README.md#final-test) · [Dashboard](../dashboard/README.md)

Read the [final report (PDF)](SmogSense_Final_Report.pdf) for the methods and results. The [original experiment plan](interim_experiment_plan.md) records what we proposed at the interim deadline.

## What changed after the interim report?

| Stage | Decision and evidence |
|---|---|
| 01–07 | We used one Lahore station to compare [hourly baselines and neural models](../EXPERIMENTS.md). We reserved a later period for final testing. |
| 08–11 | We added [twelve stations](../data/README.md) and tested neighbouring readings, training duration, pretraining and multiple prediction tasks. |
| 12–13 | We [froze the hourly system](../checkpoints/selection.json) and checked performance on [later dates and unseen stations](../results/README.md#independent-evaluation). |
| 14 | We compared stronger baselines and examined [why the hourly warnings failed](../results/README.md#data-and-error-audit). That analysis motivated a separate daily question. |
| 15–16 | We tested daily baselines and a Transformer across development seasons. We [recorded the LSTM comparison](../results/16/frozen_system.json) before scoring the final period. |
| 17 | We [evaluated the frozen models](../notebooks/17_SmogSense_Final_Test.ipynb) and checked how the daily models transferred to twelve stations. |

## Reading the final evidence

The [opening record](../results/17/test_opened.json) identifies the V1 test period and the observations flagged as sensor faults. The [protocol](../results/17/final_protocol.json) records that training and cutoff changes were disabled. The [primary comparison](../results/17/primary_result.json) gives the paired difference and uncertainty interval.

The [observation log](../data/observation_log.csv) documents published city AQI readings for context. We excluded it from training and scoring.

The [reproduction guide](../REPRODUCING.md) explains which parts can be checked from a public checkout.
