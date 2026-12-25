# Reproducing SmogSense

[Project overview](README.md) · [Notebook dependencies](notebooks/README.md) · [Dashboard setup](dashboard/README.md)

You can inspect the published scores, check their arithmetic and run the public dashboard without downloading any station records. Rebuilding the trained models requires the original datasets and private exports.

## 1. Check the published evidence

Run commands from the repository root. The first check uses only Python’s standard library.

```bash
python scripts/check_results.py
```

This checks earlier experiment grids, model selection and the independent evaluation through Notebook 13. To check later results and the Python modules, install the project dependencies in a separate environment. We use Python 3.12 for local checks.

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The [published results tests](tests/test_published_results.py) recompute daily precision, recall and F1 from counts, reconcile monthly totals and check the primary comparison against the frozen plan. These checks work from aggregate files. They cannot establish the accuracy of the underlying sensor measurements.

## 2. Trace a result

For example, the [daily test table](results/17/daily_test.csv) gives the LSTM 86 true positives, 22 false positives and 11 false negatives. Precision is 86 / 108 and recall is 86 / 97. F1 is 172 / 205, or 0.839.

The [primary result](results/17/primary_result.json) compares the LSTM with the mean rule using unrounded scores. Use the paired interval in that file when discussing the difference. Subtracting the limits of two separate model intervals would ignore the fact that the models faced the same evenings.

| Evidence | What to check |
|---|---|
| [Daily protocol](results/14/daily_protocol.json) | Threshold, time zone, minimum observed hours and split hashes |
| [Development comparison](results/15/daily_comparison.csv) | Baselines on 618 days |
| [Frozen system](results/16/frozen_system.json) | Main model, cutoffs and seeds |
| [Final protocol](results/17/final_protocol.json) | Test identity, software versions and whether any fitting took place |
| [Validation replay](results/17/validation_replay.csv) | Whether restored models reproduce earlier scores |

## 3. Check the dashboard

```bash
python -m pip install -r dashboard/requirements.txt
python dashboard/check_dashboard.py
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

The checker ends with `Dashboard checks passed.` when the available checks succeed. It exercises the results and hourly pages and tests how the daily rule responds to clean air, smog and missing readings. The LSTM replay check runs only when the [private daily files](dashboard/README.md#private-daily-files) are installed.

## 4. Rebuild experiments with authorized inputs

Follow the [notebook guide](notebooks/README.md) in order, including 09B. Match each export to its manifest and keep only one copy of each input attached. A fresh OpenAQ download can differ from the frozen release. Record the dataset version, notebook version, dependency versions and seed for any new run.

For a code walkthrough, [baselines.py](src/smogsense/baselines.py) implements persistence, [evaluation.py](src/smogsense/evaluation.py) aligns hourly comparisons and [lstm.py](src/smogsense/lstm.py) defines a recurrent model and masked loss. The executed notebooks contain additional experiment-specific implementations.

Keep raw measurements, per-record predictions, private model files and credentials outside Git. The [data guide](data/README.md) describes redistribution limits. The [checkpoint guide](checkpoints/README.md) identifies the files required for inference.

## 5. Preserve the evaluation history

Notebook 13 opened the V2 holdouts. Notebook 14 explored alternative warning rules on those records. Notebook 17 evaluated the frozen V1 models and checked transfer on a previously explored V2 period. A later model tuned against these outcomes needs fresh observations for an independent evaluation.
