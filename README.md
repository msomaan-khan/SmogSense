# SmogSense

**PM2.5 forecasts and daily smog warnings for Lahore, Pakistan**

A school planning tomorrow’s outdoor activities needs to know whether pollution will spike. A monitoring team also needs to know when. We studied both questions, then tested what happens when stations stop reporting.

[Run the dashboard](#run-the-dashboard-locally) · [Explore the results](results/README.md) · [Read the notebooks](notebooks/README.md) · [Understand the models](ARCHITECTURE.md)

## What we learned

### The next 24 hours

At 18:00 Pakistan time, we ask whether any of the next 24 hourly readings will reach **270 µg/m³**. We chose this threshold from the training data. It has no official advisory status.

The LSTM caught **86 of 97 smog days**. Compared with a rule based on the previous 24 hours, it raised **10 fewer false alarms** and missed **6 more smog days**. That trade-off matters more to a school than the small difference in F1.

| Daily warning | False alarms | Missed days | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Any extreme reading yesterday | 20 | 20 | 79.4% | 79.4% | 0.794 |
| 24-hour mean with a tuned cutoff | 32 | 5 | 74.2% | 94.8% | 0.833 |
| Logistic regression | 26 | 6 | 77.8% | 93.8% | **0.850** |
| LSTM, selected before testing | 22 | 11 | **79.6%** | 88.7% | 0.839 |
| Transformer | 30 | 11 | 74.1% | 88.7% | 0.808 |

We could score **229 of 316 evenings (72.5%)** at one station between April 2024 and March 2025. The [planned LSTM comparison](results/17/primary_result.json) gave an F1 difference of +0.006 against the mean rule. The 95% interval spanned −0.036 to +0.047, so neither method had a clear advantage.

![Hourly error, effects of removing model components and daily warning scores](results/17/final_test.png)

The left panel shows how hourly errors rose on later dates. The middle panel shows the cost of removing missingness indicators. The right panel puts the daily scores alongside their uncertainty.

[Final test notebook](notebooks/17_SmogSense_Final_Test.ipynb) · [Daily results](results/17/daily_test.csv) · [Monthly breakdown](results/17/daily_by_month.csv) · [Three decisions](results/17/cases.png)

### A check at twelve other stations

We applied the same frozen models to 3,864 station-days. The LSTM scored 0.748 F1 and the mean rule scored 0.713. The [paired difference](results/17/v2_transfer_differences.csv) was +0.035 (95% interval +0.014 to +0.061). We had already studied this period, so this is a transfer check. [Compare stations](results/17/v2_transfer_stations.csv).

### Forecasting individual hours

On later dates at ten Lahore stations, the hourly system produced **33,533 forecasts** across three horizons. Its pooled mean absolute error was **37.27 µg/m³** and its root mean squared error was **53.69 µg/m³**.

| Mean absolute error (µg/m³) | 6 h | 12 h | 24 h | Pooled |
|---|---:|---:|---:|---:|
| SmogSense | 34.01 | 36.97 | 40.89 | **37.27** |
| Average of yesterday’s value and the rolling mean | 41.07 | 42.40 | 43.37 | 42.27 |
| Same hour yesterday | 43.00 | 43.23 | 43.35 | 43.19 |
| Trailing 24-hour mean | 46.76 | 48.56 | 51.95 | 49.08 |

Against the same hour yesterday, the [reduction in error](results/14/v2_baselines.csv) was 5.92 µg/m³ (95% interval 3.13–8.78). Our earlier figure of 11.80 used the weaker trailing mean. The strongest baseline in this table combined the two and narrowed the gap to 5.00 µg/m³.

**The hourly warnings had too many false alarms.** Only 14.2% of warnings were correct, with 76.6% recall and F1 of 0.240. After opening the test, we [compared alternative warning rules](results/14/v2_warning_rules.csv). The quantile upper bound reached 33.1% precision, 74.2% recall and F1 of 0.457 on the same records.

That failure led us to study the daily question. The two tasks use different targets, dates and stations. Their precision scores cannot measure improvement from one system to the other.

## Run the dashboard locally

Use Python 3.12 in a virtual environment. From the repository root, run

```bash
python -m pip install -r dashboard/requirements.txt
python dashboard/check_dashboard.py
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

![Daily warning page for 1 November 2024 with the outcome revealed](dashboard/assets/daily_warning.png)

The app opens on **Daily warning**. Choose an archived OpenAQ evening or upload an hourly CSV, then reveal what happened next. You can hide readings, see which hours the model relied on and change the last 24 hours. **City map** compares twelve stations, **Results** compares the methods and **How it works** explains the system. The public app uses logistic regression. The picture shows the private LSTM replay. The [dashboard guide](dashboard/README.md) covers Windows setup, CSV formats, private LSTM replay and hourly inference.

> **Research use only.** The dashboard has no live sensor feed. Do not use its warnings to make health or school closure decisions.

## Explore the project

| Question | Where to look |
|---|---|
| Which stations and hours did we include? | [Datasets, gaps and permissions](data/README.md) |
| Why did we choose these models? | [Architecture](ARCHITECTURE.md) and [development comparisons](EXPERIMENTS.md) |
| How can I reproduce the work? | [Reproduction guide](REPRODUCING.md), [notebooks](notebooks/README.md) and [model files](checkpoints/README.md) |
| Which results support each claim? | [Evaluation tables and figures](results/README.md) |
| What changed after the interim report? | [Project history](reports/README.md) |

## Team

Huzaifa Ahadi (534539) and Muhammad Somaan Khan (501534)

NUST SEECS · CS-419 Deep Learning · DL-06

We used AI assistants for experiment design, coding, debugging, analysis and documentation. The executed notebooks and exported results provide the evidence for the reported measurements.
