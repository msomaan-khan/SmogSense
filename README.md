# SmogSense

**How well can we forecast Lahore PM2.5 at 6, 12 and 24 hours, including when the sensor stops reporting?**

NUST SEECS · CS-419 Deep Learning · DL-06  
Huzaifa Ahadi (534539) and Muhammad Somaan Khan (501534)

[Architecture](ARCHITECTURE.md) · [Experiments](notebooks/README.md) · [Results](results/README.md) · [Data](data/README.md) · [Model settings](checkpoints/README.md) · [Roadmap](reports/README.md)

**Independent testing is complete.** [Notebook 12](notebooks/12_SmogSense_Final_Model_Selection.ipynb) froze the forecasting, warning and interval models. [Notebook 13](notebooks/13_SmogSense_Independent_Evaluation.ipynb) tested them on later dates and two previously unseen stations.

## Final test on a new year

[Notebook 17](notebooks/17_SmogSense_Final_Test.ipynb) opened the V1 test (April 2024 to March 2025) once, with every model and cutoff [published beforehand](results/16/frozen_system.json). At 18:00 the system warns if it expects at least one hour at or above 270 µg/m³ in the next 24 hours.

| Daily warning, 229 scored days | Precision | Recall | F1 |
|---|---:|---:|---:|
| Any reading ≥ 270 in the last 24 h | 79.4% | 79.4% | 0.794 |
| 24 h mean with a tuned cutoff | 74.2% | 94.8% | 0.833 |
| Logistic regression | 77.8% | 93.8% | 0.850 |
| **LSTM, main entry** | **79.6%** | 88.7% | 0.839 |
| Transformer | 74.1% | 88.7% | 0.808 |

The planned comparison was the LSTM against the 24-hour mean rule. The F1 difference is 0.006 (95% interval −0.036 to 0.047), so the two are level on this station. On twelve other stations the same LSTM scored 0.748 against 0.713, a gain of 0.035 (0.014 to 0.061). We had explored that later period before, so we call it a transfer check.

[Daily results](results/17/daily_test.csv) · [Hourly results and ablations](results/README.md#final-test) · [Transfer](results/17/v2_transfer.csv)

![Hourly error, hourly ablations and daily warning scores on the final test](results/17/final_test.png)

## Hourly forecasts on Dataset V2

| Test group | Forecast records | Model MAE | 24 h mean MAE | Precision | Recall | Interval coverage |
|---|---:|---:|---:|---:|---:|---:|
| Later dates, 10 development stations | 33,533 | 37.27 | 49.08 | 14.20% | 76.58% | 70.46% |
| Two unseen stations, full history | 47,897 | 27.75 | 37.40 | 33.14% | 90.04% | 81.05% |
| Two unseen stations, later dates | 6,777 | 36.93 | 49.33 | 13.59% | 76.12% | 69.28% |

The three-seed JEPA ensemble reduced temporal MAE by 11.80 µg/m³ versus the trailing 24-hour mean. The paired 95% block bootstrap interval for the reduction was 8.12–15.70 µg/m³. The last row is part of the second. All rows retain natural gaps and pool the three horizons.

**Update from Notebook 14.** The 24-hour mean was a weak reference. Against the same hour on the previous day, the MAE reduction is 5.92 µg/m³ (95% interval 3.13–8.78), or 13.7%. We also found that the upper bound of our quantile model warns better than the deployed warning head. On the same records it gives 33.1% precision, 74.2% recall and F1 0.457, compared with 14.2%, 76.6% and 0.240. We made this comparison after the test was opened. [Baselines](results/14/v2_baselines.csv) · [Warning rules](results/14/v2_warning_rules.csv)

**Warning limitation.** The temporal test recorded 9,896 false alarms and 1,638 correct alerts. The nominal 80% intervals also fell short on later dates. This research prototype is unsuitable for public health alerts.

[Detailed test results](results/README.md#independent-evaluation) · [Frozen settings](checkpoints/selection.json) · [Dashboard guide](dashboard/README.md)

![Independent forecast errors, outage effects, warning recall and interval coverage](results/13/independent_evaluation.png)

## Daily smog warning

We added a second task. At 18:00, will the station record at least one hour at or above 270 µg/m³ in the next 24 hours? [Notebook 15](notebooks/15_SmogSense_Daily_Baselines.ipynb) predicts each smog season using only earlier data from Dataset V1. The table covers 618 days in three seasons.

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| Any reading ≥ 270 in the last 24 h | 76.7% | 73.8% | 0.752 |
| 24 h mean with a tuned cutoff | 77.0% | 81.3% | 0.791 |
| Logistic regression | 78.4% | 81.3% | 0.798 |
| Gradient boosting | 83.3% | 74.8% | 0.788 |
| LSTM, three seeds | **84.2%** | 74.8% | 0.792 |

The LSTM raises the fewest false alarms, but no model clearly beats the 24-hour mean rule. The start of an episode is still hard to predict. These are development results from one station. They answer an easier question than the hourly warnings, so the two sets of scores can't be compared. The final test above uses later days.

[Full comparison](results/15/daily_comparison.csv) · [Smog starts](results/15/smog_starts.csv) · [Paired intervals](results/15/paired_differences.csv)

![Precision and recall of the daily warning methods on all days and on smog starts](results/15/daily_baselines.png)

### Daily Transformer and ablations

[Notebook 16](notebooks/16_SmogSense_Daily_Transformer.ipynb) compared the Transformer with the same daily baselines over 618 development days. Removing archived weather raised average precision from 0.746 to 0.864. The resulting Transformer caught 193 of 214 smog days but raised 90 false alarms. The LSTM caught 160 and raised 30 false alarms.

We selected the LSTM for the final V1 comparison because its average precision (0.880) exceeded the Transformer's. Logistic regression had the highest F1 (0.798). [Development scores](results/16/daily_transformer.csv) · [Ablations and outages](results/README.md#daily-transformer-and-ablations) · [Frozen settings](results/16/frozen_system.json)

## Run the dashboard locally

From the repository root, use a Python 3.12 virtual environment.

```bash
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

The public view runs on aggregate results. The Daily warning page also reads any day from the OpenAQ archive. The LSTM and the replay modes need [private files](dashboard/README.md#private-daily-files). There is no live sensor feed.

## Development experiments

## Does joint training help?

[Notebook 11](notebooks/11_SmogSense_Multitask.ipynb) compared joint training with three single-task models. On standard validation, joint training raised MAE from 16.53 to 17.13 µg/m³. It improved interval coverage from 59.96% to 65.51%, still below the 80% target. JEPA remains the leading V2 candidate for point forecasts by mean validation MAE.

Only three standard validation observations reached 270 µg/m³. Across four winter folds, the warning-only model achieved higher mean F1 than the joint model (0.266 vs 0.241). [Full results and limitations](results/README.md#11-multi-task-learning)

## Does self-supervised pretraining help?

[Notebook 10](notebooks/10_SmogSense_JEPA.ipynb) compared the same spatial PatchTST with and without JEPA pretraining. Both received five supervised epochs on the same V2 data. JEPA added five self-supervised epochs.

| Initialization | Validation MAE ± seed SD (µg/m³) | RMSE (µg/m³) |
|---|---:|---:|
| From scratch | 16.5270 ± 0.4595 | 23.5931 |
| JEPA | **16.3847 ± 0.2784** | **23.4599** |

Pretraining reduced mean MAE by **0.1423 µg/m³ (0.86%)**. It helped seeds 42 and 2026 but increased error for seed 123. The largest average gain was at 12 hours. This small validation gain needs confirmation on held-out data.

[Paired results](results/10/paired.csv) · [Method and limitations](results/README.md#10-jepa-pretraining)

## How much training helped?

[Notebook 09B](notebooks/09B_SmogSense_Extended.ipynb) compared one epoch, five epochs and a duration selected separately for each model and seed. **Among the Notebook 09B schedules, P2 Spatial at five epochs had the lowest mean validation MAE (16.5270 µg/m³) and RMSE (23.5931 µg/m³).** Its MAE fell 1.40% versus one epoch, improving at all three seeds. The five-epoch run was a planned comparison. Internal tuning chose one epoch for P2 each time.

| Validation MAE (µg/m³) | One epoch | Five epochs | Internally selected |
|---|---:|---:|---:|
| P1 Temporal | 17.0732 | 17.1291 | 17.0617 |
| P2 Spatial | 16.7625 | **16.5270** | 16.7625 |
| P3 Recovery | 17.0123 | 17.0626 | 17.2960 |

[Training duration results](results/README.md#09b-training-duration) · [Per-seed comparisons](results/09B/paired_mae.csv)

## Multi-station forecasting · Dataset V2

We trained on ten Lahore stations and held out College Road and Honda Gateway. Each model saw 72 hours of history. The spatial models used neighbours with a simulated one-hour reporting delay.

| PatchTST inputs | Validation MAE ± seed SD | Validation RMSE | Winter recall | Winter F1 |
|---|---:|---:|---:|---:|
| P1 · Local history | 17.0732 ± 0.5997 | 24.1289 | 53.07% | 0.4970 |
| P2 · Local and neighbouring readings | **16.7625 ± 0.4476** | **23.8113** | 51.92% | 0.4943 |
| P3 · Spatial recovery for gaps | 17.0123 ± 0.6583 | 23.9584 | **56.44%** | **0.5127** |

**P2 reduced mean MAE by 1.82% relative to P1** and beat P1 at each seed. Standard validation used one epoch per run, three seeds and 36,838 matched predictions per run. Error units are µg/m³. Only three observed validation values reached 270 µg/m³, so the warning columns come from a separate four-fold winter analysis with seed 42. P3 caught more extremes but generated 262 more false alarms than P2.

[Results and limitations](results/README.md#multi-station-experiments) · [Kaggle V2 input](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-lahore-multi-station-dataset-v2) · [Run instructions](notebooks/README.md#running-08-and-09)

![Validation error by horizon and station, winter extreme errors and a six-hour failure case](results/09/patchtst_comparison.png)

## Single-station forecasting · Dataset V1

Notebooks 01–07 use an earlier period and a different station. Their error values cannot establish whether PatchTST outperforms the hybrid. The hybrid supplies prediction intervals and warnings.

### What changed with the hybrid?

On eligible validation windows with naturally occurring gaps, the hybrid caught **87.18% of extreme forecast targets**. Compared with warning directly from E12E, it missed about 763 fewer targets per seed and produced about 1,128 additional false alarms. The point forecasts had nearly identical MAE.

| Strategy | MAE (µg/m³) | RMSE (µg/m³) | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| E12E ensemble | 44.83 | 70.48 | 60.11% | 64.20% | 61.96% |
| Quantile Transformer | 45.27 | 73.02 | 53.25% | 87.18% | 66.10% |
| **SmogSense Hybrid** | **44.82** | 70.48 | 53.25% | 87.18% | 66.10% |

[Mean scores](results/07/natural_hybrid_summary.csv) give equal weight to each of three seeds and three horizons. [Warning counts](results/07/natural_warning_counts.csv) sum forecast records across horizons per seed. A pollution episode can contribute multiple records. The two quantile-based strategies share the same warning rule, which explains their identical detection scores.

![Natural validation errors by horizon and outage duration, warning scores and counts](results/07/final_hybrid_comparison.png)

### How the V1 router works

We use 72 hours of PM2.5 history and local calendar features. Models trained with a missingness indicator also receive a flag for each missing reading. We count consecutive missing readings at the end of the input window.

| Trailing gap | Point forecast | Validation windows |
|---|---|---:|
| 0–5 hours | E12E weighted ensemble | 6,585 |
| 6–24 hours | Quantile Transformer median | 54 |
| Over 24 hours | Flag insufficient data and withhold the forecast | 111 |

For eligible windows, the Quantile Transformer provides a nominal 80% interval from P10 to P90. We flag a potential extreme when 0.45 × P50 + 0.55 × P90 reaches 270 µg/m³, the training 90th percentile. This is an experimental threshold.

**Forecast availability was 98.36%** (6,639 of 6,750 windows). This measures how often the system issued a forecast. [Interval coverage](results/README.md#uncertainty-and-outages) measures how often the interval contained the observation. No observed extreme targets occurred in the natural 6–24 hour gap group, so its recall remains unknown.

## Reproduce the experiments

For V1 we aligned hourly [OpenAQ](https://openaq.org/) observations from the US Diplomatic Post Lahore station with [Open-Meteo](https://open-meteo.com/) weather. Of 50,703 hours from May 2019 to March 2025, 37,468 had valid PM2.5 readings (73.90%). The chronological splits contain 35,492 training, 7,605 validation and 7,606 test hours.

1. Review [station coverage, attribution and private inputs](data/README.md). Historical observations represent a single site. Reporting delays are uncertain, and the weather comparison is retrospective.
2. Follow the [Kaggle run order](notebooks/README.md) and [checkpoint guide](checkpoints/README.md). Keep private datasets, weights and timestamped predictions outside Git.
3. From the repository root, run the aggregate validation and test checks with Python 3.10+ or install dependencies in a virtual environment for the full unit tests.

```bash
python scripts/check_results.py
python -m pip install -r requirements.txt
python -m pytest -q
```

## Remaining work

Verify the dashboard launcher on the presentation laptop and prepare the demonstration. Keep future model changes separate from the published holdout evaluation.

AI assistants supported experiment design, coding, debugging, analysis and documentation, including Notebooks 14–17. Saved experiment outputs provide the reported measurements.
