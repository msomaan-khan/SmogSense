# SmogSense

**How well can we forecast Lahore PM2.5 at 6, 12 and 24 hours, including when the sensor stops reporting?**

NUST SEECS · CS-419 Deep Learning · DL-06  
Huzaifa Ahadi (534539) and Muhammad Somaan Khan (501534)

[Architecture](ARCHITECTURE.md) · [Experiments](notebooks/README.md) · [Validation results](results/README.md) · [Data](data/README.md) · [Model settings](checkpoints/README.md) · [Roadmap](reports/README.md)

**Notebooks 01–07 are complete.** The current hybrid combines a point forecast with quantile intervals and extreme pollution warnings. We used validation data for model and warning selection. The chronological test split remains reserved for the final comparison.

## What changed with the hybrid?

On eligible validation windows with naturally occurring gaps, the hybrid caught **87.18% of extreme forecast targets**. Compared with warning directly from E12E, it missed about 763 fewer targets per seed and produced about 1,128 additional false alarms. The point forecasts had nearly identical MAE.

| Strategy | MAE (µg/m³) | RMSE (µg/m³) | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| E12E ensemble | 44.83 | 70.48 | 60.11% | 64.20% | 61.96% |
| Quantile Transformer | 45.27 | 73.02 | 53.25% | 87.18% | 66.10% |
| **SmogSense Hybrid** | **44.82** | 70.48 | 53.25% | 87.18% | 66.10% |

[Mean scores](results/07/natural_hybrid_summary.csv) give equal weight to each of three seeds and three horizons. [Warning counts](results/07/natural_warning_counts.csv) sum forecast records across horizons per seed. A pollution episode can contribute multiple records. The two quantile-based strategies share the same warning rule, which explains their identical detection scores.

![Natural validation errors by horizon and outage duration, warning scores and counts](results/07/final_hybrid_comparison.png)

## How a forecast works

We use 72 hours of PM2.5 history and local calendar features. Models trained with a missingness indicator also receive a flag for each missing reading. We count consecutive missing readings at the end of the input window.

| Trailing gap | Point forecast | Validation windows |
|---|---|---:|
| 0–5 hours | E12E weighted ensemble | 6,585 |
| 6–24 hours | Quantile Transformer median | 54 |
| Over 24 hours | Flag insufficient data and withhold the forecast | 111 |

For eligible windows, the Quantile Transformer provides a nominal 80% interval from P10 to P90. We flag a potential extreme when 0.45 × P50 + 0.55 × P90 reaches 270 µg/m³, the training 90th percentile. This is an experimental threshold.

**Forecast availability was 98.36%** (6,639 of 6,750 windows). This measures how often the system issued a forecast. [Interval coverage](results/README.md#uncertainty-and-outages) measures how often the interval contained the observation. No observed extreme targets occurred in the natural 6–24 hour gap group, so its recall remains unknown.

## Reproduce the experiments

We aligned hourly [OpenAQ](https://openaq.org/) observations from the US Diplomatic Post Lahore station with [Open-Meteo](https://open-meteo.com/) weather. Of 50,703 hours from May 2019 to March 2025, 37,468 had valid PM2.5 readings (73.90%). The chronological splits contain 35,492 training, 7,605 validation and 7,606 test hours.

1. Review [station coverage, attribution and private inputs](data/README.md). Historical observations represent a single site. Reporting delays are uncertain, and the weather comparison is retrospective.
2. Follow the [Kaggle run order](notebooks/README.md) and [checkpoint guide](checkpoints/README.md). Keep private datasets, weights and timestamped predictions outside Git.
3. From the repository root, run the aggregate validation check with Python 3.10+ or install dependencies in a virtual environment for the full unit tests.

```bash
python scripts/check_results.py
python -m pip install -r requirements.txt
python -m pytest -q
```

## Next experiments

We plan to compare **PatchTST**, **time-series JEPA** and a **multi-task Transformer** against the current hybrid before freezing model choices. The [architecture plan](ARCHITECTURE.md#planned-comparisons) specifies what each would test. Final testing, the [dashboard](dashboard/README.md), continued [local observation logging](data/observation_log.csv) and the final submission remain open.

AI assistance supported coding, debugging and documentation. Saved experiment outputs provide the reported measurements.
