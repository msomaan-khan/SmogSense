# Lahore air quality data

[Project overview](../README.md) · [Run order](../notebooks/README.md) · [Evaluation guide](../results/README.md)

| Source | What we measured | What it can tell us |
|---|---|---|
| V1 · one station, 2019–2025 | 37,468 valid PM2.5 readings across 50,703 hours | How a model handles different winters at the same site |
| V2 · twelve stations, 2025–2026 | 93,415 valid readings across 106,224 station-hours | How forecasts transfer across dates and locations |
| [Observation log](observation_log.csv) | 63 published AQI readings on 54 dates | Local context for reported pollution episodes |

We kept V1 and V2 separate. Their stations, time periods and gap patterns differ. All concentrations are in µg/m³. The observation log mixes AQI scales and does not supply concentration labels.

## What counts as a scored evening?

The [daily protocol](../results/14/daily_protocol.json) uses 72 hours of history, at least one reading in the most recent 24 hours and at least 18 observed hours in the next 24. Missing target hours remain missing. An extreme in an unobserved hour can therefore go undetected.

We scored 229 of 316 V1 test evenings. This fraction describes evaluation coverage. It differs from the fraction of valid hourly readings and from the share of observations inside a prediction interval.

We flagged runs of at least 24 identical readings as sensor faults. Flagging the entire run uses hindsight because the first repeated value cannot establish how long the run will last. The [opening record](../results/17/test_opened.json) lists 150 affected readings. Keeping them [left the daily F1 scores unchanged](../results/17/daily_test_with_stuck.csv).

## Dataset V2 · Lahore monitoring network

[Notebook 08](../notebooks/08_SmogSense_Data_Enhancement.ipynb) selected six AirGradient and six Hawanama stations across five distance bands. Both providers appear in every band. These are secondary OpenAQ measurements. The separate AQI log supplies context only.

The [station audit](../results/08/station_quality_summary.csv) counts 93,415 valid measurements out of 106,224 possible station-hours (87.94%). The synchronized hourly series runs from 18 November 2025 at 15:00 UTC through 22 November 2026 at 10:00 UTC. [Split boundaries](../results/08/v2_split_summary.csv) use inclusive timestamps.

| Partition | Stations | Hours per station | Station-hours |
|---|---:|---:|---:|
| Training | 10 | 6,196 | 61,960 |
| Validation | 10 | 1,328 | 13,280 |
| Temporal test | 10 | 1,328 | 13,280 |
| Spatial holdout | 2 | 8,852 | 17,704 |

[Notebook 13](../notebooks/13_SmogSense_Independent_Evaluation.ipynb) tested the ten development sites from 28 September 2026 03:00 through 22 November 2026 10:00 UTC. At unseen sites the model can use each site's local history. Only development sites supply neighbours. The final-period subset of the two new sites overlaps the full spatial test. [Target availability](../results/13/Temporal_availability.csv) counts forecast records per horizon.

College Road and Honda Gateway are excluded from development, including neighbour inputs. Both are in the 15–20 km band, limiting geographic generalization. Fit scalers inside each training period. Keep original missing targets masked. Inverse-distance estimates required at least three other reporting stations. The assumed one-hour delay has not been verified against receipt times.

The training P90 was 262 µg/m³. We retained 270 for continuity with V1. See [threshold counts](../results/08/extreme_sample_availability.csv) and [Kaggle V2](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-lahore-multi-station-dataset-v2). Access may require permission. Keep raw data and individual predictions private pending redistribution review.

## Dataset V1 · Historical single station

## Sources and station selection

We collected hourly PM2.5 measurements for Lahore from OpenAQ and matched them with historical meteorological data from Open-Meteo. We selected the US Diplomatic Post Lahore monitoring station (location ID 8664, sensor ID 25135) after comparing the historical records of available stations. Its longer observation period made it suitable for studying seasonal pollution patterns.

The station is located at approximately 31.560078° N, 74.33589° E. PM2.5 is measured in µg/m³.

## Data quality

The preprocessing audit produced the following summary:

| Attribute | Value |
|---|---:|
| Observation period (UTC) | 2019-05-22 22:00 to 2025-03-04 12:00 |
| Expected hourly records | 50,703 |
| Downloaded hourly records | 46,465 |
| Valid PM2.5 observations | 37,468 |
| Missing or invalid hourly observations | 13,235 |
| Valid observation coverage | 73.90% |
| Longest missing interval | 1,156 hours |

Coverage varies considerably across years. In particular, 2022 has only 47.45% valid hourly coverage. We retained missing observations rather than interpolating across long outages. High pollution readings were retained for further quality assessment and extreme-event analysis.

## Preprocessing

We downloaded pollution measurements in monthly batches, removed duplicate timestamps and constructed a continuous hourly index in UTC. Invalid pollution values were treated as missing, with a binary missingness indicator recording whether a measurement was available.

Historical weather records were joined to the pollution series by timestamp. The predictors include temperature, relative humidity, dew point, precipitation, surface pressure and wind speed. Wind direction, local hour and month are represented using sine and cosine features. Local calendar features use the Asia/Karachi time zone.

## Chronological split

| Split | Rows | PM2.5 coverage | UTC period |
|---|---:|---:|---|
| Training | 35,492 | 70.37% | 2019-05-22 22:00 – 2023-06-09 17:00 |
| Validation | 7,605 | 86.10% | 2023-06-09 18:00 – 2024-04-21 14:00 |
| Test | 7,606 | 78.15% | 2024-04-21 15:00 – 2025-03-04 12:00 |

The split follows a 70/15/15 chronological allocation. The training-set 90th percentile (270 µg/m³) defines an extreme pollution event for our experiments; it is not a regulatory air-quality threshold. Validation data is used for model comparison, while the test period was opened once, in Notebook 17. Any learned scaling or imputation parameters must be fitted on training data only.

## Storage and reproducibility

The raw measurements, weather records and processed splits are stored in the private Kaggle dataset [SmogSense Lahore Dataset](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-lahore-dataset). Access is restricted to authorized users. Large data files and model checkpoints are kept outside Git.

- [Data preparation notebook](../notebooks/01_SmogSense_Data_Preprocessing.ipynb)
- [Baseline experiments](../notebooks/02_SmogSense_Baselines.ipynb)
- [Pollution-only XGBoost and weather comparison](../notebooks/03_SmogSense_Pollution_Only_Baseline.ipynb)
- [LSTM and matched validation](../notebooks/04_SmogSense_LSTM.ipynb)
- [Temporal Transformer](../notebooks/05_SmogSense_Temporal_Transformer.ipynb)
- [Optimization and robustness](../notebooks/06_SmogSense_Optimization.ipynb)
- [Quantile and hybrid evaluation](../notebooks/07_SmogSense_Uncertainty.ipynb)

See the [run order](../notebooks/README.md) for the private 04 and 06 exports consumed by 05 and 07. The current hybrid uses PM2.5, missingness and local calendar inputs. Archived weather is limited to retrospective experiments.

Notebook 04 also reads the private [baseline checkpoints](https://www.kaggle.com/datasets/huzaifaahadi/smogsense-baseline-checkpoints). Attach both datasets in Kaggle. To recreate the second input, run 02 and 03 separately, then upload their two ZIP exports together as a private dataset. Check the extracted layout under `/kaggle/input/datasets/huzaifaahadi/smogsense-baseline-checkpoints/` before loading the models.

```text
SmogSense_Baselines/checkpoints/          config.json and xgboost_{6,12,24}h.json
SmogSense_Weather_Ablation/checkpoints/   pollution_config.json and xgboost_pollution_{6,12,24}h.json
```

If using a different Kaggle account, adjust the input paths. Keep the fitted scaler, model weights, ZIP exports and timestamped predictions private. The [results guide](../results/README.md) explains which evaluation rows each summary includes.

The processed files are `lahore_hourly.csv`, `train.csv`, `val.csv` and `test.csv`. Reuse these splits for subsequent experiments rather than randomly partitioning the observations again. OpenAQ credentials are supplied through Kaggle Secrets and must not be committed.

## Limitations

The selected station represents a single monitoring location, not the entire city. Missing observations may introduce selection bias, and the reliability of unusually high readings requires further assessment. The [supplementary observation log](observation_log.csv) records dated secondary evidence. Instructor acceptance of remote evidence remains pending. Earlier historical events are kept separately in [historical_events.csv](historical_events.csv) and are not used for model selection.

Open-Meteo historical weather is model-based reanalysis. Although the preliminary baselines use weather at or before the forecast origin, the archive is not an issue-time weather feed. ERA5 updates can lag by 5–7 days ([provider documentation](https://github.com/open-meteo/open-data)). The exact historical model and release timestamps were not recorded. Notebooks 03 and 04 use pollution history, missingness and calendar inputs for the conservative comparison; weather fusion must use verified issue-time inputs before operational claims. Station reporting latency also remains unverified. These results should therefore be treated as retrospective experiments, not evidence of operational forecast performance. Future observed weather must not be used as an input.

## References

- [OpenAQ](https://openaq.org/) — station PM2.5 measurements.
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) — meteorological reanalysis.

Weather data by Open-Meteo.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); we aligned and transformed the original variables. See [API terms and attribution](https://github.com/open-meteo/open-meteo). Pollution data: US Diplomatic Post Lahore via OpenAQ. [OpenAQ terms](https://docs.openaq.org/about/terms) require attribution and compliance with upstream provider terms. The station-specific license remains unverified; keep redistribution restricted until confirmed. The private Kaggle dataset does not itself establish redistribution permission.

## Verification update (12 December 2026)

[Station metadata](https://explore.openaq.org/locations/8664) identifies StateAir Lahore as provider but does not display a license. Credit the US Department of State, EPA AirNow and OpenAQ; treat observations as preliminary under [AirNow guidelines](https://docs.airnowapi.org/docs/DataUseGuidelines.pdf). Exact upstream permission remains unconfirmed. [Open-Meteo archive documentation](https://open-meteo.com/en/docs/historical-weather-api) confirms five-day ERA5 delay; the original request did not pin a model. Exclude archive weather from conservative experiments, and use only PM2.5 received by issue time plus calendar features. Historical receipt timestamps are not available, so operational claims remain conditional. The first two secondary reports covered 10 and 11 December.

## Supplementary observation log · 25 December 2026

We recorded 63 published Lahore AQI readings across all 54 dates from 1 November through 24 December 2026, Pakistan time. The 16 December Good Air report replaces the pending entry. We could not verify a timed reading for 25 December during the early morning review. Blank fields indicate unknown values. The observation date is local, and `reviewed_on` records when we checked the source.

| Source | Records | Interpretation |
|---|---:|---|
| Good Air daily world reports | 49 | City US AQI at 12:00 UTC (17:00 PKT). Reports list selected cities, so inclusion depends on pollution rankings. |
| AQI.in | 1 | Lahore calendar value for 13 November. The precise hour is unknown. |
| Pakistan Era | 2 | Punjab readings on 6 and 17 December. The latter is the daily low. |
| Dawn | 4 | Reports for 1, 2, 4 and 10 December. The 1 December article gives two times for AQI 577. We logged it once at the stated 10:00. |
| The Express Tribune | 4 | Punjab updates for 3, 4 and 11 December, including two different hours on 3 December. |
| Pakistan Observer | 1 | IQAir ranking for 07:00–08:00 on 1 December. |
| Bloom Pakistan | 2 | Punjab readings at 08:00 and 14:00 on 18 December. |

Each reported row links to its source. The AQI.in calendar can change as the dashboard updates. We left the averaging period unspecified where the report does not establish it. A snapshot time alone does not identify the averaging period. Differences in scale, provider, station mix and timestamp prevent treating all rows as a consistent daily time series. A city missing from a ranking is not evidence of clean air.

### Use in subsequent experiments

Keep these records out of the frozen 2019–2025 splits. Every row has `training_eligible=no` and an empty `pm25_ug_m3`. City AQI cannot supply an hourly PM2.5 target. Use the dated records for context when reviewing episodes, without inferring concentration or computing MAE against AQI.

For new observations, collect a separate hourly series with station and sensor identifiers, measurement units, interval bounds, time zone, quality flags, source, actual receipt timestamp and retrieval time. Check for instrument changes and overlap. A different site requires a separate transfer evaluation. Preserve missing hours and use only inputs received by forecast time. Freeze the models before comparing predictions against later observed concentrations. Keep local field notes and evidence distinct from backfilled observations.
