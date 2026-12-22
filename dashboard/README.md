# Dashboard plan

The Streamlit prototype is pending. The executed [hybrid notebook](../notebooks/07_SmogSense_Uncertainty.ipynb) is the current reference for inference.

- Display the station, issue time in Asia/Karachi, last valid reading and trailing gap. Preserve missing hours in a 72-hour input window.
- Show 6, 12 and 24-hour point forecasts in µg/m³ with P10–P90 intervals and a separate warning status. Explain the experimental threshold and false-alarm trade-off.
- Demonstrate controlled 0, 6, 12 and 24-hour gaps on the same history. Display the selected route. For a gap over 24 hours, suppress predictions and alerts and show insufficient data.
- Check predictions against the frozen model on unseen examples. Report inference latency, model version and data freshness. Label retrospective replay explicitly.

[Current routing and warning rules](../ARCHITECTURE.md) · [Validation results](../results/README.md)

## V2 prototype requirements

Display the station, issue time, horizon, last local observation and available neighbour count. Label the one-hour delay as simulated. The [PatchTST comparison](../results/README.md#multi-station-experiments) supports separate selectors for point error and winter warning performance. Only the V1 quantile model supplies prediction intervals. Keep the two dataset versions visible and report unavailable inputs explicitly.

## V2 candidate review

JEPA leads standard validation for point forecasts. The [Notebook 11 comparison](../results/README.md#11-multi-task-learning) shows that the joint model's nominal 80% interval covered 65.51% of standard validation targets. Display empirical coverage alongside any experimental interval. Keep the V1 warning rule separate until a V2 operating threshold and outage policy have been validated and frozen.
