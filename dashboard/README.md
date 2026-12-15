# Dashboard plan

The Streamlit prototype is pending. The executed [hybrid notebook](../notebooks/07_SmogSense_Uncertainty.ipynb) is the current reference for inference.

- Display the station, issue time in Asia/Karachi, last valid reading and trailing gap. Preserve missing hours in a 72-hour input window.
- Show 6, 12 and 24-hour point forecasts in µg/m³ with P10–P90 intervals and a separate warning status. Explain the experimental threshold and false-alarm trade-off.
- Demonstrate controlled 0, 6, 12 and 24-hour gaps on the same history. Display the selected route. For a gap over 24 hours, suppress predictions and alerts and show insufficient data.
- Check predictions against the frozen model on unseen examples. Report inference latency, model version and data freshness. Label retrospective replay explicitly.

[Current routing and warning rules](../ARCHITECTURE.md) · [Validation results](../results/README.md)
