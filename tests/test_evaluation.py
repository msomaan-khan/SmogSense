import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.smogsense.evaluation import common_origins, evaluate, prepare_pm25


class EvaluationTests(unittest.TestCase):
    def test_missing_input_preserves_target_gap(self):
        inputs, targets = prepare_pm25([100, np.nan, 120], 100, 10)
        np.testing.assert_equal(inputs, [0, 0, 2])
        self.assertTrue(np.isnan(targets[1]))

    def test_window_boundaries_and_seasonal_reference(self):
        pm = np.ones(100)
        pm[53] = np.nan
        pm[78] = np.nan
        np.testing.assert_equal(common_origins(pm, 6), [73, 74, 75])
        np.testing.assert_equal(common_origins(pm, 24), [71, 72, 73, 74, 75])

    def test_threshold_and_no_extremes(self):
        np.testing.assert_allclose(evaluate([270, 280], [270, 260]), [10, np.sqrt(200), .5])
        self.assertTrue(np.isnan(evaluate([20], [50])[2]))
        with self.assertRaises(ValueError):
            evaluate([1, np.nan], [1, 2])

    def test_published_tables_agree(self):
        root = Path(__file__).resolve().parents[1] / "results"
        keys = ["Model", "Horizon"]
        scores = pd.read_csv(root / "five_model_validation_comparison.csv")
        events = pd.read_csv(root / "extreme_event_analysis.csv")
        rows = scores.merge(events, on=keys, validate="one_to_one")
        self.assertEqual(len(rows), 15)
        self.assertEqual(rows.groupby("Horizon").size().to_dict(), {6: 5, 12: 5, 24: 5})
        counts = ["True Positives", "Missed Extremes", "False Alarms", "True Negatives"]
        np.testing.assert_equal(rows[counts].sum(axis=1).values, rows.Samples.values)
        np.testing.assert_allclose(rows["Extreme Recall"], rows.Recall)
        np.testing.assert_allclose(rows.Recall, rows["True Positives"] / rows[counts[:2]].sum(axis=1))
        for name in ["seasonal_failure_analysis", "extreme_bias_analysis"]:
            subset = pd.read_csv(root / (name + ".csv"))
            subset["total"] = subset.MAE * subset.Samples
            sums = subset.groupby(keys)[["total", "Samples"]].sum()
            expected = scores.set_index(keys).sort_index()
            pd.testing.assert_series_equal(sums.Samples, expected.Samples)
            np.testing.assert_allclose(sums.total / sums.Samples, expected.MAE)
