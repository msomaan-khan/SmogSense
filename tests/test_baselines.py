import numpy as np

from src.smogsense.baselines import persistence


def test_persistence_repeats_last_known_value():
    actual = persistence([10.0, 20.0], horizons=(6, 12, 24))
    np.testing.assert_array_equal(actual, [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
