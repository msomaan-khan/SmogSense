"""Transparent baselines for direct-horizon PM2.5 forecasting."""

import numpy as np


def persistence(last_observation, horizons=(6, 12, 24)):
    """Repeat each sample's last known PM2.5 value at every forecast horizon.

    Args:
        last_observation: array-like of shape (n_samples,).
        horizons: sequence of forecast horizons in hours.
    Returns:
        float array of shape (n_samples, n_horizons).
    """
    x = np.asarray(last_observation, dtype=float)
    if x.ndim != 1:
        raise ValueError("last_observation must be a 1D array")
    if len(horizons) == 0 or any(h <= 0 for h in horizons):
        raise ValueError("horizons must contain positive integers")
    return np.repeat(x[:, None], len(horizons), axis=1)
