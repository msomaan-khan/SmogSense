"""Window preparation and matched-origin evaluation for hourly PM2.5."""

import numpy as np


def prepare_pm25(values, mean, scale):
    """Pass the observed training mean and standard deviation for every split."""
    if not np.isfinite([mean, scale]).all() or scale <= 0:
        raise ValueError("Invalid training statistics")
    target = (np.asarray(values, dtype=float) - mean) / scale
    return np.where(np.isfinite(target), target, 0.0), target


def common_origins(values, horizon, history=72, max_horizon=24):
    """Return valid positions in one continuous hourly split, including gap rows."""
    pm = np.asarray(values, dtype=float)
    if pm.ndim != 1 or not 1 <= horizon <= min(max_horizon, 24) or history < 1:
        raise ValueError("Invalid series or window settings")
    t = np.arange(max(history - 1, 24 - horizon), len(pm) - max_horizon)
    return t[np.isfinite(pm[t]) & np.isfinite(pm[t + horizon])
             & np.isfinite(pm[t + horizon - 24])]


def evaluate(actual, predicted, threshold=270.0):
    """Calculate MAE, RMSE and extreme recall on aligned, observed rows."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.ndim != 1 or not y.size or y.shape != p.shape:
        raise ValueError("Expected two aligned nonempty vectors")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Apply the common observation mask before evaluation")
    error = p - y
    extreme = y >= threshold
    recall = np.mean(p[extreme] >= threshold) if extreme.any() else np.nan
    return np.mean(np.abs(error)), np.sqrt(np.mean(error**2)), recall
