"""Causal feature construction for next-observation forecasts."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .validation import CADENCE

LAGS = (1, 2, 6, 24)
LOOKBACK = max(LAGS)
ROLLS = (("mean", 3), ("mean", 12), ("std", 6), ("max", 12), ("min", 12))
FEATURES = (
    "hour_sin",
    "hour_cos",
    "month",
    *(f"lag_{i}" for i in LAGS),
    *(f"rolling_{kind}_{size}" for kind, size in ROLLS),
)


def make_features(start: datetime, observations: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Build rows for targets [lo, hi), reading only the preceding values per target."""
    if not LOOKBACK <= lo < hi <= len(observations) + 1:
        raise ValueError("Invalid target range or insufficient history.")
    time = pd.date_range(
        start + timedelta(seconds=lo * CADENCE), periods=hi - lo, freq=f"{CADENCE}s"
    )
    hour = time.hour.to_numpy()
    matrix = np.empty((hi - lo, len(FEATURES)), dtype=np.float32)
    matrix[:, 0] = np.sin(2 * np.pi * hour / 24.0)
    matrix[:, 1] = np.cos(2 * np.pi * hour / 24.0)
    matrix[:, 2] = time.month
    for col, lag in enumerate(LAGS, start=3):
        matrix[:, col] = observations[lo - lag : hi - lag]
    for col, (kind, size) in enumerate(ROLLS, start=3 + len(LAGS)):
        history = pd.Series(observations[lo - size : hi - 1], copy=False)
        matrix[:, col] = getattr(history.rolling(size), kind)().to_numpy()[size - 1 :]
    return matrix


def rows_from_history(last: datetime, history: np.ndarray) -> np.ndarray:
    """Build the same feature row when the target has not yet been observed."""
    start = last - timedelta(seconds=(len(history) - 1) * CADENCE)
    return make_features(start, history, len(history), len(history) + 1)
