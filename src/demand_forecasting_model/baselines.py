"""The three baselines every model has to beat. Each uses only weeks before the origin."""

from __future__ import annotations

import numpy as np


def naive(y: np.ndarray, origin: int, horizon: int) -> np.ndarray:
    """Repeat the last known week."""
    return np.repeat(y[:, origin - 1:origin], horizon, axis=1)


def seasonal_naive(y: np.ndarray, origin: int, horizon: int, season: int = 52) -> np.ndarray:
    """Same week last year."""
    return y[:, origin - season:origin - season + horizon].copy()


def moving_average(y: np.ndarray, origin: int, horizon: int, window: int = 4) -> np.ndarray:
    """Mean of the last `window` weeks."""
    return np.repeat(y[:, origin - window:origin].mean(axis=1, keepdims=True), horizon, axis=1)
