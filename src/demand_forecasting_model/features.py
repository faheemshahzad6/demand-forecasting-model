"""Features for a direct multi-horizon global model.

A row is (product i, target week t, horizon h). Everything except the calendar of week t
and last year's value is read from weeks up to the anchor a = t - h, which is the last
week known when the forecast is made. Unit features are divided by the product's recent
mean, so one model can learn from products of very different size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "h", "lag0", "lag1", "lag2", "lag3", "ma4", "ma8", "ma13", "std8", "zero13",
    "since_sale", "season_lag", "season_ma3", "season_level", "log_scale", "log_price",
    "week_of_year", "month",
]


def ffill_rows(a: np.ndarray) -> np.ndarray:
    """Forward-fill NaN along axis 1."""
    return pd.DataFrame(a).ffill(axis=1).to_numpy()


def _mean(y: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Mean of y[:, lo:hi] or NaN where the window starts before week 0."""
    if lo < 0:
        return np.full(y.shape[0], np.nan)
    return y[:, lo:hi].mean(axis=1)


def build_rows(y: np.ndarray, price_ff: np.ndarray, weeks: pd.DatetimeIndex,
               pairs: list[tuple[int, int]], season: int = 52,
               with_target: bool = True) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Feature table for every product at each (target week, horizon) pair.

    Returns features, scaled target (NaN when with_target is False) and the scale per row.
    """
    n = y.shape[0]
    blocks, targets, scales = [], [], []
    for t, h in pairs:
        a = t - h
        if a < 12:
            raise ValueError("anchor needs 13 weeks of history")
        s = np.maximum(y[:, a - 12:a + 1].mean(axis=1), 1.0)
        recent = y[:, a - 12:a + 1]
        nz = recent > 0
        last_nz = np.where(nz.any(axis=1), 12 - np.argmax(nz[:, ::-1], axis=1), 13)
        f = {
            "h": np.full(n, h),
            "lag0": y[:, a] / s,
            "lag1": y[:, a - 1] / s,
            "lag2": y[:, a - 2] / s,
            "lag3": y[:, a - 3] / s,
            "ma4": y[:, a - 3:a + 1].mean(axis=1) / s,
            "ma8": y[:, a - 7:a + 1].mean(axis=1) / s,
            "ma13": recent.mean(axis=1) / s,
            "std8": y[:, a - 7:a + 1].std(axis=1) / s,
            "zero13": 1.0 - nz.mean(axis=1),
            "since_sale": last_nz.astype(float),
            "season_lag": (y[:, t - season] / s) if t - season >= 0 else np.full(n, np.nan),
            "season_ma3": _mean(y, t - season - 1, t - season + 2) / s,
            # last year's level around the anchor, relative to this year's level
            "season_level": _mean(y, a - season - 12, a - season + 1) / s,
            "log_scale": np.log(s),
            "log_price": np.log(price_ff[:, a]),
            "week_of_year": np.full(n, weeks[t].isocalendar().week),
            "month": np.full(n, weeks[t].month),
        }
        blocks.append(pd.DataFrame(f))
        targets.append(y[:, t] / s if with_target else np.full(n, np.nan))
        scales.append(s)
    X = pd.concat(blocks, ignore_index=True)[FEATURES]
    return X, np.concatenate(targets), np.concatenate(scales)


def training_pairs(origin: int, horizon: int, min_history: int = 13) -> list[tuple[int, int]]:
    """All (t, h) pairs whose target week is before the origin."""
    return [(t, h) for t in range(origin) for h in range(1, horizon + 1)
            if t - h >= min_history - 1]


def forecast_pairs(origin: int, horizon: int) -> list[tuple[int, int]]:
    """Target weeks origin .. origin + horizon - 1, all anchored at origin - 1."""
    return [(origin + h - 1, h) for h in range(1, horizon + 1)]
