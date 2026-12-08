"""Scores, demand classes and the conformal step. Pure numpy, covered by tests."""

from __future__ import annotations

import math

import numpy as np


def mase_scale(y_train: np.ndarray) -> np.ndarray:
    """Mean absolute one-week change per series on the training history (MASE denominator)."""
    return np.abs(np.diff(y_train, axis=1)).mean(axis=1)


def mase(actual: np.ndarray, forecast: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-series MASE: rows are series, columns are forecast points."""
    return np.abs(actual - forecast).mean(axis=1) / scale


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Sum of absolute errors over sum of actuals, pooled over everything given."""
    return float(np.abs(actual - forecast).sum() / actual.sum())


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Signed error as a share of actual demand: positive means over-forecasting."""
    return float((forecast - actual).sum() / actual.sum())


def coverage(actual: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(((actual >= lo) & (actual <= hi)).mean())


def demand_class(y_hist: np.ndarray) -> np.ndarray:
    """Syntetos-Boylan class per series: smooth, erratic, intermittent or lumpy.

    ADI is the average number of weeks per week with a sale; CV2 is the squared
    coefficient of variation of the non-zero weekly quantities.
    """
    out = []
    for row in y_hist:
        nz = row[row > 0]
        adi = len(row) / max(len(nz), 1)
        cv2 = (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else 0.0
        if adi < 1.32:
            out.append("smooth" if cv2 < 0.49 else "erratic")
        else:
            out.append("intermittent" if cv2 < 0.49 else "lumpy")
    return np.array(out)


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Finite-sample split-conformal quantile of the conformity scores."""
    n = len(scores)
    k = min(math.ceil((n + 1) * level), n)
    return float(np.sort(scores)[k - 1])


def cqr_scores(actual: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Conformalized quantile regression scores: how far outside the band each point fell."""
    return np.maximum(lo - actual, actual - hi)
