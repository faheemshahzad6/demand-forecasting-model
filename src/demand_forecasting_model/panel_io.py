"""Load the saved weekly panel."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import ffill_rows


@dataclass
class Saved:
    codes: np.ndarray
    weeks: pd.DatetimeIndex
    y: np.ndarray
    price_ff: np.ndarray


def load_panel(path: Path) -> Saved:
    z = np.load(path, allow_pickle=False)
    price_ff = ffill_rows(z["price"])  # NaN until a product's first sale; never filled backwards
    return Saved(codes=z["codes"], weeks=pd.DatetimeIndex(z["weeks"]), y=z["y"],
                 price_ff=price_ff)
