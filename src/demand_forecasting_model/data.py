"""Load Online Retail II and turn invoice lines into a weekly demand panel per product."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Product stock codes start with five digits; the rest are postage, fees, manual adjustments.
PRODUCT_CODE = re.compile(r"^\d{5}[A-Za-z]*$")


def clean_lines(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep product lines (sales and cancellations) with a positive price."""
    df = raw.rename(columns={"Customer ID": "CustomerID"}).copy()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Invoice"] = df["Invoice"].astype(str)
    df = df[df["StockCode"].map(lambda c: bool(PRODUCT_CODE.match(c)))]
    df = df[df["Price"] > 0]
    df = df.drop_duplicates()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df.reset_index(drop=True)


def week_start(dates: pd.Series) -> pd.Series:
    """Monday of the week each date falls in."""
    d = pd.to_datetime(dates).dt.normalize()
    return d - pd.to_timedelta(d.dt.day_of_week, unit="D")


@dataclass
class Panel:
    codes: np.ndarray  # product codes, shape (n,)
    weeks: pd.DatetimeIndex  # week starts, shape (T,)
    y: np.ndarray  # net units sold per week, shape (n, T)
    revenue: np.ndarray  # revenue per week, shape (n, T)
    price: np.ndarray  # median unit price per week, NaN when no sale, shape (n, T)


def weekly_panel(lines: pd.DataFrame, first_week: str, last_week: str) -> Panel:
    """Net weekly units per product: sales minus cancellations, floored at zero.

    Only full weeks between first_week and last_week (inclusive week starts) are kept.
    """
    df = lines.copy()
    df["week"] = week_start(df["InvoiceDate"])
    df = df[(df["week"] >= first_week) & (df["week"] <= last_week)]
    df["revenue"] = df["Quantity"] * df["Price"]
    g = df.groupby(["StockCode", "week"])
    units = g["Quantity"].sum().clip(lower=0)
    revenue = g["revenue"].sum().clip(lower=0)
    price = df[df["Quantity"] > 0].groupby(["StockCode", "week"])["Price"].median()

    weeks = pd.date_range(first_week, last_week, freq="W-MON")
    codes = np.array(sorted(df["StockCode"].unique()))
    full = pd.MultiIndex.from_product([codes, weeks], names=["StockCode", "week"])
    n, t = len(codes), len(weeks)
    y = units.reindex(full, fill_value=0).to_numpy(dtype=float).reshape(n, t)
    rev = revenue.reindex(full, fill_value=0).to_numpy(dtype=float).reshape(n, t)
    pr = price.reindex(full).to_numpy(dtype=float).reshape(n, t)
    return Panel(codes=codes, weeks=weeks, y=y, revenue=rev, price=pr)


def select_top(panel: Panel, cutoff: int, n_top: int, min_active_weeks: int) -> np.ndarray:
    """Indices of the n_top products by revenue in weeks before `cutoff`.

    A product must have sales in at least min_active_weeks of those weeks, so that
    one huge one-off order does not put a product in the set.
    """
    rev = panel.revenue[:, :cutoff].sum(axis=1)
    active = (panel.y[:, :cutoff] > 0).sum(axis=1)
    rev = np.where(active >= min_active_weeks, rev, -1.0)
    order = np.argsort(-rev, kind="stable")
    keep = order[:n_top]
    return keep[rev[keep] > 0]
