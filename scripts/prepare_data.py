"""Stage 1: read the UCI workbook, clean it and save the weekly panel of the selected products."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from demand_forecasting_model.config import CONFIG, origins
from demand_forecasting_model.data import clean_lines, select_top, weekly_panel

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=str(ROOT / "data/raw/online_retail_II.xlsx"))
    ap.add_argument("--nrows", type=int, default=None, help="smoke test: read only this many rows")
    args = ap.parse_args()

    t0 = time.time()
    lines_path = ROOT / "data/processed/lines.parquet"
    if lines_path.exists() and args.nrows is None:
        lines = pd.read_parquet(lines_path)
    else:
        sheets = pd.read_excel(args.xlsx, sheet_name=None, nrows=args.nrows)
        raw = pd.concat(sheets.values(), ignore_index=True)
        print(f"raw rows: {len(raw)}")
        lines = clean_lines(raw)
        if args.nrows is None:
            lines.to_parquet(lines_path)
    print(f"clean product lines: {len(lines)}, {lines['InvoiceDate'].min()} to "
          f"{lines['InvoiceDate'].max()}")

    panel = weekly_panel(lines, CONFIG.first_week, CONFIG.last_week)
    T = len(panel.weeks)
    cutoff = origins(T)[0][0]  # products are chosen on weeks before the first validation origin
    keep = select_top(panel, cutoff, CONFIG.n_products, CONFIG.min_active_weeks)

    out = ROOT / "data/processed/panel.npz"
    np.savez_compressed(
        out,
        codes=panel.codes[keep],
        weeks=np.array(panel.weeks.strftime("%Y-%m-%d"), dtype="U10"),
        y=panel.y[keep],
        revenue=panel.revenue[keep],
        price=panel.price[keep],
    )
    desc = (lines.groupby("StockCode")["Description"].agg(lambda s: s.dropna().astype(str).mode()
                                                          .iloc[0] if s.notna().any() else ""))
    summary = {
        "raw_clean_product_lines": len(lines),
        "first_invoice": str(lines["InvoiceDate"].min()),
        "last_invoice": str(lines["InvoiceDate"].max()),
        "weeks": T,
        "first_week": CONFIG.first_week,
        "last_week": CONFIG.last_week,
        "products_in_data": len(panel.codes),
        "products_selected": len(keep),
        "selection_cutoff_week": str(panel.weeks[cutoff].date()),
        "selected_share_of_units_all_weeks": float(panel.y[keep].sum() / panel.y.sum()),
        "selected_share_of_revenue_all_weeks": float(panel.revenue[keep].sum()
                                                     / panel.revenue.sum()),
        "example_products": {c: desc.get(c, "") for c in panel.codes[keep][:5]},
        "seconds": round(time.time() - t0, 1),
    }
    if args.nrows is None:
        (ROOT / "results/data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
