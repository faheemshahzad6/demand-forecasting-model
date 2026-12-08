"""Stage 2: baseline forecasts at every validation and test origin."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from demand_forecasting_model import baselines as bl
from demand_forecasting_model.config import CONFIG, origins
from demand_forecasting_model.panel_io import load_panel

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    t0 = time.time()
    p = load_panel(ROOT / "data/processed/panel.npz")
    val, test = origins(p.y.shape[1])
    H, n = CONFIG.horizon, p.y.shape[0]
    frames = []
    for split, orgs in (("val", val), ("test", test)):
        for o in orgs:
            fc = {
                "naive": bl.naive(p.y, o, H),
                "seasonal_naive": bl.seasonal_naive(p.y, o, H, CONFIG.season),
                "moving_average": bl.moving_average(p.y, o, H, CONFIG.ma_window),
            }
            for h in range(1, H + 1):
                row = {"split": split, "origin": o, "h": h, "t": o + h - 1,
                       "series": range(n), "actual": p.y[:, o + h - 1]}
                row.update({k: v[:, h - 1] for k, v in fc.items()})
                frames.append(pd.DataFrame(row))
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(ROOT / "results/runs/baselines.parquet")
    print(f"{len(out)} rows, {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
