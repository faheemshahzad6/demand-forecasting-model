"""Stage 4: score every model on validation and test, per product group, and the intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from demand_forecasting_model.config import CONFIG, origins
from demand_forecasting_model.metrics import (
    bias,
    coverage,
    demand_class,
    mase,
    mase_scale,
    wape,
)
from demand_forecasting_model.panel_io import load_panel

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ["naive", "seasonal_naive", "moving_average"]
LGBM = ["lgbm_l2", "lgbm_huber"]


def per_series_mase(df: pd.DataFrame, col: str, scale: np.ndarray) -> np.ndarray:
    wide_a = df.pivot_table(index="series", columns=["origin", "h"], values="actual")
    wide_f = df.pivot_table(index="series", columns=["origin", "h"], values=col)
    return mase(wide_a.to_numpy(), wide_f.to_numpy(), scale[wide_a.index.to_numpy()])


def summary(df: pd.DataFrame, models: list[str], scale: np.ndarray) -> dict:
    out = {}
    for m in models:
        ms = per_series_mase(df, m, scale)
        out[m] = {"mean_mase": float(ms.mean()), "median_mase": float(np.median(ms)),
                  "wape": wape(df["actual"].to_numpy(), df[m].to_numpy()),
                  "bias": bias(df["actual"].to_numpy(), df[m].to_numpy())}
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000) -> list[float]:
    """95 percent interval of mean(a - b) over series, resampling series."""
    rng = np.random.default_rng(CONFIG.seed)
    d = a - b
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    return [float(np.percentile(d[idx].mean(axis=1), q)) for q in (2.5, 97.5)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    p = load_panel(ROOT / "data/processed/panel.npz")
    val_o, test_o = origins(p.y.shape[1])
    hist = p.y[:, :val_o[0]]  # groups and MASE scale use weeks before the first validation origin
    scale = mase_scale(hist)
    groups = {
        "demand_class": demand_class(hist),
        "volume_tier": np.array(["top 1-100", "101-200", "201-300"])[np.arange(len(p.y)) // 100],
    }

    bl = pd.read_parquet(ROOT / "results/runs/baselines.parquet")
    lg = pd.read_parquet(ROOT / f"results/runs/lightgbm{'_smoke' if args.smoke else ''}.parquet")
    if args.smoke:
        bl = bl[bl.origin.isin(lg.origin.unique())]
        test_o = sorted(lg[lg.split == "test"].origin.unique())
    df = bl.merge(lg, on=["split", "origin", "h", "t", "series"], how="inner")
    assert len(df) == len(bl) == len(lg), "baseline and model rows must line up one to one"
    val, test = df[df.split == "val"].copy(), df[df.split == "test"].copy()

    # choices made on validation only
    val_scores = summary(val, BASELINES + LGBM, scale)
    ours = min(LGBM, key=lambda m: val_scores[m]["mean_mase"])
    best_baseline_val = min(BASELINES, key=lambda m: val_scores[m]["mean_mase"])
    candidates = BASELINES + [ours]
    pick = {}
    for g in np.unique(groups["demand_class"]):
        ids = np.where(groups["demand_class"] == g)[0]
        sub = val[val.series.isin(ids)]
        pick[g] = min(candidates, key=lambda m: per_series_mase(sub, m, scale).mean())
    cls = groups["demand_class"][test["series"].to_numpy()]
    col_idx = np.array([candidates.index(pick[c]) for c in cls])
    test["per_group_pick"] = test[candidates].to_numpy()[np.arange(len(test)), col_idx]

    models = BASELINES + LGBM + ["per_group_pick"]
    overall = summary(test, models, scale)
    ms = {m: per_series_mase(test, m, scale) for m in models}
    test_series = test.pivot_table(index="series", columns=["origin", "h"], values="actual").index
    assert (test_series.to_numpy() == np.arange(len(p.y))).all()

    by_group = {}
    for gname, labels in groups.items():
        by_group[gname] = {}
        for g in np.unique(labels):
            ids = np.where(labels == g)[0]
            sub = test[test.series.isin(ids)]
            row = {"n_series": len(ids)}
            for m in models:
                row[m] = {"mean_mase": float(ms[m][ids].mean()),
                          "bias": bias(sub["actual"].to_numpy(), sub[m].to_numpy())}
            best_bl = min(BASELINES, key=lambda m: row[m]["mean_mase"])
            row["best_baseline_on_test"] = best_bl
            row["winner_on_test"] = min(BASELINES + [ours], key=lambda m: row[m]["mean_mase"])
            row["share_series_ours_beats_seasonal_naive"] = float(
                (ms[ours][ids] < ms["seasonal_naive"][ids]).mean())
            row["share_series_ours_beats_best_baseline"] = float(
                (ms[ours][ids] < ms[best_bl][ids]).mean())
            if gname == "demand_class":
                row["picked_on_validation"] = pick[g]
            by_group[gname][g] = row

    by_h = {int(h): {m: float(per_series_mase(test[test.h == h], m, scale).mean())
                     for m in ["seasonal_naive", "moving_average", ours]}
            for h in sorted(test.h.unique())}

    a = test["actual"].to_numpy()
    intervals = {}
    for name, (lo, hi) in {"quantile_lgbm": ("q_lo", "q_hi"),
                           "quantile_lgbm_conformal": ("cqr_lo", "cqr_hi")}.items():
        lo_v, hi_v = test[lo].to_numpy(), test[hi].to_numpy()
        intervals[name] = {
            "target_coverage": CONFIG.coverage,
            "coverage": coverage(a, lo_v, hi_v),
            "mean_width_over_mean_actual": float((hi_v - lo_v).mean() / a.mean()),
            "coverage_by_h": {int(h): coverage(a[test.h == h], lo_v[test.h == h],
                                               hi_v[test.h == h]) for h in sorted(test.h.unique())},
            "coverage_by_class": {g: coverage(a[cls == g], lo_v[cls == g], hi_v[cls == g])
                                  for g in np.unique(cls)},
        }

    # one concrete forecast for the write-up: the largest product at the last test origin
    last = test[(test.origin == test_o[-1]) & (test.series == 0)].sort_values("h")
    example = {"product_code": str(p.codes[0]), "origin_week": str(p.weeks[test_o[-1]].date()),
               "rows": [{"week": str(p.weeks[int(r.t)].date()), "h": int(r.h),
                         "forecast": round(float(getattr(r, ours)), 1),
                         "low": round(float(r.cqr_lo), 1), "high": round(float(r.cqr_hi), 1),
                         "actual": float(r.actual)} for r in last.itertuples()]}

    result = {
        "n_series": len(p.y),
        "horizon_weeks": CONFIG.horizon,
        "val_origins": len(val_o), "test_origins": len(test_o),
        "test_weeks": [str(p.weeks[test_o[0]].date()), str(p.weeks[test_o[-1] + CONFIG.horizon - 1]
                                                        .date())],
        "test_points": len(test),
        "ours": ours, "best_baseline_on_validation": best_baseline_val,
        "picked_per_class_on_validation": pick,
        "validation": val_scores,
        "test": overall,
        "ours_minus_seasonal_naive_mean_mase_ci95": paired_bootstrap(ms[ours], ms["seasonal_naive"]),
        "ours_minus_best_val_baseline_mean_mase_ci95": paired_bootstrap(
            ms[ours], ms[best_baseline_val]),
        "share_series_ours_beats_seasonal_naive": float((ms[ours] < ms["seasonal_naive"]).mean()),
        "by_group": by_group,
        "by_horizon_mean_mase": by_h,
        "intervals": intervals,
        "class_counts": {g: int((groups["demand_class"] == g).sum())
                         for g in np.unique(groups["demand_class"])},
        "example": example,
    }
    if not args.smoke:
        (ROOT / "results/metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ["ours", "test", "intervals", "picked_per_class_on_validation"]},
                     indent=2))


if __name__ == "__main__":
    main()
