"""Stage 3: rolling-origin backtest of the global LightGBM models, with intervals.

At each origin the models are retrained on weeks before it. Two point models are
trained (squared loss and Huber loss); which one is reported as "ours" is decided on the
validation origins only. At test origins two quantile models (10th and 90th percentile)
give an 80 percent band, and a conformal step widens or narrows that band using a
calibration window of the 4 weeks just before the origin.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from demand_forecasting_model.config import CONFIG, origins
from demand_forecasting_model.features import build_rows, forecast_pairs, training_pairs
from demand_forecasting_model.metrics import conformal_quantile, cqr_scores
from demand_forecasting_model.panel_io import load_panel

ROOT = Path(__file__).resolve().parents[1]
POINT = {"lgbm_l2": {"objective": "regression"},
         "lgbm_huber": {"objective": "huber", "alpha": 2.0}}


def fit(X, y, extra: dict, n_jobs: int, n_estimators: int | None):
    params = dict(CONFIG.lgb_params) | extra | {"random_state": CONFIG.seed, "n_jobs": n_jobs}
    if n_estimators:
        params["n_estimators"] = n_estimators
    return lgb.LGBMRegressor(**params).fit(X, y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="one origin per split, 20 trees")
    args = ap.parse_args()
    n_est = 20 if args.smoke else None

    p = load_panel(ROOT / "data/processed/panel.npz")
    y, H, n = p.y, CONFIG.horizon, p.y.shape[0]
    val, test = origins(y.shape[1])
    if args.smoke:
        val, test = val[:1], test[:1]
    alpha_lo, alpha_hi = (1 - CONFIG.coverage) / 2, 1 - (1 - CONFIG.coverage) / 2
    Q = {"q_lo": {"objective": "quantile", "alpha": alpha_lo},
         "q_hi": {"objective": "quantile", "alpha": alpha_hi}}

    frames, conformal_log, timings = [], [], {}
    t_all = time.time()
    for split, orgs in (("val", val), ("test", test)):
        t_split = time.time()
        for o in orgs:
            Xtr, ytr, _ = build_rows(y, p.price_ff, p.weeks, training_pairs(o, H, CONFIG.min_history))
            Xte, _, s_te = build_rows(y, p.price_ff, p.weeks, forecast_pairs(o, H),
                                      season=CONFIG.season, with_target=False)
            rows = {"split": split, "origin": o, "h": np.repeat(np.arange(1, H + 1), n),
                    "t": np.repeat(np.arange(o, o + H), n), "series": np.tile(np.arange(n), H)}
            for name, extra in POINT.items():
                m = fit(Xtr, ytr, extra, args.n_jobs, n_est)
                rows[name] = np.clip(m.predict(Xte), 0, None) * s_te
            if split == "test":
                band = {k: fit(Xtr, ytr, e, args.n_jobs, n_est).predict(Xte) for k, e in Q.items()}
                lo, hi = np.minimum(band["q_lo"], band["q_hi"]), np.maximum(band["q_lo"], band["q_hi"])
                # calibration: refit on weeks before o - H, score on weeks o - H .. o - 1
                cal_o = o - H
                Xc_tr, yc_tr, _ = build_rows(y, p.price_ff, p.weeks,
                                             training_pairs(cal_o, H, CONFIG.min_history))
                cal_pairs = [(t, h) for t in range(cal_o, o) for h in range(1, H + 1)]
                Xc, yc, _ = build_rows(y, p.price_ff, p.weeks, cal_pairs)
                cb = {k: fit(Xc_tr, yc_tr, e, args.n_jobs, n_est).predict(Xc) for k, e in Q.items()}
                clo, chi = np.minimum(cb["q_lo"], cb["q_hi"]), np.maximum(cb["q_lo"], cb["q_hi"])
                q = conformal_quantile(cqr_scores(yc, clo, chi), CONFIG.coverage)
                conformal_log.append({"origin": o, "n_calibration": len(yc),
                                      "correction_scaled_units": q,
                                      "calibration_coverage_before": float(
                                          ((yc >= clo) & (yc <= chi)).mean())})
                # demand is a count of units, so bands are widened to whole units
                rows["q_lo"] = np.floor(np.clip(lo, 0, None) * s_te)
                rows["q_hi"] = np.ceil(np.clip(hi, 0, None) * s_te)
                rows["cqr_lo"] = np.floor(np.clip(lo - q, 0, None) * s_te)
                rows["cqr_hi"] = np.ceil(np.clip(hi + q, 0, None) * s_te)
            frames.append(pd.DataFrame(rows))
            print(f"{split} origin {o} ({p.weeks[o].date()}): {len(Xtr)} training rows, "
                  f"{time.time() - t_all:.0f} s", flush=True)
        timings[f"{split}_seconds"] = round(time.time() - t_split, 1)

    out = pd.concat(frames, ignore_index=True)
    suffix = "_smoke" if args.smoke else ""
    out.to_parquet(ROOT / f"results/runs/lightgbm{suffix}.parquet")
    meta = {"n_jobs": args.n_jobs, "lightgbm_version": lgb.__version__,
            "params": CONFIG.lgb_params, "point_models": POINT, "quantiles": [alpha_lo, alpha_hi],
            "val_origins": [str(p.weeks[o].date()) for o in val],
            "test_origins": [str(p.weeks[o].date()) for o in test],
            "conformal": conformal_log, **timings}
    if not args.smoke:
        (ROOT / "results/lightgbm_run.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "conformal"}, indent=2))


if __name__ == "__main__":
    main()
