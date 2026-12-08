"""Stage 5: write the README tables and headline from results/*.json, so they cannot drift."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "naive": "Naive (last week)",
    "seasonal_naive": "Seasonal naive (same week last year)",
    "moving_average": "Moving average (last 4 weeks)",
    "lgbm_l2": "LightGBM, squared loss",
    "lgbm_huber": "LightGBM, Huber loss",
    "per_group_pick": "Per-class pick (chosen on validation)",
}
CLASS_ORDER = ["smooth", "erratic", "intermittent", "lumpy"]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main_table(m: dict) -> str:
    ours = m["ours"]
    lines = ["| Model | Mean MASE | Median MASE | WAPE | Bias |", "|---|---|---|---|---|"]
    for k in ["naive", "seasonal_naive", "moving_average", "lgbm_l2", "lgbm_huber",
              "per_group_pick"]:
        r = m["test"][k]
        label = NAMES[k] + (" (ours, picked on validation)" if k == ours else "")
        lines.append(f"| {label} | {r['mean_mase']:.3f} | {r['median_mase']:.3f} | "
                     f"{pct(r['wape'])} | {pct(r['bias'])} |")
    return "\n".join(lines)


def group_table(m: dict, gname: str, order: list[str]) -> str:
    ours = m["ours"]
    g = m["by_group"][gname]
    head = ("| Group | Products | Naive | Seasonal naive | Moving average | Ours | "
            "Best on test | Products where ours beats seasonal naive | "
            "Products where ours beats the best baseline of the group |")
    lines = [head, "|---|---|---|---|---|---|---|---|---|"]
    for k in [o for o in order if o in g]:
        r = g[k]
        lines.append(
            f"| {k} | {r['n_series']} | {r['naive']['mean_mase']:.3f} | "
            f"{r['seasonal_naive']['mean_mase']:.3f} | {r['moving_average']['mean_mase']:.3f} | "
            f"{r[ours]['mean_mase']:.3f} | {NAMES.get(r['winner_on_test'], r['winner_on_test'])
                                             .split(' (')[0]} | "
            f"{pct(r['share_series_ours_beats_seasonal_naive'])} | "
            f"{pct(r['share_series_ours_beats_best_baseline'])} |")
    return "\n".join(lines)


def interval_table(m: dict) -> str:
    lines = [("| Interval | Target coverage | Measured coverage | Mean width / mean demand |"
             " Coverage, smooth | Coverage, erratic | Coverage, intermittent | Coverage, lumpy |"),
             "|---|---|---|---|---|---|---|---|"]
    for k, label in [("quantile_lgbm", "Quantile LightGBM (10th to 90th percentile)"),
                     ("quantile_lgbm_conformal", "Same, after conformal calibration")]:
        r = m["intervals"][k]
        by = [pct(r["coverage_by_class"].get(c, float("nan"))) for c in CLASS_ORDER]
        lines.append(f"| {label} | {pct(r['target_coverage'])} | {pct(r['coverage'])} | "
                     f"{r['mean_width_over_mean_actual']:.2f} | " + " | ".join(by) + " |")
    return "\n".join(lines)


def horizon_table(m: dict) -> str:
    ours = m["ours"]
    lines = ["| Weeks ahead | Seasonal naive | Moving average | Ours |", "|---|---|---|---|"]
    for h, r in m["by_horizon_mean_mase"].items():
        lines.append(f"| {h} | {r['seasonal_naive']:.3f} | {r['moving_average']:.3f} | "
                     f"{r[ours]:.3f} |")
    return "\n".join(lines)


def validation_table(m: dict) -> str:
    lines = ["| Model | Mean MASE on validation |", "|---|---|"]
    for k, r in m["validation"].items():
        lines.append(f"| {NAMES[k]} | {r['mean_mase']:.3f} |")
    picks = ", ".join(f"{c}: {NAMES[m['picked_per_class_on_validation'][c]].split(' (')[0]}"
                      for c in CLASS_ORDER if c in m["picked_per_class_on_validation"])
    return "\n".join(lines) + f"\n\nPicked per demand class on validation: {picks}."


def example_table(m: dict) -> str:
    e = m["example"]
    lines = [(f"Product {e['product_code']}, forecast made at the start of the week of "
             f"{e['origin_week']}:"), "",
             "| Week starting | Weeks ahead | Forecast (units) | 80% range (units) | Actual (units) |",
             "|---|---|---|---|---|"]
    for r in e["rows"]:
        lines.append(f"| {r['week']} | {r['h']} | {r['forecast']:.0f} | {r['low']:.0f} to "
                     f"{r['high']:.0f} | {r['actual']:.0f} |")
    return "\n".join(lines)


def headline(m: dict, d: dict) -> str:
    ours = m["ours"]
    sn, o, best = m["test"]["seasonal_naive"], m["test"][ours], m["test"]["moving_average"]
    ci = m["ours_minus_seasonal_naive_mean_mase_ci95"]
    ci_b = m["ours_minus_best_val_baseline_mean_mase_ci95"]
    assert m["best_baseline_on_validation"] == "moving_average"
    cqr = m["intervals"]["quantile_lgbm_conformal"]
    return (
        f"On {m['n_series']} products and {m['test_origins']} weekly forecast origins "
        f"({m['test_points']:,} forecasts, test weeks {m['test_weeks'][0]} to "
        f"{m['test_weeks'][1]}), the global LightGBM model has a mean MASE of "
        f"{o['mean_mase']:.3f} against {sn['mean_mase']:.3f} for the seasonal naive baseline "
        f"(difference {o['mean_mase'] - sn['mean_mase']:+.3f}, 95% bootstrap interval "
        f"{ci[0]:+.3f} to {ci[1]:+.3f}) and {best['mean_mase']:.3f} for a 4-week moving "
        f"average, the strongest baseline on validation (difference "
        f"{o['mean_mase'] - best['mean_mase']:+.3f}, 95% bootstrap interval {ci_b[0]:+.3f} to "
        f"{ci_b[1]:+.3f}). WAPE is {pct(o['wape'])} for the model, {pct(sn['wape'])} for seasonal naive "
        f"and {pct(best['wape'])} for the moving average. Its 80% ranges, after conformal "
        f"calibration, contained the real weekly demand {pct(cqr['coverage'])} of the time."
    )


def replace(text: str, key: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {key} -->\n).*?(<!-- /{key} -->)", re.DOTALL)
    if not pat.search(text):
        raise SystemExit(f"marker {key} missing in README")
    return pat.sub(lambda mm: mm.group(1) + body + "\n" + mm.group(2), text)


def main() -> None:
    m = json.loads((ROOT / "results/metrics.json").read_text())
    d = json.loads((ROOT / "results/data_summary.json").read_text())
    readme = ROOT / "README.md"
    text = readme.read_text()
    for key, body in {
        "HEADLINE": headline(m, d),
        "MAIN": main_table(m),
        "CLASS": group_table(m, "demand_class", CLASS_ORDER),
        "TIER": group_table(m, "volume_tier", ["top 1-100", "101-200", "201-300"]),
        "HORIZON": horizon_table(m),
        "INTERVALS": interval_table(m),
        "VALIDATION": validation_table(m),
        "EXAMPLE": example_table(m),
    }.items():
        text = replace(text, key, body)
    readme.write_text(text)
    print("README tables updated")


if __name__ == "__main__":
    main()
