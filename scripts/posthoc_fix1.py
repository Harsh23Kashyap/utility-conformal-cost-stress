"""Post hoc, not in the sealed protocol or in AMENDMENT-1.md (review fix round 1).

1. Paired Ratio-minus-THR coverage difference at each sealed rho, from the sealed unit files.
2. Ratio-minus-THR Delta as a percent of mean THR cost at each sealed rho.
3. Blocks re-drawn at each sealed rho under Python round() (round half to even).
4. Exact marginal coverage implied by the Ratio quantile convention at each calibration size.
5. Extremes over AMENDMENT-1 summary.json: coverage-difference intervals, Penalized-minus-THR
   intervals, tie verdicts at t 10, per spread.

Usage: python scripts/posthoc_fix1.py results/runs/extension-1 results/runs/amendment-1 results/posthoc-fix1.json
"""
import json
import math
import sys

import numpy as np

DATASETS = ["FitzpatrickClean", "Fitzpatrick", "CIFAR100"]
RHOS = ["0.0", "0.25", "0.5", "1.0"]
N_BLOCKS = {"FitzpatrickClean": 10, "Fitzpatrick": 10, "CIFAR100": 20}
N_CAL = {"FitzpatrickClean": 3_000, "Fitzpatrick": 6_000, "CIFAR100": 25_000}
ALPHA = 0.1
N_BOOT = 10_000


def load(run, name):
    with open(f"{run}/{name}-units.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def ci(stats):
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def quantile_coverage(n):
    level = math.ceil((n + 1) * ALPHA) / n
    index = int(np.ceil(level * (n - 1)))
    rank = index + 1
    return {"n_cal": n, "quantile_level": level, "rank_of_threshold": rank,
            "coverage": (n + 1 - rank) / (n + 1)}


def sealed_part(run, rng):
    out = {}
    for d in DATASETS:
        units = load(run, d)
        idx = rng.integers(0, len(units), size=(N_BOOT, len(units)))
        thr_cost = np.array([u["methods"]["thr"]["true_cost"] for u in units])
        thr_cov = np.array([u["methods"]["thr"]["coverage"] for u in units])
        rows = {}
        for rho in RHOS:
            m = f"ratio_rho{rho}"
            cost = np.array([u["methods"][m]["true_cost"] for u in units])
            cov = np.array([u["methods"][m]["coverage"] for u in units])
            dcov = cov - thr_cov
            pct = (cost[idx].mean(axis=1) - thr_cost[idx].mean(axis=1)) / thr_cost[idx].mean(axis=1) * 100
            blocks = int(round(float(rho) * N_BLOCKS[d]))
            rows[rho] = {
                "coverage_diff_vs_thr": float(dcov.mean()),
                "coverage_diff_ci95": ci(dcov[idx].mean(axis=1)),
                "delta_pct_of_thr": float((cost.mean() - thr_cost.mean()) / thr_cost.mean() * 100),
                "delta_pct_ci95": ci(pct),
                "blocks_redrawn": blocks,
                "n_blocks": N_BLOCKS[d],
            }
        out[d] = {"n_units": len(units), "ratio": rows, "quantile_convention": quantile_coverage(N_CAL[d])}
    return out


def amendment_part(run):
    with open(f"{run}/summary.json", encoding="utf-8") as fh:
        s = json.load(fh)
    out = {}
    for d in DATASETS:
        arms = {}
        for sp, a in s["datasets"][d]["arms"].items():
            lv = a["levels"]
            cov = [lv[t]["ratio"]["coverage_diff_ci95"] for t in lv]
            pen = {t: lv[t]["penalized"]["delta_ci95"] for t in lv}
            arms[sp] = {
                "coverage_diff_ci95_min_lower": min(c[0] for c in cov),
                "coverage_diff_ci95_max_upper": max(c[1] for c in cov),
                "penalized_levels_interval_includes_or_below_zero": sorted(
                    (t for t, c in pen.items() if c[0] <= 0), key=int),
                "penalized_delta_ci95_min_lower": min(c[0] for c in pen.values()),
                "ratio_levels_inside_tie_margin": sorted(
                    (t for t in lv if lv[t]["ratio"]["inside_tie_margin"]), key=int),
                "t10_inside_tie_margin": lv["10"]["ratio"]["inside_tie_margin"],
            }
        out[d] = arms
    return out


def main(sealed_run, amend_run, path):
    rng = np.random.default_rng(20261214)
    result = {"label": "actual local execution", "in_sealed_protocol": False, "in_amendment_1": False,
              "inputs": [sealed_run, amend_run], "n_boot": N_BOOT, "resampling_stream": 20261214,
              "rounding": "Python round(), round half to even",
              "sealed": sealed_part(sealed_run, rng), "amendment_1": amendment_part(amend_run)}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
