"""Post hoc, not registered: 10,000-resample intervals for the registered Ratio endpoint,
lambda picks of Penalized, the registered 2% equivalence margin applied to the
registered intervals, and the share of block costs that a re-draw actually changed.

Reads only the sealed unit files of one run folder; writes one json file.
Usage: python scripts/posthoc_summary.py results/runs/extension-1 results/posthoc-summary.json
"""
import json
import sys
from collections import Counter

import numpy as np

DATASETS = ["FitzpatrickClean", "Fitzpatrick", "CIFAR100"]
RHOS = ["0.0", "0.25", "0.5", "1.0"]
N_BOOT = 10_000


def load(run, name):
    with open(f"{run}/{name}-units.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def percentile_ci(values, idx):
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def ratio_ci(num, den, idx):
    stats = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def main(run, out):
    rng = np.random.default_rng(20261209)
    result = {"label": "actual local execution", "registered": False, "run": run, "n_boot": N_BOOT,
              "bootstrap_seed": 20261209, "datasets": {}}
    with open(f"{run}/summary.json", encoding="utf-8") as fh:
        summary = json.load(fh)
    for name in DATASETS:
        units = load(run, name)
        n = len(units)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        cost = lambda key: np.array([u["methods"][key]["true_cost"] for u in units])
        base, thr, oracle = cost("base"), cost("thr"), cost("ratio_rho0.0")
        n_blocks = len(units[0]["true_block_costs"])
        entry = {"n_units": n, "n_blocks": n_blocks,
                 "share_thr": {"estimate": float((base - thr).mean() / (base - oracle).mean()),
                               "ci95": ratio_ci(base - thr, base - oracle, idx)},
                 "ratio": {}, "penalized_lambda_counts": {}, "blocks_changed_fraction": {}}
        for rho in RHOS:
            delta = cost(f"ratio_rho{rho}") - thr
            entry["ratio"][f"rho{rho}"] = {"delta_vs_thr": float(delta.mean()),
                                           "ci95": percentile_ci(delta, idx)}
            lambdas = Counter(str(u["methods"][f"penalized_rho{rho}"]["lambda"]) for u in units)
            entry["penalized_lambda_counts"][f"rho{rho}"] = dict(sorted(lambdas.items()))
            changed = np.array([u["methods"][f"ratio_rho{rho}"]["blocks_changed"] for u in units])
            entry["blocks_changed_fraction"][f"rho{rho}"] = float(changed.mean() / n_blocks)
        margin = 0.02 * float(base.mean())
        entry["equivalence_margin"] = margin
        for rho in RHOS:
            reg = summary["datasets"][name][f"ratio_rho{rho}"]
            lo, hi = reg["delta_vs_thr_ci95"]
            inside = -margin < lo and hi < margin
            signed = lo > 0 or hi < 0
            entry["ratio"][f"rho{rho}"]["registered_ci95"] = [lo, hi]
            entry["ratio"][f"rho{rho}"]["registered_reading"] = (
                "sign clear, inside the 2% margin" if inside and signed else
                "sign clear, beyond the 2% margin" if signed else
                "tie" if inside else "inconclusive")
        result["datasets"][name] = entry
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
