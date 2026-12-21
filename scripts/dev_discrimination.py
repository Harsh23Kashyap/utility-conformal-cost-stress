"""Discriminating-power check on the development slice (seeds outside the evaluation cohort), run before the seal."""
import json
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG.parents[1] / "toolkit"))
from prt import integrity  # noqa: E402
from src.udcp import replay, stress  # noqa: E402

DATA = PKG.parents[1] / "cache" / "datasets" / "hf-cmpatino-utility_driven_prediction-fe7136c"
DEV = {0: "init_scores_fitzpatrick_clean", 1: "init_scores_fitzpatrick"}
N_DEV = 20
COHORT = 200


def main(out_dir):
    out = PKG / out_dir
    out.mkdir(parents=True, exist_ok=False)
    summary = {"n_dev_pairs": N_DEV, "cohort_size": COHORT, "datasets": {}}
    for di, pid in DEV.items():
        d = replay.load_released(DATA, pid)
        prep = stress.Prepared(d.softmax, d.labels, d.name)
        started = time.time()
        units = [stress.run_unit(prep, stress.pair_seed(di, stress.DEV_OFFSET + j)) for j in range(N_DEV)]
        with integrity.open_new(out / f"{d.name}-units.jsonl") as f:
            for j, u in enumerate(units):
                f.write(json.dumps({"unit": stress.DEV_OFFSET + j, **u}) + "\n")
        cost = {m: np.array([u["methods"][m]["true_cost"] for u in units]) for m in units[0]["methods"]}
        cov = {m: float(np.mean([u["methods"][m]["coverage"] for u in units])) for m in units[0]["methods"]}
        res = {"seconds_per_pair": round((time.time() - started) / N_DEV, 3),
               "mean_true_cost": {m: float(v.mean()) for m, v in cost.items()},
               "mean_coverage": cov,
               "ordering_base_gt_penalized_gt_ratio_at_rho0": bool(
                   cost["base"].mean() > cost["penalized_rho0.0"].mean() > cost["ratio_rho0.0"].mean()),
               "share_thr": stress.retained_share(cost["base"], cost["thr"], cost["ratio_rho0.0"])}
        gap = (cost["base"] - cost["ratio_rho0.0"]).mean()
        for rho in stress.RHOS:
            for fam in ("ratio", "penalized"):
                key = f"{fam}_rho{rho}"
                delta = cost[key] - cost["thr"]
                sd = float(delta.std(ddof=1))
                res[key] = {
                    "share": stress.retained_share(cost["base"], cost[key], cost["ratio_rho0.0"]),
                    "delta_vs_thr_mean": float(delta.mean()),
                    "delta_vs_thr_sd": sd,
                    "projected_halfwidth_delta_at_cohort": 1.96 * sd / np.sqrt(COHORT),
                    "projected_halfwidth_share_at_cohort": 1.96 * sd / np.sqrt(COHORT) / gap,
                    "mde_delta_at_cohort_80pct_power": 2.80 * sd / np.sqrt(COHORT),
                }
        summary["datasets"][d.name] = res
    with integrity.open_new(out / "summary.json") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/dev/discrimination")
