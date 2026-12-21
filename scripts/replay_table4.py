"""Replay Table 4 (separable loss) for the candidate author configurations listed in BASELINE_FIDELITY.md."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG.parents[1] / "toolkit"))
from prt import integrity  # noqa: E402
from src.udcp import replay  # noqa: E402

DATA = PKG.parents[1] / "cache" / "datasets" / "hf-cmpatino-utility_driven_prediction-fe7136c"
GRID = [0, 0.001, 0.01, 0.1, 1, 10]
FITZ = ["init_scores_fitzpatrick", "init_scores_fitzpatrick_clean"]
CANDIDATES = {
    "C1": (FITZ, GRID),
    "C2": (FITZ, [0, 0.01]),
    "C3": (["init_scores_fitzpatrick_clean"], GRID),
    "C4": (["init_scores_fitzpatrick"], GRID),
    "C5": (["init_scores_cifar"], GRID),
    "C6": (["init_scores_cifar"], [0, 0.01]),
}
REPORTED = {
    "FitzpatrickClean": {"base": 34.356, "penalized": 22.257, "ratio": 17.481,
                         "table7": [20.517, 22.257, 24.088, 23.515, 23.780]},
    "Fitzpatrick": {"base": 86.373, "penalized": 72.986, "ratio": 60.805,
                    "table7": [71.937, 72.986, 83.053, 77.088, 75.293]},
    "CIFAR100": {"base": 29.146, "penalized": 6.915, "ratio": 4.442,
                 "table7": [15.039, 6.915, 5.644, 5.846, 6.354]},
}


def summarize(rows):
    df = pd.DataFrame(rows)
    out = []
    for (dataset, fold, method, lam), g in df.groupby(["dataset", "fold", "loss_function", "lambda"]):
        out.append({"dataset": dataset, "fold": fold, "method": method, "lambda": lam, "n_trials": len(g),
                    "median_of_means": float(np.median(g.sum_penalties_mean)),
                    "sd_of_means": float(g.sum_penalties_mean.std(ddof=1)) if len(g) > 1 else None,
                    "mean_coverage": float(g.empirical_coverage.mean()),
                    "median_size": float(np.median(g.size_mean)),
                    "trials_with_stale_calibration_costs": int(g.calibration_costs_stale.sum())})
    return out


def main(out_dir, names):
    out = PKG / out_dir
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        ids, lambdas = CANDIDATES[name]
        started = time.time()
        rows = list(replay.replay(DATA, ids, lambdas, n_trials=10))
        with integrity.open_new(out / f"{name}-iterations.jsonl") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summary = {"candidate": name, "probabilities_ids": ids, "lambdas": lambdas, "seed": 42, "n_trials": 10,
                   "seconds": round(time.time() - started, 2), "cells": summarize(rows)}
        with integrity.open_new(out / f"{name}-summary.json") as f:
            json.dump(summary, f, indent=1)
        print(name, summary["seconds"], "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("candidates", nargs="+", choices=sorted(CANDIDATES))
    a = ap.parse_args()
    main(a.out_dir, a.candidates)
