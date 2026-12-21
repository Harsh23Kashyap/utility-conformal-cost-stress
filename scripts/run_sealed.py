"""Sealed runner for the registered steps in PROTOCOL.md.

python scripts/run_sealed.py launch <step> <run_name>   checks the seal, then runs the step in a child process with a receipt
Steps: replay-cifar (Table 4 replay on CIFAR-100 plus the fresh-score replays) and extension (cost-misspecification
stress test on the evaluation cohort). Output goes to results/runs/<run_name>/, which must not exist yet.
"""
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
COHORT = {0: "init_scores_fitzpatrick_clean", 1: "init_scores_fitzpatrick", 2: "init_scores_cifar"}
N_UNITS = 200
N_BOOT = 2000
GRID = [0, 0.001, 0.01, 0.1, 1, 10]
FITZ = ["init_scores_fitzpatrick", "init_scores_fitzpatrick_clean"]
REPLAYS = {
    "C5": (["init_scores_cifar"], GRID, False),
    "C6": (["init_scores_cifar"], [0, 0.01], False),
    "C2-fresh": (FITZ, [0, 0.01], True),
    "C6-fresh": (["init_scores_cifar"], [0, 0.01], True),
}


class SealError(RuntimeError):
    pass


def require_seal(pkg=PKG):
    if not (pkg / "results" / "freeze.json").exists():
        raise SealError("no seal at results/freeze.json; run prt seal first")
    changed = integrity.check_seal(str(pkg))
    if changed:
        raise SealError(f"sealed files changed: {changed}")


def new_run_dir(run_name, pkg=PKG):
    out = pkg / "results" / "runs" / run_name
    if out.exists():
        raise FileExistsError(f"{out} exists; results are never overwritten")
    out.mkdir(parents=True)
    return out


def step_replay_cifar(out):
    from replay_table4 import summarize  # noqa: E402

    for name, (ids, lambdas, fresh) in REPLAYS.items():
        started = time.time()
        rows = list(replay.replay(DATA, ids, lambdas, n_trials=10, fresh_scores=fresh))
        with integrity.open_new(out / f"{name}-iterations.jsonl") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with integrity.open_new(out / f"{name}-summary.json") as f:
            json.dump({"candidate": name, "probabilities_ids": ids, "lambdas": lambdas, "fresh_scores": fresh,
                       "seed": 42, "n_trials": 10, "seconds": round(time.time() - started, 2),
                       "cells": summarize(rows)}, f, indent=1)


def analyse(units):
    cost = {m: np.array([u["methods"][m]["true_cost"] for u in units]) for m in units[0]["methods"]}
    oracle = cost["ratio_rho0.0"]
    res = {"n_units": len(units),
           "mean_true_cost": {m: float(v.mean()) for m, v in cost.items()},
           "mean_coverage": {m: float(np.mean([u["methods"][m]["coverage"] for u in units])) for m in cost},
           "mean_size": {m: float(np.mean([u["methods"][m]["size"] for u in units])) for m in cost}}
    share = stress.retained_share
    res["share_thr"] = {"estimate": share(cost["base"], cost["thr"], oracle),
                        "ci95": stress.bootstrap_interval(share, [cost["base"], cost["thr"], oracle], N_BOOT)}
    for fam in ("ratio", "penalized"):
        for rho in stress.RHOS:
            key = f"{fam}_rho{rho}"
            delta = cost[key] - cost["thr"]
            res[key] = {
                "share": share(cost["base"], cost[key], oracle),
                "share_ci95": stress.bootstrap_interval(share, [cost["base"], cost[key], oracle], N_BOOT),
                "delta_vs_thr": float(delta.mean()),
                "delta_vs_thr_ci95": stress.bootstrap_interval(lambda d: d.mean(), [delta], N_BOOT),
                "units_method_cheaper_than_thr": int((delta < 0).sum()),
                "units_thr_cheaper_than_method": int((delta > 0).sum()),
            }
    return res


def step_extension(out):
    summary = {"n_units": N_UNITS, "rhos": list(stress.RHOS), "lambdas": list(stress.LAMBDAS), "alpha": stress.ALPHA,
               "entropy": stress.ENTROPY, "n_boot": N_BOOT, "datasets": {}}
    progress = out / "progress.jsonl"
    for di, pid in COHORT.items():
        d = replay.load_released(DATA, pid)
        prep = stress.Prepared(d.softmax, d.labels, d.name)
        units = []
        with integrity.open_new(out / f"{d.name}-units.jsonl") as f:
            for unit in range(N_UNITS):
                u = stress.run_unit(prep, stress.pair_seed(di, unit))
                units.append(u)
                f.write(json.dumps({"unit": unit, **u}) + "\n")
                if unit % 20 == 0:
                    integrity.append_progress(progress, {"dataset": d.name, "unit": unit, "time": time.time()})
        summary["datasets"][d.name] = analyse(units)
    with integrity.open_new(out / "summary.json") as f:
        json.dump(summary, f, indent=1)


STEPS = {"replay-cifar": step_replay_cifar, "extension": step_extension}


def main(argv):
    if len(argv) == 3 and argv[0] == "launch" and argv[1] in STEPS:
        require_seal()
        out = new_run_dir(argv[2])
        env = {"PATH": "/usr/bin:/bin", "HOME": str(out), "PYTHONHASHSEED": "0"}
        rec = integrity.run_with_receipt([sys.executable, __file__, argv[1], str(out)], str(out / "receipt.json.gz"),
                                         cwd=str(PKG), timeout=6 * 3600, env=env)
        with integrity.open_new(out / "run.json") as f:
            json.dump({"step": argv[1], "returncode": rec["returncode"], "seconds": rec["seconds"],
                       "timed_out": rec["timed_out"]}, f, indent=1)
        return 0 if rec["returncode"] == 0 else 1
    if len(argv) == 2 and argv[0] in STEPS:
        require_seal()
        sys.path.insert(0, str(PKG / "scripts"))
        STEPS[argv[0]](Path(argv[1]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
