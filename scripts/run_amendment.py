"""Sealed runner for AMENDMENT-1.md (cost-spread sweep).

python scripts/run_amendment.py launch <run_name>   checks both seals, then runs the sweep in a child process with a receipt
Output goes to results/runs/<run_name>/, which must not exist yet.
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
from src.udcp import replay, spread, stress  # noqa: E402

DATA = PKG.parents[1] / "cache" / "datasets" / "hf-cmpatino-utility_driven_prediction-fe7136c"
COHORT = {0: "init_scores_fitzpatrick_clean", 1: "init_scores_fitzpatrick", 2: "init_scores_cifar"}
SEALS = ("results/freeze.json", "results/freeze-amendment-1.json")
SEALED_RUN = PKG / "results" / "runs" / "extension-1"
N_UNITS = 200
N_BOOT = 2000
TIE_FRACTION = 0.02
N_FAMILIES = len(COHORT) * len(spread.SPREAD_NAMES)
BAND_LEVEL = 1 - 0.05 / N_FAMILIES


class SealError(RuntimeError):
    pass


def require_seals(pkg=PKG):
    for s in SEALS:
        if not (pkg / s).exists():
            raise SealError(f"no seal at {s}")
        changed = integrity.check_seal(str(pkg), s)
        if changed:
            raise SealError(f"{s}: sealed files changed: {changed}")


def _ci(stats, level=0.95):
    lo, hi = np.quantile(stats, [(1 - level) / 2, 1 - (1 - level) / 2])
    return [float(lo), float(hi)]


def _break_even(curve):
    """First tenth at which the mean Delta curve reaches zero from below, linearly interpolated; None if never."""
    for t in range(1, len(curve)):
        if curve[t - 1] < 0 <= curve[t]:
            return (t - 1 + (-curve[t - 1]) / (curve[t] - curve[t - 1])) / 10
    return None


def analyse_arm(arm_units, margin, rng_seed=0):
    """arm_units: list over units of one arm's record. All intervals resample units with one shared index draw."""
    n = len(arm_units)
    cost = lambda key: np.array([u[key]["true_cost"] for u in arm_units])  # noqa: E731
    cover = lambda key: np.array([u[key]["coverage"] for u in arm_units])  # noqa: E731
    base, thr, oracle = cost("base"), cost("thr"), cost("ratio_t0")
    ratio = np.stack([cost(f"ratio_t{t}") for t in spread.TENTHS])
    pen = np.stack([cost(f"penalized_t{t}") for t in spread.TENTHS])
    d_ratio, d_pen = ratio - thr, pen - thr
    cov_diff = np.stack([cover(f"ratio_t{t}") for t in spread.TENTHS]) - cover("thr")

    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    gain = (base - oracle)[idx].mean(axis=1)
    s_thr_b = (base - thr)[idx].mean(axis=1) / gain
    dr_b = d_ratio[:, idx].mean(axis=2)
    dp_b = d_pen[:, idx].mean(axis=2)
    cov_b = cov_diff[:, idx].mean(axis=2)
    share_b = (base - ratio)[:, idx].mean(axis=2) / gain

    dr = d_ratio.mean(axis=1)
    sd = dr_b.std(axis=1, ddof=1)
    safe_sd = np.where(sd > 0, sd, np.inf)
    crit = float(np.quantile(np.max(np.abs(dr_b - dr[:, None]) / safe_sd[:, None], axis=0), BAND_LEVEL))
    band = np.stack([dr - crit * sd, dr + crit * sd], axis=1)

    be_b = [_break_even(dr_b[:, b]) for b in range(N_BOOT)]
    be_found = [x for x in be_b if x is not None]
    thr_mean = float(thr.mean())
    res = {"n_units": n, "mean_base": float(base.mean()), "mean_thr": thr_mean, "mean_oracle": float(oracle.mean()),
           "tie_margin": margin,
           "share_thr": {"estimate": float((base - thr).mean() / (base - oracle).mean()), "ci95": _ci(s_thr_b)},
           "band_critical_value": crit, "band_level": BAND_LEVEL,
           "break_even_tenths": _break_even(dr),
           "break_even_ci95": _ci(np.array(be_found)) if be_found else None,
           "break_even_resamples_found": len(be_found),
           "crossover_band": next((t / 10 for t in spread.TENTHS if band[t, 0] > 0), None),
           "crossover_pointwise": next((t / 10 for t in spread.TENTHS if _ci(dr_b[t])[0] > 0), None),
           "levels": {}}
    for t in spread.TENTHS:
        lams = [u[f"penalized_t{t}"]["lambda"] for u in arm_units]
        res["levels"][str(t)] = {
            "rho": t / 10,
            "mean_blocks_changed": float(np.mean([u[f"ratio_t{t}"]["blocks_changed"] for u in arm_units])),
            "ratio": {"mean_true_cost": float(ratio[t].mean()), "delta_vs_thr": float(dr[t]),
                      "delta_pct_of_thr": float(100 * dr[t] / thr_mean), "delta_ci95": _ci(dr_b[t]),
                      "delta_band": band[t].tolist(),
                      "inside_tie_margin": bool(-margin < _ci(dr_b[t])[0] and _ci(dr_b[t])[1] < margin),
                      "share": float((base - ratio[t]).mean() / (base - oracle).mean()), "share_ci95": _ci(share_b[t]),
                      "units_ratio_cheaper": int((d_ratio[t] < 0).sum()), "units_thr_cheaper": int((d_ratio[t] > 0).sum()),
                      "coverage_diff_vs_thr": float(cov_diff[t].mean()), "coverage_diff_ci95": _ci(cov_b[t]),
                      "mean_coverage": float(np.mean([u[f"ratio_t{t}"]["coverage"] for u in arm_units]))},
            "penalized": {"mean_true_cost": float(pen[t].mean()), "delta_vs_thr": float(d_pen[t].mean()),
                          "delta_pct_of_thr": float(100 * d_pen[t].mean() / thr_mean), "delta_ci95": _ci(dp_b[t]),
                          "lambda_counts": {str(lam): lams.count(lam) for lam in spread.LAMBDAS},
                          "picks_at_grid_edge": sum(lam in (spread.LAMBDAS[0], spread.LAMBDAS[-1]) for lam in lams),
                          "mean_coverage": float(np.mean([u[f"penalized_t{t}"]["coverage"] for u in arm_units]))},
        }
    res["scales"] = {}
    for s in spread.SCALES:
        rs, ps = cost(f"ratio_scale{s}"), cost(f"penalized_scale{s}")
        lams = [u[f"penalized_scale{s}"]["lambda"] for u in arm_units]
        res["scales"][str(s)] = {
            "ratio_max_abs_diff_vs_exact": float(np.abs(rs - oracle).max()),
            "ratio_units_differing_from_exact": int((rs != oracle).sum()),
            "penalized_delta_vs_thr": float((ps - thr).mean()), "penalized_delta_ci95": _ci((ps - thr)[idx].mean(axis=1)),
            "penalized_minus_exact_penalized": float((ps - pen[0]).mean()),
            "penalized_minus_exact_penalized_ci95": _ci((ps - pen[0])[idx].mean(axis=1)),
            "lambda_counts": {str(lam): lams.count(lam) for lam in spread.LAMBDAS},
        }
    boot = {"share_thr": s_thr_b, "delta_pct_t10": 100 * dr_b[10] / thr[idx].mean(axis=1)}
    return res, boot, idx


def sealed_consistency(name, units):
    """Max |difference| between the {1, 2, 3} arm and the sealed extension-1 units at the shared levels."""
    path = SEALED_RUN / f"{name}-units.jsonl"
    if not path.exists():
        return {"checked": False}
    sealed = [json.loads(line) for line in path.read_text().splitlines()]
    pairs = [("base", "base"), ("thr", "thr"), ("ratio_t0", "ratio_rho0.0"), ("ratio_t5", "ratio_rho0.5"),
             ("ratio_t10", "ratio_rho1.0")]
    worst = 0.0
    for new, old in zip(units, sealed):
        assert new["unit"] == old["unit"]
        arm = new["arms"]["s123"]
        assert arm["true_block_costs"] == [float(x) for x in old["true_block_costs"]]
        for a, b in pairs:
            for field in ("true_cost", "size", "coverage"):
                worst = max(worst, abs(arm[a][field] - old["methods"][b][field]))
    return {"checked": True, "units": len(sealed), "max_abs_diff": worst, "pairs": [list(p) for p in pairs]}


def step(out):
    summary = {"amendment": "AMENDMENT-1.md", "n_units": N_UNITS, "tenths": list(spread.TENTHS),
               "spreads": list(spread.SPREAD_NAMES), "lognormal_sigma": spread.LOGNORMAL_SIGMA,
               "scales": list(spread.SCALES), "lambdas": list(spread.LAMBDAS), "alpha": stress.ALPHA,
               "entropy": stress.ENTROPY, "n_boot": N_BOOT, "band_level": BAND_LEVEL, "datasets": {}}
    progress = out / "progress.jsonl"
    for di, pid in COHORT.items():
        d = replay.load_released(DATA, pid)
        prep = stress.Prepared(d.softmax, d.labels, d.name)
        units = []
        with integrity.open_new(out / f"{d.name}-units.jsonl") as f:
            for unit in range(N_UNITS):
                u = spread.run_unit(prep, di, unit)
                units.append(u)
                f.write(json.dumps(u) + "\n")
                if unit % 20 == 0:
                    integrity.append_progress(progress, {"dataset": d.name, "unit": unit, "time": time.time()})
        ds = {"consistency_with_extension_1": sealed_consistency(d.name, units), "arms": {}}
        boots = {}
        idx0 = None
        for name in spread.SPREAD_NAMES:
            arm_units = [u["arms"][name] for u in units]
            margin = TIE_FRACTION * float(np.mean([a["base"]["true_cost"] for a in arm_units]))
            ds["arms"][name], boots[name], idx = analyse_arm(arm_units, margin)
            assert idx0 is None or np.array_equal(idx, idx0)
            idx0 = idx
        ds["minus_s123"] = {}
        for name in spread.SPREAD_NAMES[1:]:
            a, b = ds["arms"][name], ds["arms"]["s123"]
            ds["minus_s123"][name] = {
                "share_thr": {"estimate": a["share_thr"]["estimate"] - b["share_thr"]["estimate"],
                              "ci95": _ci(boots[name]["share_thr"] - boots["s123"]["share_thr"])},
                "delta_pct_t10": {"estimate": a["levels"]["10"]["ratio"]["delta_pct_of_thr"]
                                  - b["levels"]["10"]["ratio"]["delta_pct_of_thr"],
                                  "ci95": _ci(boots[name]["delta_pct_t10"] - boots["s123"]["delta_pct_t10"])}}
        summary["datasets"][d.name] = ds
        integrity.append_progress(progress, {"dataset": d.name, "done": True, "time": time.time()})
    with integrity.open_new(out / "summary.json") as f:
        json.dump(summary, f, indent=1)


def main(argv):
    if len(argv) == 2 and argv[0] == "launch":
        require_seals()
        out = PKG / "results" / "runs" / argv[1]
        if out.exists():
            raise FileExistsError(f"{out} exists; results are never overwritten")
        out.mkdir(parents=True)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(out), "PYTHONHASHSEED": "0"}
        rec = integrity.run_with_receipt([sys.executable, __file__, "run", str(out)], str(out / "receipt.json.gz"),
                                         cwd=str(PKG), timeout=6 * 3600, env=env)
        with integrity.open_new(out / "run.json") as f:
            json.dump({"step": "amendment-1", "returncode": rec["returncode"], "seconds": rec["seconds"],
                       "timed_out": rec["timed_out"]}, f, indent=1)
        return 0 if rec["returncode"] == 0 else 1
    if len(argv) == 2 and argv[0] == "run":
        require_seals()
        step(Path(argv[1]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
