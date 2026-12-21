"""Independent validator for the sealed Table 4 replay run (CIFAR-100 C5, C6 and the fresh-score replays).

Written from PROTOCOL.md (Secondary measures), BASELINE_FIDELITY.md and the paper's Table 4 statistic (median over
10 runs of the mean sum of penalties per set); it does not import the package's producer code (src/udcp, scripts/).

python validate/validate_replay.py <run_dir> <out_json>
Recomputes every summary cell from the per-trial iteration files, checks trial membership, fold and method labels,
cost draws and the stale-calibration flag, checks the numbers BASELINE_FIDELITY.md reports, and runs planted
corruptions that must each be rejected.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CANDIDATES = {
    "C5": (["CIFAR100"], [0, 0.001, 0.01, 0.1, 1, 10], False),
    "C6": (["CIFAR100"], [0, 0.01], False),
    "C2-fresh": (["Fitzpatrick", "FitzpatrickClean"], [0, 0.01], True),
    "C6-fresh": (["CIFAR100"], [0, 0.01], True),
}
N_TRIALS = 10
N_BLOCKS = {"CIFAR100": 20, "Fitzpatrick": 10, "FitzpatrickClean": 10}
EXACT_TOL = 1e-9

# Numbers BASELINE_FIDELITY.md (Verdict, CIFAR-100) prints from this run, at its printed precision:
# (candidate, dataset, method, lambda) -> median of the 10 test-fold trial means.
REPORTED_MEDIANS = {
    ("C5", "CIFAR100", "Cumulative", 0.0): 29.718,
    ("C5", "CIFAR100", "Cumulative", 0.01): 6.853,
    ("C5", "CIFAR100", "NeymanPearson", 0.0): 4.531,
    ("C5", "CIFAR100", "Cumulative", 0.1): 6.277,
    ("C6", "CIFAR100", "Cumulative", 0.0): 27.427,
    ("C6", "CIFAR100", "Cumulative", 0.01): 7.132,
    ("C6", "CIFAR100", "NeymanPearson", 0.0): 4.271,
    ("C6-fresh", "CIFAR100", "Cumulative", 0.01): 7.021,
    ("C6-fresh", "CIFAR100", "NeymanPearson", 0.0): 4.354,
    ("C2-fresh", "FitzpatrickClean", "Cumulative", 0.01): 23.326,
    ("C2-fresh", "FitzpatrickClean", "NeymanPearson", 0.0): 17.281,
    ("C2-fresh", "Fitzpatrick", "Cumulative", 0.01): 77.596,
    ("C2-fresh", "Fitzpatrick", "NeymanPearson", 0.0): 62.925,
}
REPORTED_MEAN_COVERAGE = {
    ("C5", "CIFAR100", "Cumulative", 0.0): 0.899,
    ("C5", "CIFAR100", "NeymanPearson", 0.0): 0.906,
    ("C6", "CIFAR100", "Cumulative", 0.0): 0.902,
    ("C6", "CIFAR100", "NeymanPearson", 0.0): 0.896,
}
# Per-trial test coverage range of Penalized at lambda 0.01.
REPORTED_COVERAGE_RANGE = {
    ("C6", "CIFAR100"): (0.886, 0.933),
    ("C6-fresh", "CIFAR100"): (0.896, 0.907),
    ("C2-fresh", "FitzpatrickClean"): (0.888, 0.920),
    ("C2-fresh", "Fitzpatrick"): (0.886, 0.917),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_cells(datasets, lambdas):
    cells = [(d, f, "Cumulative", float(lam)) for d in datasets for f in ("validation", "test") for lam in lambdas]
    cells += [(d, f, "NeymanPearson", 0.0) for d in datasets for f in ("validation", "test")]
    return sorted(cells)


def group(rows):
    g = {}
    for r in rows:
        g.setdefault((r["dataset"], r["fold"], r["loss_function"], float(r["lambda"])), []).append(r)
    return g


def recompute_cells(rows):
    out = {}
    for key, rs in group(rows).items():
        m = np.array([r["sum_penalties_mean"] for r in rs])
        out[key] = {"n_trials": len(rs), "median_of_means": float(np.median(m)),
                    "sd_of_means": float(m.std(ddof=1)) if len(rs) > 1 else None,
                    "mean_coverage": float(np.mean([r["empirical_coverage"] for r in rs])),
                    "median_size": float(np.median([r["size_mean"] for r in rs])),
                    "trials_with_stale_calibration_costs": int(sum(bool(r["calibration_costs_stale"]) for r in rs))}
    return out


def close(a, b, tol=EXACT_TOL):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})

    @property
    def passed(self):
        return all(c["ok"] for c in self.items)


def check_candidate(ck, name, rows, summary):
    datasets, lambdas, fresh = CANDIDATES[name]
    ck.add(f"{name}: summary header (lambdas, fresh flag, seed 42, 10 trials)",
           summary.get("lambdas") == lambdas and summary.get("fresh_scores") is fresh
           and summary.get("seed") == 42 and summary.get("n_trials") == N_TRIALS)
    g = group(rows)
    exp = expected_cells(datasets, lambdas)
    ck.add(f"{name}: exactly the registered cells ({len(exp)}: datasets x folds x methods x lambdas)",
           sorted(g) == exp, f"{len(g)} found")
    trials_ok = all(sorted(r["trial_idx"] for r in rs) == list(range(N_TRIALS)) for rs in g.values())
    ck.add(f"{name}: every cell holds trials 0..9 once each", trials_ok)

    within = {}
    for r in rows:
        within.setdefault((r["dataset"], r["loss_function"], float(r["lambda"]), r["fold"]), []).append(r["trial_idx"])
    order_ok = all(v == sorted(v) for v in within.values())
    ck.add(f"{name}: rows appear in trial order within each cell", order_ok)

    costs_ok, stale_ok, pair_ok = True, True, True
    by_trial = {}
    trial0 = {(r["dataset"], r["loss_function"], float(r["lambda"])): r["block_costs"]
              for r in rows if r["trial_idx"] == 0}
    for r in rows:
        nb = N_BLOCKS[r["dataset"]]
        for c in (r["block_costs"], r["calibration_block_costs"]):
            if len(c) != nb or not set(c) <= {1, 2, 3}:
                costs_ok = False
        key3 = (r["dataset"], r["loss_function"], float(r["lambda"]))
        if r["calibration_costs_stale"]:
            if fresh or r["trial_idx"] == 0 or r["calibration_block_costs"] != trial0.get(key3):
                stale_ok = False
        elif r["calibration_block_costs"] != r["block_costs"]:
            stale_ok = False
        by_trial.setdefault((r["dataset"], r["loss_function"], float(r["lambda"]), r["trial_idx"]), []).append(r)
    for rs in by_trial.values():
        folds = sorted(r["fold"] for r in rs)
        if folds != ["test", "validation"] or len({json.dumps(r["block_costs"]) for r in rs}) != 1:
            pair_ok = False
    ck.add(f"{name}: block costs in {{1,2,3}} with 20 (CIFAR-100) or 10 (Fitzpatrick) blocks", costs_ok)
    ck.add(f"{name}: stale flag never set on trial 0 or in a fresh-score replay; a stale row calibrates "
           "on trial 0's costs, every other row on its own", stale_ok)
    ck.add(f"{name}: each trial has one validation and one test row with the same cost draw", pair_ok)
    range_ok = all(0 <= r["empirical_coverage"] <= 1 and r["size_mean"] >= 0
                   and r["size_mean"] - 1e-9 <= r["sum_penalties_mean"] <= 3 * r["size_mean"] + 1e-9 for r in rows)
    ck.add(f"{name}: coverage in [0, 1] and size <= mean set cost <= 3 x size (costs 1 to 3)", range_ok)

    rec = recompute_cells(rows)
    got = {(c["dataset"], c["fold"], c["method"], float(c["lambda"])): c for c in summary.get("cells", [])}
    bad = []
    for key in exp:
        if key not in got or key not in rec:
            bad.append(f"{key} missing")
            continue
        for f, v in rec[key].items():
            g_ = got[key].get(f)
            if f in ("n_trials", "trials_with_stale_calibration_costs"):
                if v != g_:
                    bad.append(f"{key}.{f}")
            elif not (v is None and g_ is None) and not close(v, g_):
                bad.append(f"{key}.{f}")
    ck.add(f"{name}: every summary cell (median of means, SD, mean coverage, median size, trial and stale counts) "
           "recomputed from the iteration file", not bad and len(got) == len(exp), "; ".join(map(str, bad[:5])))
    return rec


def check_reported(ck, recs, rows_by):
    bad = []
    for (cand, d, m, lam), v in REPORTED_MEDIANS.items():
        r = recs.get(cand, {}).get((d, "test", m, lam))
        if r is None or round(r["median_of_means"], 3) != v:
            bad.append(f"{cand} {d} {m} {lam}: {None if r is None else round(r['median_of_means'], 4)} vs {v}")
    ck.add(f"BASELINE_FIDELITY.md: all {len(REPORTED_MEDIANS)} reported medians equal the recomputed cells at 3 decimals",
           not bad, "; ".join(bad))
    bad = []
    for (cand, d, m, lam), v in REPORTED_MEAN_COVERAGE.items():
        r = recs.get(cand, {}).get((d, "test", m, lam))
        if r is None or round(r["mean_coverage"], 3) != v:
            bad.append(f"{cand} {d} {m} {lam}")
    ck.add(f"BASELINE_FIDELITY.md: all {len(REPORTED_MEAN_COVERAGE)} reported mean coverages match", not bad,
           "; ".join(bad))
    bad = []
    for (cand, d), (lo, hi) in REPORTED_COVERAGE_RANGE.items():
        cov = [r["empirical_coverage"] for r in rows_by.get(cand, [])
               if r["dataset"] == d and r["fold"] == "test" and r["loss_function"] == "Cumulative"
               and float(r["lambda"]) == 0.01]
        if len(cov) != N_TRIALS or (round(min(cov), 3), round(max(cov), 3)) != (lo, hi):
            bad.append(f"{cand} {d}: {None if not cov else (round(min(cov), 3), round(max(cov), 3))} vs {(lo, hi)}")
    ck.add(f"BASELINE_FIDELITY.md: all {len(REPORTED_COVERAGE_RANGE)} reported Penalized lambda 0.01 coverage "
           "ranges match the per-trial test rows", not bad, "; ".join(bad))
    c5 = recs.get("C5", {})
    order = [c5.get(("CIFAR100", "test", m, lam), {}).get("median_of_means")
             for m, lam in (("Cumulative", 0.0), ("Cumulative", 0.01), ("NeymanPearson", 0.0))]
    ck.add("C5: ordering Base > Penalized (lambda 0.01) > Ratio on the test fold",
           None not in order and order[0] > order[1] > order[2], str(order))


def validate(rows_by, summaries):
    ck = Checks()
    ck.add("run: exactly the four registered candidates", sorted(rows_by) == sorted(CANDIDATES)
           and sorted(summaries) == sorted(CANDIDATES))
    recs = {}
    for name in CANDIDATES:
        try:
            recs[name] = check_candidate(ck, name, rows_by[name], summaries[name])
        except (KeyError, TypeError, ValueError) as exc:
            ck.add(f"{name}: records have the registered structure", False, repr(exc))
    check_reported(ck, recs, rows_by)
    return ck, recs


def load_run(run_dir):
    rows, summ = {}, {}
    for name in CANDIDATES:
        rows[name] = [json.loads(x) for x in (run_dir / f"{name}-iterations.jsonl").read_text().splitlines() if x.strip()]
        summ[name] = json.loads((run_dir / f"{name}-summary.json").read_text())
    return rows, summ


def test_rows(rows, d, m, lam):
    return [i for i, r in enumerate(rows) if r["dataset"] == d and r["fold"] == "test"
            and r["loss_function"] == m and float(r["lambda"]) == lam]


def corruptions(rows, summ):
    cases = []

    def reorder(r, s):
        r = copy.deepcopy(r)
        idx = test_rows(r["C5"], "CIFAR100", "NeymanPearson", 0.0)
        r["C5"][idx[2]], r["C5"][idx[5]] = r["C5"][idx[5]], r["C5"][idx[2]]
        return r, s
    cases.append(("reorder: two C5 Ratio test trials swapped in the iteration file", reorder))

    def score_change(r, s):
        r = copy.deepcopy(r)
        idx = test_rows(r["C5"], "CIFAR100", "Cumulative", 0.01)
        vals = sorted((r["C5"][i]["sum_penalties_mean"], i) for i in idx)
        r["C5"][vals[5][1]]["sum_penalties_mean"] += 0.01
        return r, s
    cases.append(("score change: one middle C5 Penalized lambda 0.01 trial mean raised by 0.01", score_change))

    def summary_change(r, s):
        s = copy.deepcopy(s)
        for c in s["C6-fresh"]["cells"]:
            if c["fold"] == "test" and c["method"] == "NeymanPearson":
                c["median_of_means"] -= 0.05
        return r, s
    cases.append(("score change: C6-fresh Ratio test median lowered by 0.05 in the summary", summary_change))

    def drop_trial(r, s):
        r = copy.deepcopy(r)
        del r["C6"][test_rows(r["C6"], "CIFAR100", "Cumulative", 0.0)[7]]
        return r, s
    cases.append(("membership change: one C6 Base test trial dropped", drop_trial))

    def dup_trial(r, s):
        r = copy.deepcopy(r)
        idx = test_rows(r["C2-fresh"], "Fitzpatrick", "NeymanPearson", 0.0)
        repl = copy.deepcopy(r["C2-fresh"][idx[3]])
        repl["trial_idx"] = r["C2-fresh"][idx[4]]["trial_idx"]
        r["C2-fresh"][idx[4]] = repl
        return r, s
    cases.append(("membership change: C2-fresh Fitzpatrick Ratio trial 4 replaced by a copy of trial 3", dup_trial))

    def method_flip(r, s):
        r = copy.deepcopy(r)
        r["C5"][test_rows(r["C5"], "CIFAR100", "NeymanPearson", 0.0)[0]]["loss_function"] = "Cumulative"
        return r, s
    cases.append(("label flip: one C5 Ratio row relabelled as Cumulative", method_flip))

    def fold_flip(r, s):
        r = copy.deepcopy(r)
        r["C6"][test_rows(r["C6"], "CIFAR100", "Cumulative", 0.01)[1]]["fold"] = "validation"
        return r, s
    cases.append(("label flip: one C6 Penalized test row relabelled as validation", fold_flip))

    def stale_flip(r, s):
        r = copy.deepcopy(r)
        r["C6-fresh"][test_rows(r["C6-fresh"], "CIFAR100", "Cumulative", 0.01)[3]]["calibration_costs_stale"] = True
        return r, s
    cases.append(("label flip: stale-calibration flag set on one fresh-score row", stale_flip))

    out = []
    for title, fn in cases:
        cr, cs = fn(rows, summ)
        ck, _ = validate(cr, cs)
        failed = [c["name"] for c in ck.items if not c["ok"]]
        out.append({"name": title, "rejected": not ck.passed, "failed_checks": failed[:4]})
    return out


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    run_dir, out = Path(argv[0]).resolve(), Path(argv[1]).resolve()
    if out.exists():
        raise FileExistsError(f"{out} exists; validation records are never overwritten")
    pkg = Path(__file__).resolve().parents[1]
    rows, summ = load_run(run_dir)
    ck, recs = validate(rows, summ)
    sys.path.insert(0, str(pkg.parents[1] / "toolkit"))
    from prt import integrity
    changed = integrity.check_seal(str(pkg))
    ck.items.insert(0, {"name": "seal: no file sealed in results/freeze.json has changed", "ok": not changed,
                        "detail": str(changed) if changed else ""})
    corr = corruptions(rows, summ)
    rel = lambda p: str(p.relative_to(pkg))
    files = [f"{n}-iterations.jsonl" for n in CANDIDATES] + [f"{n}-summary.json" for n in CANDIDATES]
    record = {
        "validator": "validate/validate_replay.py",
        "label": "separately implemented local validation",
        "run": rel(run_dir),
        "inputs": {rel(run_dir / f): sha256(run_dir / f) for f in files},
        "passed": ck.passed and all(c["rejected"] for c in corr),
        "checks": ck.items,
        "corruption_tests": corr,
        "recomputed": {
            "primary_endpoint": {f"{c}|{k[0]}|{k[2]}|lambda {k[3]}": v["median_of_means"]
                                 for c, cells in recs.items() for k, v in cells.items() if k[1] == "test"},
        },
        "notes": [
            "The Table 4 replay is a secondary measure; the primary endpoint of PROTOCOL.md is validated in "
            "extension-validation.json. Here 'primary_endpoint' holds the recomputed Table 4 statistic (median "
            "over 10 trials of the test-fold mean set cost) for every test cell.",
            "Not done: rebuilding individual trials from the released softmax arrays; that needs the authors' "
            "seeded loop order and is covered for the extension's own sets in extension-validation.json.",
        ],
    }
    with open(out, "x") as f:
        json.dump(record, f, indent=1)
    print(json.dumps({"passed": record["passed"],
                      "failed_checks": [c["name"] for c in ck.items if not c["ok"]],
                      "corruptions_not_rejected": [c["name"] for c in corr if not c["rejected"]]}, indent=1))
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
