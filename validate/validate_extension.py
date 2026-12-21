"""Independent validator for the sealed cost-misspecification extension.

Written from PROTOCOL.md, the paper's set definitions and the authors' released losses.py; it does not import
the package's producer code (src/udcp, scripts/).

python validate/validate_extension.py <run_dir> <out_json>
  <run_dir>   results/runs/<name>, holding summary.json and the three *-units.jsonl files
  <out_json>  new record path; refused if it exists
"""
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
DATA = PKG.parents[1] / "cache" / "datasets" / "hf-cmpatino-utility_driven_prediction-fe7136c"

ALPHA = 0.1
ENTROPY = 20261209
RHOS = (0.0, 0.25, 0.5, 1.0)
LAMBDAS = (0.001, 0.01, 0.1, 1, 10)
N_UNITS = 200
N_BOOT = 2000
RECOMPUTE_UNITS = (0, 49, 100, 150, 199)
# Bootstrap endpoints are Monte Carlo quantities; a validator with its own resampling can only match them to
# within resampling error. 20% of the reported half-width is about four times the error expected at 2,000 draws.
CI_REL_TOL = 0.20
EXACT_TOL = 1e-9

DATASETS = {
    "FitzpatrickClean": dict(index=0, folder="init_scores_fitzpatrick_clean", n_cal=3000, n_classes=48),
    "Fitzpatrick": dict(index=1, folder="init_scores_fitzpatrick", n_cal=6000, n_classes=114),
    "CIFAR100": dict(index=2, folder="init_scores_cifar", n_cal=25000, n_classes=100),
}
RELEASED_SHA256 = {
    "init_scores_fitzpatrick_clean/model_predictions.npy": "76afbe76d8b8fa093ce48a4814645865e5ea4f81d4a4a6ebd6506179579091b4",
    "init_scores_fitzpatrick_clean/labels.npy": "70b7ca0b65d38250180f0ce8a71315ceaf84bc367a45ebca25c76ce5bce88763",
    "init_scores_fitzpatrick/model_predictions.npy": "e89620feee7e1d4c08a5b3dcae869bc62e2ee657cdb0eb5ba95b3e5f870282d4",
    "init_scores_fitzpatrick/labels.npy": "89baefb5bdb76f06e97af74564d29d5711d19ebc2eaf8b54d91891a30f2c0789",
    "init_scores_cifar/model_predictions.npy": "ce6ef9d8f890552b9e5b4604bd34af51abb61238d7c8e23af26e727dd88ec443",
    "init_scores_cifar/labels.npy": "233cdd4afc94cd00f3ddec6f8640168bf76a6872168cf6c5a9990ac9f144be3b",
}
METHODS = ["base", "thr"] + [f"{fam}_rho{r}" for r in RHOS for fam in ("ratio", "penalized")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def n_blocks(name, k):
    return 20 if name == "CIFAR100" else 10


def block_of_label(name, k):
    labels = np.arange(k)
    return labels // 5 if name == "CIFAR100" else labels // (k // 10 + 1)


def split_sizes(n, n_cal):
    n_val = (n - n_cal) // 2
    return n_cal, n_val, n - n_cal - n_val


def unit_draws(d_index, unit, n, n_blocks_):
    """The protocol's per-unit draws, in its stated order, from SeedSequence(entropy, spawn_key=(d, u))."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy=ENTROPY, spawn_key=(d_index, unit)))
    perm = rng.permutation(n)
    true_costs = rng.integers(1, 4, size=n_blocks_)
    order = rng.permutation(n_blocks_)
    redraw = rng.integers(1, 4, size=n_blocks_)
    return perm, true_costs, order, redraw


def assumed_costs(true_costs, order, redraw, rho):
    c = true_costs.copy()
    m = int(round(rho * len(true_costs)))
    c[order[:m]] = redraw[order[:m]]
    return c


# Set constructions follow the authors' released losses.py (NeymanPearson and Cumulative classes).
def ratio_sets(p_cal, y_cal, p_eval, label_cost):
    n = len(y_cal)
    cal = p_cal[np.arange(n), y_cal] / label_cost[y_cal]
    q = np.quantile(cal, math.ceil((n + 1) * ALPHA) / n, method="higher")
    return (p_eval / label_cost[None, :]) >= q


def cumulative_cal_scores(p, y, label_cost, lam):
    order = p.argsort(1)[:, ::-1]
    sp = np.take_along_axis(p, order, axis=1)
    sc = label_cost[order]
    pos = np.where(order == y[:, None])[1]
    rows = np.arange(len(y))
    return sp.cumsum(axis=1)[rows, pos] + lam * sc.cumsum(axis=1)[rows, pos]


def cumulative_sets(p_cal, y_cal, p_eval, label_cost, lam):
    n = len(y_cal)
    cal = cumulative_cal_scores(p_cal, y_cal, label_cost, lam)
    q = np.quantile(cal, math.ceil((n + 1) * (1 - ALPHA)) / n, method="higher")
    order = p_eval.argsort(1)[:, ::-1]
    sp = np.take_along_axis(p_eval, order, axis=1)
    sc = label_cost[order]
    keep_sorted = (sp.cumsum(axis=1) + lam * sc.cumsum(axis=1)) <= q
    return np.take_along_axis(keep_sorted, order.argsort(axis=1), axis=1)


def evaluate(sets, y, label_cost_true):
    return {"true_cost": float((sets * label_cost_true[None, :]).sum(axis=1).mean()),
            "size": float(sets.sum(axis=1).mean()),
            "coverage": float(sets[np.arange(len(y)), y].mean())}


def recompute_unit(name, softmax, labels, unit):
    spec = DATASETS[name]
    n, k = softmax.shape
    nb = n_blocks(name, k)
    blk = block_of_label(name, k)
    perm, true_costs, order, redraw = unit_draws(spec["index"], unit, n, nb)
    n_cal, n_val, _ = split_sizes(n, spec["n_cal"])
    # PROTOCOL.md permutes the split labels (calibration 0, validation 1, test 2), as the authors' main.py does.
    split = np.repeat([0, 1, 2], split_sizes(n, spec["n_cal"]))[perm]
    cal, val, test = (np.flatnonzero(split == s) for s in (0, 1, 2))
    pc, yc, pv, pt, yt = softmax[cal], labels[cal], softmax[val], softmax[test], labels[test]
    c_true = true_costs[blk].astype(float)
    ones = np.ones(k)
    out = {"true_block_costs": true_costs.tolist(), "methods": {}}
    out["methods"]["base"] = evaluate(cumulative_sets(pc, yc, pt, ones, 0.0), yt, c_true)
    out["methods"]["thr"] = evaluate(ratio_sets(pc, yc, pt, ones), yt, c_true)
    for rho in RHOS:
        hat_blocks = assumed_costs(true_costs, order, redraw, rho)
        changed = int((hat_blocks != true_costs).sum())
        c_hat = hat_blocks[blk].astype(float)
        r = evaluate(ratio_sets(pc, yc, pt, c_hat), yt, c_true)
        r["blocks_changed"] = changed
        out["methods"][f"ratio_rho{rho}"] = r
        val_cost = [float((cumulative_sets(pc, yc, pv, c_hat, lam) * c_hat[None, :]).sum(axis=1).mean())
                    for lam in LAMBDAS]
        lam = LAMBDAS[int(np.argmin(val_cost))]
        pen = evaluate(cumulative_sets(pc, yc, pt, c_hat, lam), yt, c_true)
        pen["lambda"] = lam
        pen["blocks_changed"] = changed
        out["methods"][f"penalized_rho{rho}"] = pen
    return out


def share(base, method, oracle):
    return float((base - method).mean() / (base - oracle).mean())


def boot_ci(stat, arrays, seed=0):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    idx = rng.integers(0, n, size=(N_BOOT, n))
    vals = np.array([stat(*[a[i] for a in arrays]) for i in idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def recompute_endpoints(units):
    cost = {m: np.array([u["methods"][m]["true_cost"] for u in units]) for m in METHODS}
    oracle = cost["ratio_rho0.0"]
    res = {"share_thr": share(cost["base"], cost["thr"], oracle),
           "share_thr_ci95": boot_ci(share, [cost["base"], cost["thr"], oracle])}
    for fam in ("ratio", "penalized"):
        for rho in RHOS:
            key = f"{fam}_rho{rho}"
            delta = cost[key] - cost["thr"]
            res[key] = {"delta_vs_thr": float(delta.mean()),
                        "delta_vs_thr_ci95": boot_ci(lambda d: d.mean(), [delta]),
                        "share": share(cost["base"], cost[key], oracle),
                        "share_ci95": boot_ci(share, [cost["base"], cost[key], oracle]),
                        "units_method_cheaper_than_thr": int((delta < 0).sum()),
                        "units_thr_cheaper_than_method": int((delta > 0).sum())}
    res["means"] = {stat: {m: float(np.mean([u["methods"][m][stat] for u in units])) for m in METHODS}
                    for stat in ("true_cost", "coverage", "size")}
    return res


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})

    @property
    def passed(self):
        return all(c["ok"] for c in self.items)


def close(a, b, tol=EXACT_TOL):
    return abs(a - b) <= tol * max(1.0, abs(b))


def ci_close(mine, reported):
    half = max((reported[1] - reported[0]) / 2, 1e-12)
    return all(abs(m - r) <= CI_REL_TOL * half for m, r in zip(mine, reported))


def check_dataset(ck, name, units, summ, arrays, recompute_ids):
    spec = DATASETS[name]
    softmax, labels = arrays[name]
    n, k = softmax.shape
    _, _, n_test = split_sizes(n, spec["n_cal"])
    nb = n_blocks(name, k)

    ck.add(f"{name}: shape of released arrays", (k == spec["n_classes"] and len(labels) == n
                                                   and len(np.unique(labels)) == k), f"{n} x {k}")
    ids = [u.get("unit") for u in units]
    ck.add(f"{name}: unit ids are 0..{N_UNITS - 1} in order, no gaps or repeats", ids == list(range(N_UNITS)),
           f"{len(ids)} units")
    ck.add(f"{name}: every unit has exactly the registered methods",
           all(sorted(u["methods"]) == sorted(METHODS) for u in units))

    ok_int = True
    ok_bounds = True
    ok_ident = True
    for u in units:
        tb = np.array(u["true_block_costs"])
        if len(tb) != nb or not set(tb.tolist()) <= {1, 2, 3}:
            ok_ident = False
        for m, r in u["methods"].items():
            for stat in ("true_cost", "size", "coverage"):
                x = r[stat] * n_test
                if abs(x - round(x)) > 1e-6:
                    ok_int = False
            if not (0 <= r["coverage"] <= 1 and tb.min() * r["size"] - 1e-9 <= r["true_cost"] <= tb.max() * r["size"] + 1e-9):
                ok_bounds = False
        changed = [u["methods"][f"ratio_rho{rho}"].get("blocks_changed", -1) for rho in RHOS]
        pen_changed = [u["methods"][f"penalized_rho{rho}"].get("blocks_changed", -1) for rho in RHOS]
        caps = [int(round(rho * nb)) for rho in RHOS]
        if changed != pen_changed or changed[0] != 0 or any(c > cap for c, cap in zip(changed, caps)):
            ok_ident = False
        if any(u["methods"][f"penalized_rho{rho}"].get("lambda") not in LAMBDAS for rho in RHOS):
            ok_ident = False
    ck.add(f"{name}: test-fold split size {n_test}; cost, size and coverage times n_test are integers", ok_int)
    ck.add(f"{name}: coverage in [0, 1] and min block cost x size <= true cost <= max block cost x size", ok_bounds)
    ck.add(f"{name}: block costs in {{1,2,3}}, {nb} blocks, blocks_changed 0 at rho 0, nested caps round(rho B), "
           "Ratio and Penalized share the assumed costs, lambda in grid", ok_ident)

    rec = recompute_endpoints(units)
    for stat, key in (("true_cost", "mean_true_cost"), ("coverage", "mean_coverage"), ("size", "mean_size")):
        bad = [m for m in METHODS if not close(rec["means"][stat][m], summ[key][m])]
        ck.add(f"{name}: summary {key} equals the mean over unit files for all 10 methods", not bad,
               f"mismatched: {bad}" if bad else "")
    bad_point, bad_ci, bad_count = [], [], []
    if not close(rec["share_thr"], summ["share_thr"]["estimate"]):
        bad_point.append("share_thr")
    if not ci_close(rec["share_thr_ci95"], summ["share_thr"]["ci95"]):
        bad_ci.append("share_thr")
    for fam in ("ratio", "penalized"):
        for rho in RHOS:
            key = f"{fam}_rho{rho}"
            for f in ("delta_vs_thr", "share"):
                if not close(rec[key][f], summ[key][f]):
                    bad_point.append(f"{key}.{f}")
            for f in ("delta_vs_thr_ci95", "share_ci95"):
                if not ci_close(rec[key][f], summ[key][f]):
                    bad_ci.append(f"{key}.{f}")
            for f in ("units_method_cheaper_than_thr", "units_thr_cheaper_than_method"):
                if rec[key][f] != summ[key][f]:
                    bad_count.append(f"{key}.{f}")
    ck.add(f"{name}: primary endpoint Delta, shares S(rho) and S_THR recomputed from unit files equal summary",
           not bad_point, f"mismatched: {bad_point}" if bad_point else "")
    ck.add(f"{name}: bootstrap 95% intervals recomputed independently agree within {CI_REL_TOL:.0%} of half-width",
           not bad_ci, f"outside: {bad_ci}" if bad_ci else "")
    ck.add(f"{name}: discordant unit counts equal summary", not bad_count, f"mismatched: {bad_count}" if bad_count else "")
    cost = {m: np.array([u["methods"][m]["true_cost"] for u in units]) for m in METHODS}
    gap = (cost["base"] - cost["ratio_rho0.0"]).mean()
    ident = all(close(rec[f"ratio_rho{r}"]["share"] - rec["share_thr"], -rec[f"ratio_rho{r}"]["delta_vs_thr"] / gap, 1e-9)
                for r in RHOS) and close(rec["ratio_rho0.0"]["share"], 1.0)
    ck.add(f"{name}: identity S(rho) - S_THR = -Delta / mean(Base - Ratio(c)), and S(0) = 1", ident)

    mism = []
    for uid in recompute_ids:
        if uid >= len(units):
            mism.append(f"unit {uid} missing")
            continue
        fresh = recompute_unit(name, softmax, labels, uid)
        got = units[uid]
        if fresh["true_block_costs"] != got["true_block_costs"]:
            mism.append(f"unit {uid} true_block_costs")
        for m in METHODS:
            for f, v in fresh["methods"][m].items():
                g = got["methods"][m].get(f)
                if g is None or not close(float(v), float(g)):
                    mism.append(f"unit {uid} {m}.{f}: {v} vs {g}")
    ck.add(f"{name}: sets, true costs, coverage, size, lambda and blocks_changed of units {list(recompute_ids)} "
           "rebuilt from released softmax match the unit file", not mism, "; ".join(mism[:6]))
    return rec


def hypotheses(recs, summaries):
    out = {}
    for name, rec in recs.items():
        base_mean = summaries[name]["mean_true_cost"]["base"]
        margin = 0.02 * base_mean
        deltas = [rec[f"ratio_rho{r}"]["delta_vs_thr"] for r in RHOS]
        r0, r1 = rec["ratio_rho0.0"], rec["ratio_rho1.0"]
        floor = all(
            (x["units_method_cheaper_than_thr"] + x["units_thr_cheaper_than_method"]) >= 20 for x in (r0, r1)
        ) and r0["units_method_cheaper_than_thr"] > r0["units_thr_cheaper_than_method"] \
            and r1["units_thr_cheaper_than_method"] > r1["units_method_cheaper_than_thr"]
        crossover = next((r for r in RHOS if rec[f"ratio_rho{r}"]["delta_vs_thr_ci95"][0] > 0), None)
        out[name] = {
            "H1_share_thr_at_least_0.5": rec["share_thr"] >= 0.5,
            "H2_delta_below_zero_at_rho0_above_at_rho1": r0["delta_vs_thr_ci95"][1] < 0 < r1["delta_vs_thr_ci95"][0],
            "H2_discordant_floor": floor,
            "H3_non_decreasing": all(b >= a - margin for a, b in zip(deltas, deltas[1:])),
            "crossover_rho": crossover,
        }
    return out


def validate(units_by_ds, summary, arrays, recompute_ids=RECOMPUTE_UNITS):
    ck = Checks()
    ck.add("summary: registered constants (200 units, rho grid, lambda grid, alpha 0.1, entropy, 2,000 resamples)",
           summary.get("n_units") == N_UNITS and summary.get("rhos") == list(RHOS)
           and summary.get("lambdas") == list(LAMBDAS) and summary.get("alpha") == ALPHA
           and summary.get("entropy") == ENTROPY and summary.get("n_boot") == N_BOOT)
    ck.add("summary: exactly the three registered datasets",
           sorted(summary.get("datasets", {})) == sorted(DATASETS) and sorted(units_by_ds) == sorted(DATASETS))
    recs = {}
    for name in DATASETS:
        if name not in units_by_ds or name not in summary.get("datasets", {}):
            ck.add(f"{name}: present", False)
            continue
        try:
            recs[name] = check_dataset(ck, name, units_by_ds[name], summary["datasets"][name], arrays, recompute_ids)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            ck.add(f"{name}: unit or summary records have the registered structure", False, repr(exc))
    return ck, recs


def load_run(run_dir):
    units = {}
    for name in DATASETS:
        with open(run_dir / f"{name}-units.jsonl") as f:
            units[name] = [json.loads(line) for line in f if line.strip()]
    with open(run_dir / "summary.json") as f:
        summary = json.load(f)
    return units, summary


def load_arrays():
    arrays = {}
    for name, spec in DATASETS.items():
        sm = np.load(DATA / spec["folder"] / "model_predictions.npy", allow_pickle=False)
        lb = np.load(DATA / spec["folder"] / "labels.npy", allow_pickle=False)
        arrays[name] = (sm, lb)
    return arrays


def corruptions(units, summary, arrays):
    """Each case returns corrupted (units, summary, arrays); the validator must fail on every one."""
    cases = []

    def reorder(u, s, a):
        u = copy.deepcopy(u)
        u["Fitzpatrick"][10], u["Fitzpatrick"][11] = u["Fitzpatrick"][11], u["Fitzpatrick"][10]
        return u, s, a
    cases.append(("reorder: swap two unit lines in Fitzpatrick", reorder))

    def shuffle_ids(u, s, a):
        u = copy.deepcopy(u)
        u["CIFAR100"][0]["unit"], u["CIFAR100"][1]["unit"] = 1, 0
        return u, s, a
    cases.append(("reorder: relabel unit ids 0 and 1 in CIFAR-100 (content kept in place)", shuffle_ids))

    def score_change(u, s, a):
        u = copy.deepcopy(u)
        n_test = split_sizes(4709, 3000)[2]
        u["FitzpatrickClean"][37]["methods"]["ratio_rho1.0"]["true_cost"] += 1.0 / n_test
        return u, s, a
    cases.append(("score change: one unit's Ratio rho 1 true cost raised by one cost unit on one test point", score_change))

    def summary_score(u, s, a):
        s = copy.deepcopy(s)
        x = s["datasets"]["CIFAR100"]["ratio_rho0.5"]
        x["delta_vs_thr"] = -x["delta_vs_thr"]
        return u, s, a
    cases.append(("score change: sign of CIFAR-100 Delta at rho 0.5 flipped in summary.json", summary_score))

    def drop_unit(u, s, a):
        u = copy.deepcopy(u)
        del u["Fitzpatrick"][120]
        return u, s, a
    cases.append(("membership change: one Fitzpatrick unit dropped", drop_unit))

    def dup_unit(u, s, a):
        u = copy.deepcopy(u)
        repl = copy.deepcopy(u["FitzpatrickClean"][5])
        repl["unit"] = 6
        u["FitzpatrickClean"][6] = repl
        return u, s, a
    cases.append(("membership change: Fitzpatrick Clean unit 6 replaced by a copy of unit 5", dup_unit))

    def foreign_unit(u, s, a):
        u = copy.deepcopy(u)
        repl = copy.deepcopy(u["Fitzpatrick"][150])
        u["FitzpatrickClean"][150]["methods"] = repl["methods"]
        return u, s, a
    cases.append(("membership change: Fitzpatrick Clean unit 150 results taken from the other dataset", foreign_unit))

    def method_swap(u, s, a):
        u = copy.deepcopy(u)
        for unit in u["CIFAR100"][:40]:
            m = unit["methods"]
            m["thr"], m["ratio_rho1.0"] = m["ratio_rho1.0"], m["thr"]
        return u, s, a
    cases.append(("label flip: method labels THR and Ratio rho 1 swapped in 40 CIFAR-100 units", method_swap))

    def class_label_flip(u, s, a):
        a = dict(a)
        sm, lb = a["FitzpatrickClean"]
        lb = lb.copy()
        rng = np.random.default_rng(1)
        idx = rng.choice(len(lb), size=len(lb) // 20, replace=False)
        lb[idx] = (lb[idx] + 1) % sm.shape[1]
        a["FitzpatrickClean"] = (sm, lb)
        return u, s, a
    cases.append(("label flip: 5% of released Fitzpatrick Clean class labels shifted by one", class_label_flip))

    def dataset_swap(u, s, a):
        u = dict(u)
        u["FitzpatrickClean"], u["Fitzpatrick"] = u["Fitzpatrick"], u["FitzpatrickClean"]
        return u, s, a
    cases.append(("label flip: the two Fitzpatrick unit files swapped", dataset_swap))

    results = []
    for title, fn in cases:
        cu, cs, ca = fn(units, summary, arrays)
        ids = (0,) if fn is not class_label_flip else (0, 1)
        ck, _ = validate(cu, cs, ca, recompute_ids=ids)
        failed = [c["name"] for c in ck.items if not c["ok"]]
        results.append({"name": title, "rejected": not ck.passed, "failed_checks": failed[:4]})
    return results


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    run_dir = Path(argv[0]).resolve()
    out = Path(argv[1]).resolve()
    if out.exists():
        raise FileExistsError(f"{out} exists; validation records are never overwritten")

    hashes_ok = {rel: sha256(DATA / rel) == h for rel, h in RELEASED_SHA256.items()}
    arrays = load_arrays()
    units, summary = load_run(run_dir)
    ck, recs = validate(units, summary, arrays)
    ck.items.insert(0, {"name": "released arrays: sha256 equals the pinned value for all 6 files",
                        "ok": all(hashes_ok.values()),
                        "detail": ", ".join(k for k, v in hashes_ok.items() if not v)})

    sys.path.insert(0, str(PKG.parents[1] / "toolkit"))
    from prt import integrity
    changed = integrity.check_seal(str(PKG))
    ck.items.insert(1, {"name": "seal: no file sealed in results/freeze.json has changed", "ok": not changed,
                        "detail": str(changed) if changed else ""})

    hyp = hypotheses(recs, summary["datasets"])
    corr = corruptions(units, summary, arrays)
    rel = lambda p: str(p.relative_to(PKG))
    inputs = {rel(run_dir / f): sha256(run_dir / f) for f in
              ["summary.json"] + [f"{n}-units.jsonl" for n in DATASETS]}
    inputs.update({f"cache/datasets/hf-cmpatino-utility_driven_prediction-fe7136c/{k}": RELEASED_SHA256[k]
                   for k in RELEASED_SHA256})
    record = {
        "validator": "validate/validate_extension.py",
        "label": "separately implemented local validation",
        "run": rel(run_dir),
        "inputs": inputs,
        "passed": ck.passed and all(c["rejected"] for c in corr),
        "checks": ck.items,
        "corruption_tests": corr,
        "recomputed": {
            "primary_endpoint": {name: {f"rho{r}": {"delta_vs_thr": rec[f"ratio_rho{r}"]["delta_vs_thr"],
                                                    "ci95": rec[f"ratio_rho{r}"]["delta_vs_thr_ci95"]}
                                        for r in RHOS} for name, rec in recs.items()},
            "share_thr": {name: {"estimate": rec["share_thr"], "ci95": rec["share_thr_ci95"]}
                          for name, rec in recs.items()},
            "hypotheses": hyp,
        },
        "notes": [
            "Bootstrap intervals use this validator's own resampling (numpy default_rng(0), one index matrix per "
            "interval); they are compared with a tolerance, point estimates and counts with 1e-9.",
            f"Units rebuilt from the released softmax arrays: {list(RECOMPUTE_UNITS)} on each dataset.",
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
