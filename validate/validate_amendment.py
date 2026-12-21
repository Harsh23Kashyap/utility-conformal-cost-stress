"""Second implementation for AMENDMENT-1.md (cost spread crossed with table error).

Written from AMENDMENT-1.md, PROTOCOL.md, the paper's set definitions and the run's raw output files. It does not
import the package's producer code (src/udcp, scripts/) and needs only numpy and the standard library.

python validate/validate_amendment.py <run_dir> <out_json> [--extension-run results/runs/extension-1]
  <run_dir>   results/runs/<name>, holding summary.json and the three *-units.jsonl files
  <out_json>  new record path; refused if it exists

What it does:
  1. checks the sha256 of the released arrays, of the run files, and of every file in both seals;
  2. rebuilds every unit of every dataset from the released softmax outputs and the protocol's draws: splits,
     block costs per spread, table-error levels, scale arm, Base, THR, Ratio and Penalized (lambda selection on the
     validation fold), and compares each leaf with the unit files;
  3. recomputes every summary.json value from the unit files with its own resampling stream: means, Delta,
     Delta percent, shares, tie verdicts, discordant counts, coverage differences, lambda counts, sup-t bands,
     crossover, break-even, scale arm and the spread-minus-s123 contrasts, then the targets A-H1 and A-H2;
  4. plants corruptions and requires each one to be rejected.
"""
import copy
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
DATA = PKG.parents[1] / "cache" / "datasets" / "hf-cmpatino-utility_driven_prediction-fe7136c"

ALPHA = 0.1
ENTROPY = 20261209
N_UNITS = 200
N_BOOT = 2000
TENTHS = list(range(11))
SCALES = [0.5, 0.75, 1.5, 2.0]
LAMBDAS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.1, 1.0, 10.0]
EDGE_LAMBDAS = (0.0, 10.0)
DISCRETE = {"s123": (1.0, 2.0, 3.0), "s139": (1.0, 3.0, 9.0), "s1_10_100": (1.0, 10.0, 100.0)}
SPREADS = ["s123", "s139", "s1_10_100", "lognormal"]
TIE_FRACTION = 0.02
N_FAMILIES = 3 * len(SPREADS)
BAND_LEVEL = 1 - 0.05 / N_FAMILIES
# Own resampling stream (seed 7, not the producer's 0): intervals agree within 20% of the half-width, about four
# times the error at 2,000 draws; the sup-t critical value (a 0.996 quantile) within 10%.
CI_REL_TOL = 0.20
CRIT_REL_TOL = 0.10
EXACT_TOL = 1e-9
BOOT_SEED = 7
SENSITIVE = []  # filled by the clean validation; reported in the record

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
SEALS = ("results/freeze.json", "results/freeze-amendment-1.json")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def n_blocks(name):
    return 20 if name == "CIFAR100" else 10


def block_of_label(name, k):
    labels = np.arange(k)
    return labels // 5 if name == "CIFAR100" else labels // (k // 10 + 1)


def split_sizes(n, n_cal):
    n_val = (n - n_cal) // 2
    return n_cal, n_val, n - n_cal - n_val


def arm_keys():
    keys = ["base", "thr"]
    for t in TENTHS:
        keys += [f"ratio_t{t}", f"penalized_t{t}"]
    for s in SCALES:
        keys += [f"ratio_scale{s}", f"penalized_scale{s}"]
    return keys


ARM_KEYS = arm_keys()


# ---------------------------------------------------------------- draws (AMENDMENT-1.md, Evaluation cohort)
def unit_draws(d_index, unit, n, nb):
    rng = np.random.default_rng(np.random.SeedSequence(entropy=ENTROPY, spawn_key=(d_index, unit)))
    perm = rng.permutation(n)
    idx_true = rng.integers(0, 3, size=nb)
    order = rng.permutation(nb)
    idx_redraw = rng.integers(0, 3, size=nb)
    child = np.random.default_rng(np.random.SeedSequence(entropy=ENTROPY, spawn_key=(d_index, unit, 1)))
    ln_true = np.exp(child.standard_normal(nb))
    ln_redraw = np.exp(child.standard_normal(nb))
    return perm, idx_true, order, idx_redraw, ln_true, ln_redraw


def spread_costs(spread, idx_true, idx_redraw, ln_true, ln_redraw):
    if spread == "lognormal":
        return ln_true.copy(), ln_redraw.copy()
    v = np.array(DISCRETE[spread])
    return v[idx_true], v[idx_redraw]


def assumed_blocks(true_b, redraw_b, order, t):
    m = (t * len(true_b)) // 10
    c = true_b.copy()
    c[order[:m]] = redraw_b[order[:m]]
    return c


# ---------------------------------------------------------------- set constructions (paper and PROTOCOL.md Methods)
class Fold:
    """Softmax rows of one fold sorted by decreasing p-hat, with cumulative sums for prefix sets."""

    def __init__(self, p, y):
        self.p, self.y = p, y
        self.order = np.argsort(p, axis=1)[:, ::-1]
        self.cp = np.take_along_axis(p, self.order, axis=1).cumsum(axis=1)
        self.pos = np.argmax(self.order == y[:, None], axis=1)
        self.rows = np.arange(len(y))
        self.p_true = p[self.rows, y]

    def cumcost(self, label_cost):
        return label_cost[self.order].cumsum(axis=1)


def prefix_value(cum, length):
    """cum[row, length - 1], 0 where the prefix is empty."""
    out = np.zeros(cum.shape[0])
    nz = length > 0
    out[nz] = cum[np.flatnonzero(nz), length[nz] - 1]
    return out


def cumulative_threshold(cal, cc_cal, lam):
    n = len(cal.y)
    score = cal.cp[cal.rows, cal.pos] + lam * cc_cal[cal.rows, cal.pos]
    return np.quantile(score, math.ceil((n + 1) * (1 - ALPHA)) / n, method="higher")


def prefix_length(fold, cc, lam, q):
    # cp and cc are non-decreasing along each row (positive costs, lam >= 0), so the kept labels form a prefix
    return ((fold.cp + lam * cc) <= q).sum(axis=1)


def eval_prefix(fold, length, cc_true):
    return {"true_cost": float(prefix_value(cc_true, length).mean()),
            "size": float(length.mean()),
            "coverage": float((fold.pos < length).mean())}


def ratio_eval(cal, test, label_cost_hat, label_cost_true):
    n = len(cal.y)
    q = np.quantile(cal.p_true / label_cost_hat[cal.y], math.ceil((n + 1) * ALPHA) / n, method="higher")
    sets = (test.p / label_cost_hat[None, :]) >= q
    return {"true_cost": float((sets * label_cost_true[None, :]).sum(axis=1).mean()),
            "size": float(sets.sum(axis=1).mean()),
            "coverage": float(sets[test.rows, test.y].mean())}


def penalized_eval(cal, val, test, label_cost_hat, cc_true_test):
    cc_cal, cc_val = cal.cumcost(label_cost_hat), val.cumcost(label_cost_hat)
    val_cost = []
    for lam in LAMBDAS:
        q = cumulative_threshold(cal, cc_cal, lam)
        val_cost.append(prefix_value(cc_val, prefix_length(val, cc_val, lam, q)).mean())
    lam = LAMBDAS[int(np.argmin(val_cost))]  # first value on ties
    q = cumulative_threshold(cal, cc_cal, lam)
    out = eval_prefix(test, prefix_length(test, test.cumcost(label_cost_hat), lam, q), cc_true_test)
    out["lambda"] = lam
    return out


def rebuild_unit(name, softmax, labels, unit):
    spec = DATASETS[name]
    n, k = softmax.shape
    nb = n_blocks(name)
    blk = block_of_label(name, k)
    perm, idx_true, order, idx_redraw, ln_true, ln_redraw = unit_draws(spec["index"], unit, n, nb)
    sizes = split_sizes(n, spec["n_cal"])
    split = np.repeat([0, 1, 2], sizes)[perm]
    cal_i, val_i, test_i = (np.flatnonzero(split == s) for s in (0, 1, 2))
    split_ok = (len(cal_i), len(val_i), len(test_i)) == sizes and len(np.unique(np.concatenate([cal_i, val_i, test_i]))) == n
    cal, val, test = Fold(softmax[cal_i], labels[cal_i]), Fold(softmax[val_i], labels[val_i]), Fold(softmax[test_i], labels[test_i])
    ones = np.ones(k)
    zeros_cc = np.zeros_like(cal.cp)
    q_base = cumulative_threshold(cal, zeros_cc, 0.0)
    base_len = prefix_length(test, np.zeros_like(test.cp), 0.0, q_base)
    out = {"unit": unit, "split_ok": bool(split_ok), "arms": {}}
    for sp in SPREADS:
        true_b, redraw_b = spread_costs(sp, idx_true, idx_redraw, ln_true, ln_redraw)
        c_true = true_b[blk]
        cc_true = test.cumcost(c_true)
        arm = {"true_block_costs": true_b.tolist(), "base": eval_prefix(test, base_len, cc_true),
               "thr": ratio_eval(cal, test, ones, c_true)}
        for t in TENTHS:
            hat_b = assumed_blocks(true_b, redraw_b, order, t)
            changed = int((hat_b != true_b).sum())
            c_hat = hat_b[blk]
            r = ratio_eval(cal, test, c_hat, c_true)
            r["blocks_changed"] = changed
            pen = penalized_eval(cal, val, test, c_hat, cc_true)
            pen["blocks_changed"] = changed
            arm[f"ratio_t{t}"], arm[f"penalized_t{t}"] = r, pen
        for s in SCALES:
            c_hat = s * c_true
            arm[f"ratio_scale{s}"] = ratio_eval(cal, test, c_hat, c_true)
            arm[f"penalized_scale{s}"] = penalized_eval(cal, val, test, c_hat, cc_true)
        out["arms"][sp] = arm
    return out


# ---------------------------------------------------------------- checks
class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})

    @property
    def passed(self):
        return all(c["ok"] for c in self.items)


def close(a, b, tol=EXACT_TOL):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def ci_close(mine, reported, tol=CI_REL_TOL):
    if mine is None or reported is None:
        return mine is None and reported is None
    half = max((reported[1] - reported[0]) / 2, 1e-12)
    return all(abs(m - r) <= tol * half + 1e-12 for m, r in zip(mine, reported))


def compare_units(name, file_units, rebuilt, limit=8):
    """Leaf-by-leaf comparison of the unit file with the rebuilt units."""
    mism, n_leaves = [], 0
    for uid, fresh in enumerate(rebuilt):
        if uid >= len(file_units):
            mism.append(f"unit {uid} missing")
            continue
        got = file_units[uid]
        if got.get("unit") != uid:
            mism.append(f"position {uid} holds unit {got.get('unit')}")
        for sp in SPREADS:
            g_arm = got.get("arms", {}).get(sp)
            if g_arm is None:
                mism.append(f"unit {uid} {sp} missing")
                continue
            f_arm = fresh["arms"][sp]
            n_leaves += len(f_arm["true_block_costs"])
            if not all(close(a, b) for a, b in zip(f_arm["true_block_costs"], g_arm.get("true_block_costs", []))) \
                    or len(g_arm.get("true_block_costs", [])) != len(f_arm["true_block_costs"]):
                mism.append(f"unit {uid} {sp} true_block_costs")
            for key in ARM_KEYS:
                for f, v in f_arm[key].items():
                    n_leaves += 1
                    g = g_arm.get(key, {}).get(f)
                    if g is None or not close(v, g):
                        mism.append(f"unit {uid} {sp} {key}.{f}: {v} vs {g}")
    return mism[:limit] + ([f"... {len(mism) - limit} more"] if len(mism) > limit else []), n_leaves, len(mism)


def structural_checks(ck, name, units, n_test):
    nb = n_blocks(name)
    ids = [u.get("unit") for u in units]
    ck.add(f"{name}: unit ids are 0..{N_UNITS - 1} in order, no gaps or repeats", ids == list(range(N_UNITS)),
           f"{len(ids)} units")
    ck.add(f"{name}: every unit has the four spread arms with exactly the 33 registered entries",
           all(sorted(u["arms"]) == sorted(SPREADS) and sorted(u["arms"][sp]) == sorted(ARM_KEYS + ["true_block_costs"])
               for u in units for sp in SPREADS))
    bad = []
    for u in units:
        a = u["arms"]
        idx = None
        for sp in SPREADS:
            arm = a[sp]
            tb = np.array(arm["true_block_costs"], dtype=float)
            if len(tb) != nb:
                bad.append(f"unit {u['unit']} {sp}: {len(tb)} blocks")
            if sp in DISCRETE:
                vals = DISCRETE[sp]
                if not set(tb.tolist()) <= set(vals):
                    bad.append(f"unit {u['unit']} {sp}: cost outside {vals}")
                this_idx = [vals.index(x) if x in vals else -1 for x in tb.tolist()]
                if idx is None:
                    idx = this_idx
                elif this_idx != idx:
                    bad.append(f"unit {u['unit']} {sp}: block cost index differs from s123")
            elif not (tb > 0).all():
                bad.append(f"unit {u['unit']} lognormal: non-positive cost")
            # Base and THR do not read costs, so their size and coverage agree across spreads
            for m in ("base", "thr"):
                for f in ("size", "coverage"):
                    if not close(arm[m][f], a["s123"][m][f]):
                        bad.append(f"unit {u['unit']} {sp} {m}.{f} differs from s123")
            for t in TENTHS:
                ch = arm[f"ratio_t{t}"]["blocks_changed"]
                cap = (t * nb) // 10
                if ch != arm[f"penalized_t{t}"]["blocks_changed"] or ch > cap or (t == 0 and ch != 0):
                    bad.append(f"unit {u['unit']} {sp} t{t}: blocks_changed {ch} (cap {cap})")
                if sp == "lognormal" and ch != cap:
                    bad.append(f"unit {u['unit']} lognormal t{t}: continuous re-draw left a block unchanged")
            for key in ARM_KEYS:
                r = arm[key]
                if not (0 <= r["coverage"] <= 1 and tb.min() * r["size"] - 1e-9 <= r["true_cost"] <= tb.max() * r["size"] + 1e-9):
                    bad.append(f"unit {u['unit']} {sp} {key}: bounds")
                for f in ("size", "coverage") + (("true_cost",) if sp in DISCRETE else ()):
                    x = r[f] * n_test
                    if abs(x - round(x)) > 1e-6:
                        bad.append(f"unit {u['unit']} {sp} {key}.{f} x n_test not an integer")
                if key.startswith("penalized") and r.get("lambda") not in LAMBDAS:
                    bad.append(f"unit {u['unit']} {sp} {key}: lambda {r.get('lambda')} not in grid")
            for s in SCALES:
                for f in ("true_cost", "size", "coverage"):
                    if arm[f"ratio_scale{s}"][f] != arm["ratio_t0"][f]:
                        bad.append(f"unit {u['unit']} {sp} ratio_scale{s}.{f} differs from exact-cost Ratio")
    ck.add(f"{name}: structure and identities (block counts, discrete costs from one shared index per block, Base and "
           f"THR size and coverage equal across spreads, blocks_changed 0 at t 0, at most (t x B) // 10, equal for Ratio "
           f"and Penalized, all re-drawn blocks changed under lognormal, cost bounds, size and coverage x n_test = "
           f"{n_test} integers, lambda in grid, Ratio unchanged under uniform scaling)", not bad, "; ".join(bad[:6]))


# ---------------------------------------------------------------- summary recomputation
def series(units, sp, key, field="true_cost"):
    return np.array([u["arms"][sp][key][field] for u in units], dtype=float)


def pct_ci(vals):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def break_even(curve):
    """First level where the mean Delta curve reaches zero from below, linear between levels, as rho."""
    curve = np.asarray(curve)
    for t in range(1, len(curve)):
        if curve[t - 1] < 0 <= curve[t]:
            return (t - 1 + (-curve[t - 1]) / (curve[t] - curve[t - 1])) / 10
    return None


def break_even_batch(curves):
    """break_even for every row of curves (n_boot x levels); NaN where no crossing exists."""
    out = np.full(curves.shape[0], np.nan)
    neg = curves[:, :-1] < 0
    up = curves[:, 1:] >= 0
    hit = neg & up
    has = hit.any(axis=1)
    first = np.argmax(hit, axis=1)
    r = np.flatnonzero(has)
    t0 = first[r]
    a, b = curves[r, t0], curves[r, t0 + 1]
    out[r] = (t0 + (-a) / (b - a)) / 10
    return out


def recompute_arm(units, sp, idx):
    base, thr = series(units, sp, "base"), series(units, sp, "thr")
    oracle = series(units, sp, "ratio_t0")
    gap = base - oracle
    res = {"n_units": len(units), "mean_base": float(base.mean()), "mean_thr": float(thr.mean()),
           "mean_oracle": float(oracle.mean()), "tie_margin": TIE_FRACTION * float(base.mean())}
    margin = res["tie_margin"]
    gb = gap[idx].mean(axis=1)
    res["share_thr"] = {"estimate": float((base - thr).mean() / gap.mean()),
                        "ci95": pct_ci((base - thr)[idx].mean(axis=1) / gb)}
    levels, d_hat, d_boot = {}, [], []
    for t in TENTHS:
        r = series(units, sp, f"ratio_t{t}")
        d = r - thr
        db = d[idx].mean(axis=1)
        d_hat.append(d.mean())
        d_boot.append(db)
        cov_d = series(units, sp, f"ratio_t{t}", "coverage") - series(units, sp, "thr", "coverage")
        ci = pct_ci(db)
        pen = series(units, sp, f"penalized_t{t}")
        pd = pen - thr
        lam = [u["arms"][sp][f"penalized_t{t}"]["lambda"] for u in units]
        counts = {str(float(l)): int(sum(1 for x in lam if x == l)) for l in LAMBDAS}
        levels[str(t)] = {
            "rho": t / 10,
            "mean_blocks_changed": float(np.mean([u["arms"][sp][f"ratio_t{t}"]["blocks_changed"] for u in units])),
            "ratio": {"mean_true_cost": float(r.mean()), "delta_vs_thr": float(d.mean()),
                      "delta_pct_of_thr": float(100 * d.mean() / thr.mean()), "delta_ci95": ci,
                      "inside_tie_margin": bool(abs(d.mean()) < margin and -margin < ci[0] and ci[1] < margin),
                      "share": float((base - r).mean() / gap.mean()),
                      "share_ci95": pct_ci((base - r)[idx].mean(axis=1) / gb),
                      "units_ratio_cheaper": int((d < 0).sum()), "units_thr_cheaper": int((d > 0).sum()),
                      "coverage_diff_vs_thr": float(cov_d.mean()), "coverage_diff_ci95": pct_ci(cov_d[idx].mean(axis=1)),
                      "mean_coverage": float(series(units, sp, f"ratio_t{t}", "coverage").mean())},
            "penalized": {"mean_true_cost": float(pen.mean()), "delta_vs_thr": float(pd.mean()),
                          "delta_pct_of_thr": float(100 * pd.mean() / thr.mean()),
                          "delta_ci95": pct_ci(pd[idx].mean(axis=1)), "lambda_counts": counts,
                          "picks_at_grid_edge": int(sum(counts[str(e)] for e in EDGE_LAMBDAS)),
                          "mean_coverage": float(series(units, sp, f"penalized_t{t}", "coverage").mean())}}
    d_hat = np.array(d_hat)
    d_boot = np.stack(d_boot, axis=1)  # n_boot x levels
    se = d_boot.std(axis=0, ddof=1)
    tmax = np.max(np.abs(d_boot - d_hat[None, :]) / se[None, :], axis=1)
    crit = float(np.quantile(tmax, BAND_LEVEL))
    for t in TENTHS:
        levels[str(t)]["ratio"]["delta_band"] = [float(d_hat[t] - crit * se[t]), float(d_hat[t] + crit * se[t])]
    res["band_critical_value"] = crit
    res["band_level"] = BAND_LEVEL
    res["break_even_tenths"] = break_even(d_hat)
    be = break_even_batch(d_boot)
    found = ~np.isnan(be)
    res["break_even_ci95"] = pct_ci(be[found]) if found.any() else None
    res["break_even_resamples_found"] = int(found.sum())
    res["crossover_band"] = next((t / 10 for t in TENTHS if levels[str(t)]["ratio"]["delta_band"][0] > 0), None)
    res["crossover_pointwise"] = next((t / 10 for t in TENTHS if levels[str(t)]["ratio"]["delta_ci95"][0] > 0), None)
    res["levels"] = levels
    exact_pen = series(units, sp, "penalized_t0")
    scales = {}
    for s in SCALES:
        rs = np.array([[u["arms"][sp][f"ratio_scale{s}"][f] for f in ("true_cost", "size", "coverage")] for u in units])
        r0 = np.array([[u["arms"][sp]["ratio_t0"][f] for f in ("true_cost", "size", "coverage")] for u in units])
        ps = series(units, sp, f"penalized_scale{s}")
        lam = [u["arms"][sp][f"penalized_scale{s}"]["lambda"] for u in units]
        scales[str(s)] = {"ratio_max_abs_diff_vs_exact": float(np.abs(rs - r0).max()),
                          "ratio_units_differing_from_exact": int((np.abs(rs - r0).max(axis=1) > 0).sum()),
                          "penalized_delta_vs_thr": float((ps - thr).mean()),
                          "penalized_delta_ci95": pct_ci((ps - thr)[idx].mean(axis=1)),
                          "penalized_minus_exact_penalized": float((ps - exact_pen).mean()),
                          "penalized_minus_exact_penalized_ci95": pct_ci((ps - exact_pen)[idx].mean(axis=1)),
                          "lambda_counts": {str(float(l)): int(sum(1 for x in lam if x == l)) for l in LAMBDAS}}
    res["scales"] = scales
    return res


def recompute_contrasts(units, idx):
    def parts(sp):
        base, thr, oracle = series(units, sp, "base"), series(units, sp, "thr"), series(units, sp, "ratio_t0")
        r10 = series(units, sp, "ratio_t10")
        share = (base - thr).mean() / (base - oracle).mean()
        share_b = (base - thr)[idx].mean(axis=1) / (base - oracle)[idx].mean(axis=1)
        pct = 100 * (r10 - thr).mean() / thr.mean()
        pct_b = 100 * (r10 - thr)[idx].mean(axis=1) / thr[idx].mean(axis=1)
        return share, share_b, pct, pct_b

    ref = parts("s123")
    out = {}
    for sp in SPREADS[1:]:
        p = parts(sp)
        out[sp] = {"share_thr": {"estimate": float(p[0] - ref[0]), "ci95": pct_ci(p[1] - ref[1])},
                   "delta_pct_t10": {"estimate": float(p[2] - ref[2]), "ci95": pct_ci(p[3] - ref[3])}}
    return out


def compare_tree(mine, rep, path, bad_exact, bad_ci, ci_keys):
    """Walk the recomputed tree; exact leaves within EXACT_TOL, interval leaves within the resampling tolerance."""
    if isinstance(mine, dict):
        if not isinstance(rep, dict):
            bad_exact.append(f"{path}: missing")
            return
        for k, v in mine.items():
            if k not in rep:
                bad_exact.append(f"{path}.{k}: missing in summary")
                continue
            compare_tree(v, rep[k], f"{path}.{k}", bad_exact, bad_ci, ci_keys)
        return
    key = path.rsplit(".", 1)[-1]
    if key in ci_keys:
        tol = CRIT_REL_TOL if key == "band_critical_value" else CI_REL_TOL
        if key == "band_critical_value":
            ok = abs(mine - rep) <= tol * abs(rep)
        elif key == "break_even_resamples_found":
            ok = abs(mine - rep) <= max(20, 0.02 * N_BOOT)
        elif key == "delta_band":
            ok = ci_close(mine, rep)
        else:
            ok = ci_close(mine, rep, tol)
        if not ok:
            bad_ci.append(f"{path}: {mine} vs {rep}")
        return
    if isinstance(mine, bool) or mine is None or isinstance(mine, int):
        if mine != rep:
            bad_exact.append(f"{path}: {mine} vs {rep}")
        return
    if isinstance(mine, list):
        if not isinstance(rep, list) or len(rep) != len(mine) or not all(close(a, b) for a, b in zip(mine, rep)):
            bad_exact.append(f"{path}: {mine} vs {rep}")
        return
    if not close(mine, rep):
        bad_exact.append(f"{path}: {mine} vs {rep}")


CI_KEYS = {"ci95", "delta_ci95", "share_ci95", "coverage_diff_ci95", "delta_band", "band_critical_value",
           "break_even_ci95", "break_even_resamples_found", "penalized_delta_ci95",
           "penalized_minus_exact_penalized_ci95"}


def check_summary(ck, name, units, summ, idx):
    recs = {}
    for sp in SPREADS:
        mine = recompute_arm(units, sp, idx)
        recs[sp] = mine
        rep = summ.get("arms", {}).get(sp)
        if rep is None:
            ck.add(f"{name} {sp}: arm present in summary", False)
            continue
        # crossover and the tie verdict depend on resampled bounds; compare them after the bound check below
        soft = {"crossover_band": mine.pop("crossover_band"), "crossover_pointwise": mine.pop("crossover_pointwise")}
        tie = {t: mine["levels"][t]["ratio"].pop("inside_tie_margin") for t in mine["levels"]}
        bad_exact, bad_ci = [], []
        compare_tree(mine, rep, f"{sp}", bad_exact, bad_ci, CI_KEYS)
        ck.add(f"{name} {sp}: every point value, count and lambda tally in summary.json equals the recomputation "
               f"from the unit files", not bad_exact, "; ".join(bad_exact[:5]))
        ck.add(f"{name} {sp}: every interval and band agrees within {CI_REL_TOL:.0%} of its half-width (critical "
               f"value within {CRIT_REL_TOL:.0%}) under an independent resampling stream", not bad_ci, "; ".join(bad_ci[:5]))
        # The verdicts follow from the reported bounds by definition; recompute them from the reported bounds.
        verdict_bad = []
        margin = rep["tie_margin"]
        for t in TENTHS:
            r = rep["levels"][str(t)]["ratio"]
            exp = abs(r["delta_vs_thr"]) < margin and -margin < r["delta_ci95"][0] and r["delta_ci95"][1] < margin
            if r["inside_tie_margin"] != exp:
                verdict_bad.append(f"t{t} tie")
        cb = next((t / 10 for t in TENTHS if rep["levels"][str(t)]["ratio"]["delta_band"][0] > 0), None)
        cp = next((t / 10 for t in TENTHS if rep["levels"][str(t)]["ratio"]["delta_ci95"][0] > 0), None)
        if cb != rep.get("crossover_band"):
            verdict_bad.append(f"crossover_band {rep.get('crossover_band')} vs {cb} from reported bands")
        if cp != rep.get("crossover_pointwise"):
            verdict_bad.append(f"crossover_pointwise {rep.get('crossover_pointwise')} vs {cp} from reported intervals")
        ck.add(f"{name} {sp}: tie verdicts and crossovers follow from the reported bounds", not verdict_bad,
               "; ".join(verdict_bad))
        # Own-stream verdicts may differ only where the deciding reported bound is within CI_REL_TOL of the
        # half-width from the threshold; those cells are listed as resampling-sensitive, any other difference fails.
        sensitive, hard = [], []
        for t in TENTHS:
            r = rep["levels"][str(t)]["ratio"]
            if tie[str(t)] != r["inside_tie_margin"]:
                half = (r["delta_ci95"][1] - r["delta_ci95"][0]) / 2
                near = min(abs(r["delta_ci95"][0] + margin), abs(r["delta_ci95"][1] - margin)) <= CI_REL_TOL * half
                (sensitive if near else hard).append(f"t{t} tie verdict")
        for key, bound in (("crossover_band", "delta_band"), ("crossover_pointwise", "delta_ci95")):
            a, b = soft[key], rep.get(key)
            if a == b:
                continue
            if a is not None and b is not None:  # levels where the two crossovers disagree
                levels_between = [t for t in TENTHS if min(a, b) - 1e-9 <= t / 10 < max(a, b) - 1e-9]
            else:
                levels_between = [t for t in TENTHS if t / 10 >= (a if a is not None else b) - 1e-9]
            near = all(abs(rep["levels"][str(t)]["ratio"][bound][0]) <= CI_REL_TOL * (
                rep["levels"][str(t)]["ratio"][bound][1] - rep["levels"][str(t)]["ratio"][bound][0]) / 2
                for t in levels_between) and levels_between
            entry = (f"{key}: reported {b}, own stream {a}; lower bound at t "
                     + ", ".join(f"{t}: {rep['levels'][str(t)]['ratio'][bound][0]:+.4f}" for t in levels_between))
            (sensitive if near else hard).append(entry)
        ck.add(f"{name} {sp}: tie verdicts and crossovers under this validator's own resampling agree, except "
               f"where the deciding bound is within resampling error of zero or of the margin", not hard,
               "; ".join(hard + [f"resampling-sensitive: {x}" for x in sensitive]) or "all agree")
        if sensitive:
            SENSITIVE.append({"dataset": name, "spread": sp, "cells": sensitive})
        recs[sp].update(soft)
    mine_c = recompute_contrasts(units, idx)
    bad_exact, bad_ci = [], []
    compare_tree(mine_c, summ.get("minus_s123", {}), "minus_s123", bad_exact, bad_ci, CI_KEYS)
    ck.add(f"{name}: spread minus s123 contrasts (S_THR and rho 1 Delta percent of THR), point values exact",
           not bad_exact, "; ".join(bad_exact[:5]))
    ck.add(f"{name}: spread minus s123 contrast intervals within {CI_REL_TOL:.0%} of half-width", not bad_ci,
           "; ".join(bad_ci[:5]))
    return recs, mine_c


def consistency_with_extension(ck, name, units, ext_units):
    pairs = [("base", "base"), ("thr", "thr"), ("ratio_t0", "ratio_rho0.0"), ("ratio_t5", "ratio_rho0.5"),
             ("ratio_t10", "ratio_rho1.0")]
    worst, bad = 0.0, []
    for u, e in zip(units, ext_units):
        if u["unit"] != e["unit"] or u["arms"]["s123"]["true_block_costs"] != e["true_block_costs"]:
            bad.append(f"unit {u['unit']}: draws differ")
        for a, b in pairs:
            for f in ("true_cost", "size", "coverage"):
                worst = max(worst, abs(u["arms"]["s123"][a][f] - e["methods"][b][f]))
    ck.add(f"{name}: s123 arm equals the sealed extension-1 run (Base, THR, Ratio at rho 0, 0.5, 1; 200 units)",
           not bad and worst <= 1e-12 and len(units) == len(ext_units) == N_UNITS, f"max abs diff {worst}; {bad[:3]}")


# ---------------------------------------------------------------- driver
def hash_checks(ck, arrays_bytes_sha, sealed_hashes):
    bad = [k for k, v in RELEASED_SHA256.items() if arrays_bytes_sha.get(k) != v]
    ck.add("released softmax and label arrays match the sha256 table in FEASIBILITY.md", not bad, f"mismatched: {bad}")
    for seal, files in sealed_hashes.items():
        bad = [f for f, (want, got) in files.items() if want != got]
        ck.add(f"{seal}: every sealed file's sha256 recomputed here matches the seal", not bad,
               f"{len(files)} files; changed: {bad}")


def validate(units_by_ds, summary, rebuilt, ext_units, arrays_sha, sealed_hashes, n_tests):
    ck = Checks()
    hash_checks(ck, arrays_sha, sealed_hashes)
    ck.add("summary: registered constants (200 units, tenths 0..10, four spreads, sigma 1, scales, lambda grid, "
           "alpha 0.1, entropy, 2,000 resamples, band level 1 - 0.05/12)",
           summary.get("n_units") == N_UNITS and summary.get("tenths") == TENTHS and summary.get("spreads") == SPREADS
           and summary.get("lognormal_sigma") == 1.0 and summary.get("scales") == SCALES
           and summary.get("lambdas") == LAMBDAS and summary.get("alpha") == ALPHA
           and summary.get("entropy") == ENTROPY and summary.get("n_boot") == N_BOOT
           and close(summary.get("band_level", 0), BAND_LEVEL, 1e-12))
    ck.add("summary: exactly the three registered datasets",
           sorted(summary.get("datasets", {})) == sorted(DATASETS) and sorted(units_by_ds) == sorted(DATASETS))
    recs, n_leaves = {}, 0
    for name in DATASETS:
        units = units_by_ds.get(name)
        summ = summary.get("datasets", {}).get(name)
        if units is None or summ is None:
            ck.add(f"{name}: present", False)
            continue
        try:
            structural_checks(ck, name, units, n_tests[name])
            ck.add(f"{name}: rebuilt splits are disjoint, cover all rows and have the protocol's sizes",
                   all(r["split_ok"] for r in rebuilt[name]))
            mism, nl, nm = compare_units(name, units, rebuilt[name])
            n_leaves += nl
            ck.add(f"{name}: every unit rebuilt from the released softmax outputs (all spreads, levels, scales, "
                   f"methods, lambda picks, blocks_changed) matches the unit file", not mism,
                   f"{nl} leaves compared, {nm} mismatched; " + "; ".join(mism))
            consistency_with_extension(ck, name, units, ext_units[name])
            idx = np.random.default_rng(BOOT_SEED + DATASETS[name]["index"]).integers(0, len(units), size=(N_BOOT, len(units)))
            recs[name] = check_summary(ck, name, units, summ, idx)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            ck.add(f"{name}: unit or summary records have the registered structure", False, repr(exc))
    hyp = {}
    for name, (arms, contrast) in recs.items():
        sh = summary["datasets"][name]["minus_s123"]["s1_10_100"]
        hyp[name] = {"A_H1_share_thr_s1_10_100_minus_s123": contrast["s1_10_100"]["share_thr"],
                     "A_H1_met_reported_interval": sh["share_thr"]["ci95"][1] < 0,
                     "A_H1_met_own_interval": contrast["s1_10_100"]["share_thr"]["ci95"][1] < 0,
                     "A_H2_delta_pct_t10_s1_10_100_minus_s123": contrast["s1_10_100"]["delta_pct_t10"],
                     "A_H2_met": contrast["s1_10_100"]["delta_pct_t10"]["estimate"] > 0}
    return ck, recs, hyp, n_leaves


def load_units(run_dir, names, key="units"):
    out = {}
    for name in names:
        with open(run_dir / f"{name}-units.jsonl") as f:
            out[name] = [json.loads(line) for line in f if line.strip()]
    return out


def sealed_file_hashes(pkg, override=None):
    override = override or {}
    out = {}
    for seal in SEALS:
        files = json.loads((pkg / seal).read_text())["files"]
        out[seal] = {f: (h, sha256_bytes(override[f]) if f in override else sha256(pkg / f)) for f, h in files.items()}
    return out


def corruptions(units, summary, rebuilt, arrays, n_tests):
    """Each case returns (units, summary, rebuilt, arrays_sha_override, sealed_override); every one must be rejected."""
    cases = []

    def c(fn, title):
        cases.append((title, fn))

    def reorder_lines(u, s, r):
        u = copy.deepcopy(u)
        u["Fitzpatrick"][10], u["Fitzpatrick"][11] = u["Fitzpatrick"][11], u["Fitzpatrick"][10]
        return u, s, r, None, None
    c(reorder_lines, "reorder: swap two unit lines in Fitzpatrick")

    def reorder_payload(u, s, r):
        u = copy.deepcopy(u)
        a, b = u["CIFAR100"][37], u["CIFAR100"][142]
        a["arms"], b["arms"] = b["arms"], a["arms"]
        return u, s, r, None, None
    c(reorder_payload, "reorder: CIFAR-100 units 37 and 142 exchange their results, ids kept in place")

    def score_unit(u, s, r):
        u = copy.deepcopy(u)
        u["FitzpatrickClean"][88]["arms"]["s139"]["ratio_t5"]["true_cost"] += 1.0 / n_tests["FitzpatrickClean"]
        return u, s, r, None, None
    c(score_unit, "score change: one Fitzpatrick Clean unit's s139 Ratio t5 cost raised by one unit on one test point")

    def score_summary(u, s, r):
        s = copy.deepcopy(s)
        x = s["datasets"]["CIFAR100"]["arms"]["s1_10_100"]["levels"]["10"]["ratio"]
        x["delta_vs_thr"] = -x["delta_vs_thr"]
        return u, s, r, None, None
    c(score_summary, "score change (flipped sign): CIFAR-100 s1_10_100 Delta at t 10 negated in summary.json")

    def drop_unit(u, s, r):
        u = copy.deepcopy(u)
        del u["Fitzpatrick"][120]
        return u, s, r, None, None
    c(drop_unit, "membership change (dropped unit): one Fitzpatrick unit removed")

    def dup_unit(u, s, r):
        u = copy.deepcopy(u)
        repl = copy.deepcopy(u["FitzpatrickClean"][5])
        repl["unit"] = 6
        u["FitzpatrickClean"][6] = repl
        return u, s, r, None, None
    c(dup_unit, "membership change: Fitzpatrick Clean unit 6 replaced by a copy of unit 5")

    def set_member(u, s, r):
        u = copy.deepcopy(u)
        x = u["Fitzpatrick"][63]["arms"]["s1_10_100"]["penalized_t3"]
        x["size"] += 1.0 / n_tests["Fitzpatrick"]
        x["true_cost"] += 10.0 / n_tests["Fitzpatrick"]
        return u, s, r, None, None
    c(set_member, "membership change: one label (cost 10) added to one test point's Penalized set in a Fitzpatrick unit")

    def label_flip(u, s, r):
        sm, lb = arrays["FitzpatrickClean"]
        lb2 = lb.copy()
        fresh = rebuild_unit("FitzpatrickClean", sm, lb, 0)
        # flip the label of a test row of unit 0 whose THR set covers it, so coverage must move
        perm = unit_draws(0, 0, len(lb), 10)[0]
        split = np.repeat([0, 1, 2], split_sizes(len(lb), 3000))[perm]
        row = int(np.flatnonzero(split == 2)[0])
        lb2[row] = (lb2[row] + 1) % sm.shape[1]
        r = dict(r)
        r["FitzpatrickClean"] = [rebuild_unit("FitzpatrickClean", sm, lb2, 0)] + r["FitzpatrickClean"][1:]
        assert fresh["arms"] != r["FitzpatrickClean"][0]["arms"]
        override = {"init_scores_fitzpatrick_clean/labels.npy": sha256_bytes(lb2.tobytes())}
        return u, s, r, override, None
    c(label_flip, "label flip: one test label of Fitzpatrick Clean flipped in the released labels before rebuilding unit 0")

    def swap_spreads(u, s, r):
        u = copy.deepcopy(u)
        for unit in u["CIFAR100"]:
            unit["arms"]["s139"], unit["arms"]["s1_10_100"] = unit["arms"]["s1_10_100"], unit["arms"]["s139"]
        return u, s, r, None, None
    c(swap_spreads, "swapped spreads: s139 and s1_10_100 exchanged in every CIFAR-100 unit")

    def swap_spreads_summary(u, s, r):
        s = copy.deepcopy(s)
        a = s["datasets"]["Fitzpatrick"]["arms"]
        a["s139"], a["lognormal"] = a["lognormal"], a["s139"]
        return u, s, r, None, None
    c(swap_spreads_summary, "swapped spreads: s139 and lognormal summaries exchanged for Fitzpatrick")

    def shift_level(u, s, r):
        s = copy.deepcopy(s)
        lv = s["datasets"]["FitzpatrickClean"]["arms"]["s1_10_100"]["levels"]
        old = copy.deepcopy(lv)
        for t in TENTHS[1:]:
            lv[str(t)] = old[str(t - 1)]
        return u, s, r, None, None
    c(shift_level, "shifted level: Fitzpatrick Clean s1_10_100 levels moved up one tenth in summary.json")

    def shift_break_even(u, s, r):
        s = copy.deepcopy(s)
        s["datasets"]["Fitzpatrick"]["arms"]["s123"]["break_even_tenths"] += 0.05
        return u, s, r, None, None
    c(shift_break_even, "score change: Fitzpatrick s123 break-even moved by 0.05 in summary.json")

    def lambda_tally(u, s, r):
        s = copy.deepcopy(s)
        lc = s["datasets"]["Fitzpatrick"]["arms"]["s123"]["levels"]["0"]["penalized"]["lambda_counts"]
        k = max(lc, key=lc.get)
        lc[k] -= 1
        lc["0.003"] += 1
        return u, s, r, None, None
    c(lambda_tally, "count change: one Fitzpatrick lambda pick moved to 0.003 in summary.json")

    def lambda_unit(u, s, r):
        u = copy.deepcopy(u)
        x = u["CIFAR100"][17]["arms"]["lognormal"]["penalized_t7"]
        x["lambda"] = 1.0 if x["lambda"] != 1.0 else 0.1
        return u, s, r, None, None
    c(lambda_unit, "lambda change: one CIFAR-100 unit's recorded lambda pick replaced")

    def band_narrowed(u, s, r):
        s = copy.deepcopy(s)
        b = s["datasets"]["CIFAR100"]["arms"]["s123"]["levels"]["5"]["ratio"]["delta_band"]
        mid = (b[0] + b[1]) / 2
        s["datasets"]["CIFAR100"]["arms"]["s123"]["levels"]["5"]["ratio"]["delta_band"] = [mid - (mid - b[0]) / 2, mid + (b[1] - mid) / 2]
        return u, s, r, None, None
    c(band_narrowed, "interval change: CIFAR-100 s123 t 5 simultaneous band halved in summary.json")

    def sealed_edit(u, s, r):
        text = (PKG / "AMENDMENT-1.md").read_bytes() + b"\n"
        return u, s, r, None, {"AMENDMENT-1.md": text}
    c(sealed_edit, "hash: one byte appended to the sealed AMENDMENT-1.md")
    return cases


WORKERS = 8
_ARRAYS = {}


def _init_worker():
    for name, spec in DATASETS.items():
        _ARRAYS[name] = (np.load(DATA / spec["folder"] / "model_predictions.npy", allow_pickle=False),
                         np.load(DATA / spec["folder"] / "labels.npy", allow_pickle=False))


def _rebuild_job(job):
    name, unit = job
    sm, lb = _ARRAYS[name]
    return rebuild_unit(name, sm, lb, unit)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    run_dir, out = Path(argv[0]), Path(argv[1])
    ext_dir = Path(argv[argv.index("--extension-run") + 1]) if "--extension-run" in argv else PKG / "results/runs/extension-1"
    if out.exists():
        raise FileExistsError(f"{out} exists; records are never overwritten")
    t0 = time.time()
    arrays, arrays_sha = {}, {}
    for name, spec in DATASETS.items():
        for f in ("model_predictions.npy", "labels.npy"):
            arrays_sha[f"{spec['folder']}/{f}"] = sha256(DATA / spec["folder"] / f)
        arrays[name] = (np.load(DATA / spec["folder"] / "model_predictions.npy", allow_pickle=False),
                        np.load(DATA / spec["folder"] / "labels.npy", allow_pickle=False))
    n_tests = {name: split_sizes(len(arrays[name][1]), spec["n_cal"])[2] for name, spec in DATASETS.items()}
    units = load_units(run_dir, DATASETS)
    ext_units = {}
    for name in DATASETS:
        with open(ext_dir / f"{name}-units.jsonl") as f:
            ext_units[name] = [json.loads(line) for line in f if line.strip()]
    summary = json.loads((run_dir / "summary.json").read_text())
    rebuilt = {}
    jobs = [(name, u) for name in DATASETS for u in range(N_UNITS)]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker) as pool:
        done = list(pool.map(_rebuild_job, jobs, chunksize=4))
    for (name, u), res in zip(jobs, done):
        rebuilt.setdefault(name, []).append(res)
    print(f"rebuilt {len(jobs)} units in {time.time() - t0:.0f} s with {WORKERS} worker processes", flush=True)
    sealed = sealed_file_hashes(PKG)
    ck, recs, hyp, n_leaves = validate(units, summary, rebuilt, ext_units, arrays_sha, sealed, n_tests)
    sensitive = list(SENSITIVE)
    clean_ok = {c["name"] for c in ck.items if c["ok"]}
    print(f"clean validation: {sum(c['ok'] for c in ck.items)} of {len(ck.items)} checks", flush=True)

    tests = []
    for title, fn in corruptions(units, summary, rebuilt, arrays, n_tests):
        u2, s2, r2, sha_over, seal_over = fn(units, summary, rebuilt)
        a_sha = {**arrays_sha, **(sha_over or {})}
        sealed2 = sealed_file_hashes(PKG, seal_over) if seal_over else sealed
        ck2, _, _, _ = validate(u2, s2, r2, ext_units, a_sha, sealed2, n_tests)
        # rejected only if a check that passed on the clean files now fails
        failed = [c["name"] for c in ck2.items if not c["ok"] and c["name"] in clean_ok]
        tests.append({"name": title, "rejected": bool(failed), "n_checks_failed": len(failed), "failed_checks": failed[:4]})
        print(f"corruption: {title}: {'rejected' if failed else 'NOT rejected'}", flush=True)

    rel = lambda p: str(Path(p).resolve().relative_to(PKG))
    inputs = {rel(run_dir / f"{n}-units.jsonl"): sha256(run_dir / f"{n}-units.jsonl") for n in DATASETS}
    inputs[rel(run_dir / "summary.json")] = sha256(run_dir / "summary.json")
    for n in DATASETS:
        inputs[rel(ext_dir / f"{n}-units.jsonl")] = sha256(ext_dir / f"{n}-units.jsonl")
    for k, v in arrays_sha.items():
        inputs[f"cache/datasets/hf-cmpatino-utility_driven_prediction-fe7136c/{k}"] = v
    for seal in SEALS:
        inputs[seal] = sha256(PKG / seal)

    recomputed = {}
    for name, (arms, contrast) in recs.items():
        recomputed[name] = {
            sp: {"share_thr": arms[sp]["share_thr"], "mean_thr": arms[sp]["mean_thr"],
                 "delta_t10": arms[sp]["levels"]["10"]["ratio"]["delta_vs_thr"],
                 "delta_pct_t10": arms[sp]["levels"]["10"]["ratio"]["delta_pct_of_thr"],
                 "break_even_rho": arms[sp]["break_even_tenths"], "break_even_ci95": arms[sp]["break_even_ci95"],
                 "crossover_band": arms[sp]["crossover_band"], "crossover_pointwise": arms[sp]["crossover_pointwise"],
                 "band_critical_value": arms[sp]["band_critical_value"]}
            for sp in SPREADS}
        recomputed[name]["minus_s123"] = contrast
    record = {
        "validator": "validate/validate_amendment.py",
        "run": rel(run_dir),
        "protocol": "AMENDMENT-1.md (with PROTOCOL.md Methods)",
        "inputs": inputs,
        "passed": ck.passed and all(t["rejected"] for t in tests),
        "n_checks": len(ck.items),
        "n_checks_ok": sum(c["ok"] for c in ck.items),
        "n_unit_leaves_rebuilt": n_leaves,
        "checks": ck.items,
        "corruption_tests": tests,
        "resampling_sensitive_verdicts": sensitive,
        "recomputed": {"primary_endpoint": {"definition": "A-H1: S_THR under {1,10,100} minus S_THR under {1,2,3}, "
                                            "per dataset, paired percentile interval over 200 units",
                                            **{n: recomputed[n]["minus_s123"]["s1_10_100"]["share_thr"] for n in recomputed}},
                       "hypotheses": hyp, "per_dataset": recomputed},
        "resampling": f"own stream: numpy default_rng({BOOT_SEED} + dataset index), {N_BOOT} resamples of 200 units, "
                      "one index matrix per dataset shared by every arm and level; point values and counts are "
                      "compared to 1e-9 relative, intervals within 20% of their half-width",
        "scope_note": "Every unit of every dataset is rebuilt from the released arrays; the validator reads "
                      "AMENDMENT-1.md, PROTOCOL.md and the raw run files, and imports neither src/udcp nor scripts/.",
        "development_note": "Before this record, two development passes of this script wrote to private/scratch. "
                            "The first failed 3 of 77 checks only because it required this validator's own "
                            "resampling stream to reproduce the pointwise crossover exactly; every point value, "
                            "count and interval check passed. The rule was then changed to accept a difference only "
                            "where the deciding bound lies within resampling error of zero, and those cells are "
                            "listed in resampling_sensitive_verdicts.",
        "seconds": round(time.time() - t0, 1),
    }
    with open(out, "x") as f:
        json.dump(record, f, indent=1)
    print(f"passed={record['passed']} checks {record['n_checks_ok']}/{record['n_checks']} "
          f"corruptions rejected {sum(t['rejected'] for t in tests)}/{len(tests)} in {record['seconds']} s")
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
