"""Cost-misspecification stress test for the separable-loss methods.

Sets are calibrated and built with assumed block costs; their cost is scored with the true block costs.
One unit is a (split, cost-draw) pair with its own seed, so every method and every rho sees the same split,
the same true costs and nested assumed costs.
"""
import numpy as np

from .replay import CALIBRATION_SIZE, block_of_label

ALPHA = 0.1
RHOS = (0.0, 0.25, 0.5, 1.0)
LAMBDAS = (0.001, 0.01, 0.1, 1, 10)
ENTROPY = 20261209
DEV_OFFSET = 10_000


def pair_seed(dataset_index, unit):
    return np.random.SeedSequence(entropy=ENTROPY, spawn_key=(dataset_index, unit))


class Prepared:
    """Per-dataset arrays reused by every pair: sort order, cumulative probability, label positions."""

    def __init__(self, softmax, labels, name):
        self.softmax = softmax
        self.labels = labels
        self.name = name
        self.n, self.k = softmax.shape
        self.block, self.n_blocks = block_of_label(name, self.k)
        self.order = softmax.argsort(1)[:, ::-1]
        self.cum_prob = np.take_along_axis(softmax, self.order, axis=1).cumsum(axis=1)
        self.stop = np.where(self.order == labels[:, None])[1]
        self.inverse = self.order.argsort(axis=1)
        self.true_prob = softmax[np.arange(self.n), labels]
        self.n_cal = CALIBRATION_SIZE[name]


def draw_unit(prep, seed, rhos=RHOS):
    """Split indicator, true block costs and nested assumed block costs, one per rho."""
    rng = np.random.default_rng(seed)
    n_val = (prep.n - prep.n_cal) // 2
    indicator = rng.permutation(np.repeat([0, 1, 2], [prep.n_cal, n_val, prep.n - prep.n_cal - n_val]))
    true_costs = rng.choice(np.array([1, 2, 3]), size=prep.n_blocks)
    redraw_order = rng.permutation(prep.n_blocks)
    redraw_values = rng.choice(np.array([1, 2, 3]), size=prep.n_blocks)
    assumed = {}
    for rho in rhos:
        c = true_costs.copy()
        chosen = redraw_order[: int(round(rho * prep.n_blocks))]
        c[chosen] = redraw_values[chosen]
        assumed[rho] = c
    return indicator, true_costs, assumed


def _conformal_q(cal_scores, level, n_cal):
    return np.quantile(cal_scores, np.ceil((n_cal + 1) * level) / n_cal, method="higher")


def cumulative_sets(prep, label_costs, lambda_, indicator):
    """Penalized Conformal (lambda 0 gives Base): calibrate on fold 0, return sets for folds 1 and 2."""
    cum_cost = label_costs[prep.order].cumsum(axis=1)
    cal = indicator == 0
    rows = np.flatnonzero(cal)
    cal_scores = prep.cum_prob[rows, prep.stop[rows]] + lambda_ * cum_cost[rows, prep.stop[rows]]
    qhat = _conformal_q(cal_scores, 1 - ALPHA, prep.n_cal)
    out = {}
    for fold in (1, 2):
        r = indicator == fold
        inside = (prep.cum_prob[r] + lambda_ * cum_cost[r]) <= qhat
        out[fold] = np.take_along_axis(inside, prep.inverse[r], axis=1)
    return out


def ratio_sets(prep, label_costs, indicator):
    """Separable Penalized Ratio: keep labels with p / cost at or above the conformal alpha quantile."""
    cal = indicator == 0
    cal_scores = prep.true_prob[cal] / label_costs[prep.labels[cal]]
    qhat = _conformal_q(cal_scores, ALPHA, prep.n_cal)
    return {fold: (prep.softmax[indicator == fold] / label_costs) >= qhat for fold in (1, 2)}


def _metrics(sets, labels, true_label_costs):
    return {
        "true_cost": float((sets * true_label_costs).sum(axis=1).mean()),
        "size": float(sets.sum(axis=1).mean()),
        "coverage": float(sets[np.arange(len(labels)), labels].mean()),
    }


def run_unit(prep, seed, rhos=RHOS, lambdas=LAMBDAS):
    indicator, true_costs, assumed = draw_unit(prep, seed, rhos)
    true_label = true_costs[prep.block].astype(float)
    test_labels = prep.labels[indicator == 2]
    out = {"true_block_costs": true_costs.tolist(), "methods": {}}
    base = cumulative_sets(prep, true_label, 0.0, indicator)[2]
    out["methods"]["base"] = _metrics(base, test_labels, true_label)
    thr = ratio_sets(prep, np.ones(prep.k), indicator)[2]
    out["methods"]["thr"] = _metrics(thr, test_labels, true_label)
    for rho in rhos:
        assumed_label = assumed[rho][prep.block].astype(float)
        changed = int((assumed[rho] != true_costs).sum())
        ratio = ratio_sets(prep, assumed_label, indicator)[2]
        m = _metrics(ratio, test_labels, true_label)
        m["blocks_changed"] = changed
        out["methods"][f"ratio_rho{rho}"] = m
        best = None
        for lam in lambdas:
            sets = cumulative_sets(prep, assumed_label, lam, indicator)
            val_assumed = float((sets[1] * assumed_label).sum(axis=1).mean())
            if best is None or val_assumed < best[0]:
                best = (val_assumed, lam, sets[2])
        m = _metrics(best[2], test_labels, true_label)
        m["lambda"] = best[1]
        m["blocks_changed"] = changed
        out["methods"][f"penalized_rho{rho}"] = m
    return out


def retained_share(base, method, oracle):
    """Share of the oracle gain over Base that a method keeps, as a ratio of mean paired differences."""
    base, method, oracle = map(np.asarray, (base, method, oracle))
    return float((base - method).mean() / (base - oracle).mean())


def bootstrap_interval(fn, arrays, n_boot=2000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = fn(*[np.asarray(a)[idx] for a in arrays])
    lo, hi = np.quantile(stats, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
