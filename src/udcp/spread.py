"""Amendment 1: cost-spread sweep crossed with a finer misspecification grid, a uniform-scale bias arm and a
wider lambda grid for Penalized.

The split, the block order and the discrete cost draws come from the sealed generator in the sealed order, so the
{1, 2, 3} arm at 0, 5 and 10 tenths re-drawn equals the sealed rho 0, 0.5 and 1 cells. The three discrete spreads
share one index draw per block (same ranking of blocks, different values). The log-normal arm draws from a child
generator of the same unit.

Penalized sets are prefixes of the label order sorted by p-hat, because both cumulative probability and cumulative
cost are non-decreasing along that order when costs are positive and lambda is at least 0. Set cost and coverage are
therefore read from cumulative sums at the prefix length, which gives the same sets as stress.cumulative_sets.
"""
import numpy as np

from .stress import ALPHA, ENTROPY, _conformal_q

SPREADS = {
    "s123": np.array([1.0, 2.0, 3.0]),
    "s139": np.array([1.0, 3.0, 9.0]),
    "s1_10_100": np.array([1.0, 10.0, 100.0]),
}
LOGNORMAL = "lognormal"
LOGNORMAL_SIGMA = 1.0
SPREAD_NAMES = tuple(SPREADS) + (LOGNORMAL,)
TENTHS = tuple(range(11))
SCALES = (0.5, 0.75, 1.5, 2.0)
LAMBDAS = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 0.1, 1.0, 10.0)


def unit_seed(dataset_index, unit):
    return np.random.SeedSequence(entropy=ENTROPY, spawn_key=(dataset_index, unit))


def lognormal_seed(dataset_index, unit):
    return np.random.SeedSequence(entropy=ENTROPY, spawn_key=(dataset_index, unit, 1))


def blocks_redrawn(tenths, n_blocks):
    return (tenths * n_blocks) // 10


def draw_unit(prep, dataset_index, unit):
    """Split indicator plus, per spread, true block costs and nested assumed costs for every tenth."""
    rng = np.random.default_rng(unit_seed(dataset_index, unit))
    n_val = (prep.n - prep.n_cal) // 2
    indicator = rng.permutation(np.repeat([0, 1, 2], [prep.n_cal, n_val, prep.n - prep.n_cal - n_val]))
    true_index = rng.integers(0, 3, size=prep.n_blocks)
    order = rng.permutation(prep.n_blocks)
    redraw_index = rng.integers(0, 3, size=prep.n_blocks)
    ln = np.random.default_rng(lognormal_seed(dataset_index, unit))
    ln_true = np.exp(LOGNORMAL_SIGMA * ln.standard_normal(prep.n_blocks))
    ln_redraw = np.exp(LOGNORMAL_SIGMA * ln.standard_normal(prep.n_blocks))
    arms = {}
    for name in SPREAD_NAMES:
        if name == LOGNORMAL:
            true, redraw = ln_true, ln_redraw
        else:
            true, redraw = SPREADS[name][true_index], SPREADS[name][redraw_index]
        assumed = {}
        for t in TENTHS:
            c = true.copy()
            chosen = order[: blocks_redrawn(t, prep.n_blocks)]
            c[chosen] = redraw[chosen]
            assumed[t] = c
        arms[name] = (true, assumed)
    return indicator, arms


class Folds:
    def __init__(self, prep, indicator):
        self.rows = {f: np.flatnonzero(indicator == f) for f in (0, 1, 2)}
        self.indicator = indicator
        self.labels = {f: prep.labels[r] for f, r in self.rows.items()}
        self.stop = {f: prep.stop[r] for f, r in self.rows.items()}
        self.cum_prob = {f: prep.cum_prob[r] for f, r in self.rows.items()}


def _prefix_value(cum, size):
    """cum[i, size[i] - 1], or 0 where the set is empty."""
    idx = np.maximum(size - 1, 0)
    return np.where(size > 0, cum[np.arange(len(size)), idx], 0.0)


def _prefix_metrics(size, stop, cum_true):
    return {"true_cost": float(_prefix_value(cum_true, size).mean()), "size": float(size.mean()),
            "coverage": float((stop < size).mean())}


def penalized(prep, folds, assumed_label, cum_true_test, lambdas=LAMBDAS):
    """Penalized Conformal with assumed costs; lambda picked by lowest mean assumed set cost on validation."""
    cum_a = assumed_label[prep.order].cumsum(axis=1)
    cal = folds.rows[0]
    cal_cum_a = cum_a[cal, prep.stop[cal]]
    cal_prob = prep.cum_prob[cal, prep.stop[cal]]
    val_cum_a = cum_a[folds.rows[1]]
    best = None
    for lam in lambdas:
        qhat = _conformal_q(cal_prob + lam * cal_cum_a, 1 - ALPHA, prep.n_cal)
        size = ((folds.cum_prob[1] + lam * val_cum_a) <= qhat).sum(axis=1)
        val_cost = float(_prefix_value(val_cum_a, size).mean())
        if best is None or val_cost < best[0]:
            best = (val_cost, lam, qhat)
    _, lam, qhat = best
    size = ((folds.cum_prob[2] + lam * cum_a[folds.rows[2]]) <= qhat).sum(axis=1)
    m = _prefix_metrics(size, folds.stop[2], cum_true_test)
    m["lambda"] = lam
    return m


def ratio(prep, folds, assumed_label, true_label):
    cal = folds.rows[0]
    qhat = _conformal_q(prep.true_prob[cal] / assumed_label[folds.labels[0]], ALPHA, prep.n_cal)
    sets = (prep.softmax[folds.rows[2]] / assumed_label) >= qhat
    return {"true_cost": float((sets * true_label).sum(axis=1).mean()), "size": float(sets.sum(axis=1).mean()),
            "coverage": float(sets[np.arange(len(folds.labels[2])), folds.labels[2]].mean())}


def run_unit(prep, dataset_index, unit, lambdas=LAMBDAS):
    indicator, arms = draw_unit(prep, dataset_index, unit)
    folds = Folds(prep, indicator)
    test = folds.rows[2]
    base_q = _conformal_q(prep.cum_prob[folds.rows[0], folds.stop[0]], 1 - ALPHA, prep.n_cal)
    base_size = (folds.cum_prob[2] <= base_q).sum(axis=1)
    thr_sets = prep.softmax[test] >= _conformal_q(prep.true_prob[folds.rows[0]], ALPHA, prep.n_cal)
    thr_cov = float(thr_sets[np.arange(len(test)), folds.labels[2]].mean())
    out = {"unit": unit, "arms": {}}
    for name, (true, assumed) in arms.items():
        true_label = true[prep.block]
        cum_true_test = true_label[prep.order[test]].cumsum(axis=1)
        arm = {"true_block_costs": true.tolist(),
               "base": _prefix_metrics(base_size, folds.stop[2], cum_true_test),
               "thr": {"true_cost": float((thr_sets * true_label).sum(axis=1).mean()),
                       "size": float(thr_sets.sum(axis=1).mean()), "coverage": thr_cov}}
        for t in TENTHS:
            a_label = assumed[t][prep.block]
            changed = int((assumed[t] != true).sum())
            r = ratio(prep, folds, a_label, true_label)
            p = penalized(prep, folds, a_label, cum_true_test, lambdas)
            r["blocks_changed"] = p["blocks_changed"] = changed
            arm[f"ratio_t{t}"] = r
            arm[f"penalized_t{t}"] = p
        for s in SCALES:
            a_label = s * true_label
            arm[f"ratio_scale{s}"] = ratio(prep, folds, a_label, true_label)
            arm[f"penalized_scale{s}"] = penalized(prep, folds, a_label, cum_true_test, lambdas)
        out["arms"][name] = arm
    return out
