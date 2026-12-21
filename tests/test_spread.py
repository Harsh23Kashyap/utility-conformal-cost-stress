import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from src.udcp import spread, stress  # noqa: E402


def synthetic(n=3400, k=48, seed=1):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, k)) * 2
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    labels = np.array([rng.choice(k, p=row) for row in p])
    labels[:k] = np.arange(k)
    return p.astype(np.float32), labels


@pytest.fixture(scope="module")
def prep():
    p, labels = synthetic()
    return stress.Prepared(p, labels, "FitzpatrickClean")


@pytest.mark.parametrize("unit", [0, 1, 2])
def test_s123_draws_equal_sealed_draws(prep, unit):
    indicator, true, assumed = stress.draw_unit(prep, stress.pair_seed(0, unit))
    ind2, arms = spread.draw_unit(prep, 0, unit)
    assert np.array_equal(indicator, ind2)
    t2, a2 = arms["s123"]
    assert np.array_equal(true, t2)
    for rho, tenths in ((0.0, 0), (0.5, 5), (1.0, 10)):
        assert np.array_equal(assumed[rho], a2[tenths])


def test_discrete_spreads_share_block_ranking(prep):
    _, arms = spread.draw_unit(prep, 1, 4)
    idx = [np.searchsorted(spread.SPREADS[s], arms[s][0]) for s in spread.SPREADS]
    assert all(np.array_equal(idx[0], i) for i in idx[1:])
    for name in spread.SPREAD_NAMES:
        true, assumed = arms[name]
        assert np.array_equal(assumed[0], true)
        changed = [np.flatnonzero(assumed[t] != true) for t in spread.TENTHS]
        assert all(set(changed[t]) <= set(changed[t + 1]) for t in range(10))
        assert (true > 0).all()


@pytest.mark.parametrize("unit", [0, 3])
def test_run_unit_matches_sealed_unit(prep, unit):
    sealed = stress.run_unit(prep, stress.pair_seed(0, unit))
    new = spread.run_unit(prep, 0, unit, lambdas=stress.LAMBDAS)["arms"]["s123"]
    pairs = [("base", "base"), ("thr", "thr")]
    for rho, t in ((0.0, 0), (0.5, 5), (1.0, 10)):
        pairs += [(f"ratio_t{t}", f"ratio_rho{rho}"), (f"penalized_t{t}", f"penalized_rho{rho}")]
    for a, b in pairs:
        for field in ("true_cost", "size", "coverage"):
            assert new[a][field] == sealed["methods"][b][field], (a, field)
    for rho, t in ((0.0, 0), (1.0, 10)):
        assert new[f"penalized_t{t}"]["lambda"] == sealed["methods"][f"penalized_rho{rho}"]["lambda"]


@pytest.mark.parametrize("lam", [0.0, 1e-4, 0.003, 0.1, 10.0])
def test_prefix_penalized_equals_full_sets(prep, lam):
    indicator, arms = spread.draw_unit(prep, 2, 7)
    for name in ("s1_10_100", "lognormal"):
        true, assumed = arms[name]
        a_label, t_label = assumed[3][prep.block], true[prep.block]
        sets = stress.cumulative_sets(prep, a_label, lam, indicator)[2]
        folds = spread.Folds(prep, indicator)
        cum_true = t_label[prep.order[folds.rows[2]]].cumsum(axis=1)
        m = spread.penalized(prep, folds, a_label, cum_true, lambdas=(lam,))
        assert m["size"] == pytest.approx(float(sets.sum(1).mean()), abs=0)
        assert m["coverage"] == pytest.approx(float(sets[np.arange(len(folds.labels[2])), folds.labels[2]].mean()), abs=0)
        assert m["true_cost"] == pytest.approx(float((sets * t_label).sum(1).mean()), rel=1e-12)


def test_uniform_scale_leaves_ratio_sets_unchanged(prep):
    unit = spread.run_unit(prep, 0, 5)
    for name in spread.SPREAD_NAMES:
        arm = unit["arms"][name]
        for s in (0.5, 2.0):
            assert arm[f"ratio_scale{s}"]["true_cost"] == arm["ratio_t0"]["true_cost"]


def test_blocks_redrawn_counts():
    assert [spread.blocks_redrawn(t, 10) for t in spread.TENTHS] == list(range(11))
    assert [spread.blocks_redrawn(t, 20) for t in spread.TENTHS] == list(range(0, 21, 2))
