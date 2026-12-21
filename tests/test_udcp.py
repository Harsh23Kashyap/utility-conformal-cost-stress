import json
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "scripts"))
sys.path.insert(0, str(PKG.parents[1] / "toolkit"))
from src.udcp import replay, stress  # noqa: E402
import run_sealed  # noqa: E402


def synthetic(n=3400, k=48, seed=1):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, k)) * 2
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    labels = np.array([rng.choice(k, p=row) for row in p])
    labels[:k] = np.arange(k)
    return p.astype(np.float32), labels


def test_cost_matrix_matches_authors_vectorize():
    rng_a, rng_b = np.random.default_rng(42), np.random.default_rng(42)
    k, n = 114, 7
    costs = replay.draw_block_costs(rng_a, "Fitzpatrick", k)
    authors = rng_b.choice(np.array(list(range(1, 4))), size=10)
    assert np.array_equal(costs, authors)
    lookup = np.vectorize(lambda label: authors[label])
    expected = lookup(np.tile(np.arange(k), (n, 1)) // (k // 10 + 1))
    assert np.array_equal(replay.cost_matrix("Fitzpatrick", k, n, costs), expected)


def test_cifar_blocks_are_twenty_groups_of_five():
    block, n_blocks = replay.block_of_label("CIFAR100", 100)
    assert n_blocks == 20 and np.array_equal(np.bincount(block), np.full(20, 5))


@pytest.mark.parametrize("lam", [0.0, 0.01, 1.0])
def test_stress_sets_match_replay_functions(lam):
    p, labels = synthetic()
    prep = stress.Prepared(p, labels, "FitzpatrickClean")
    indicator, true_costs, _ = stress.draw_unit(prep, stress.pair_seed(9, 0))
    label_costs = true_costs[prep.block].astype(float)
    pen = np.tile(label_costs, (prep.n, 1))
    cal = indicator == 0
    q = replay.cumulative_quantile(replay.cumulative_scores(p, pen, lam, labels)[cal], 0.1, prep.n_cal)
    expected = replay.cumulative_sets(p[indicator == 2], pen[indicator == 2], lam, q)
    assert np.array_equal(stress.cumulative_sets(prep, label_costs, lam, indicator)[2], expected)
    qr = replay.ratio_quantile(replay.ratio_scores(p, pen, labels)[cal], 0.1, prep.n_cal)
    expected_r = replay.ratio_sets(p[indicator == 2], pen[indicator == 2], qr)
    assert np.array_equal(stress.ratio_sets(prep, label_costs, indicator)[2], expected_r)


def test_assumed_costs_are_nested_and_rho_zero_is_exact():
    p, labels = synthetic()
    prep = stress.Prepared(p, labels, "FitzpatrickClean")
    _, true_costs, assumed = stress.draw_unit(prep, stress.pair_seed(9, 3))
    assert np.array_equal(assumed[0.0], true_costs)
    changed = [set(np.flatnonzero(assumed[r] != true_costs)) for r in stress.RHOS]
    assert all(a <= b for a, b in zip(changed, changed[1:]))


def test_dev_and_cohort_seeds_differ():
    a = np.random.default_rng(stress.pair_seed(0, 5)).integers(0, 2**32, 4)
    b = np.random.default_rng(stress.pair_seed(0, stress.DEV_OFFSET + 5)).integers(0, 2**32, 4)
    assert not np.array_equal(a, b)


def test_coverage_holds_on_synthetic_units():
    p, labels = synthetic()
    prep = stress.Prepared(p, labels, "FitzpatrickClean")
    covs = [stress.run_unit(prep, stress.pair_seed(9, u), lambdas=(0.01,))["methods"]["ratio_rho1.0"]["coverage"]
            for u in range(5)]
    assert 0.8 < np.mean(covs) < 1.0


def test_retained_share_and_interval():
    base, oracle = np.full(50, 10.0), np.full(50, 4.0)
    assert stress.retained_share(base, np.full(50, 7.0), oracle) == pytest.approx(0.5)
    lo, hi = stress.bootstrap_interval(lambda d: d.mean(), [np.arange(100.0)], n_boot=200)
    assert lo < 49.5 < hi


def test_runner_refuses_without_seal(tmp_path):
    with pytest.raises(run_sealed.SealError):
        run_sealed.require_seal(tmp_path)


def test_runner_refuses_changed_seal(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "results" / "freeze.json").write_text(json.dumps({"files": {"a.txt": "0" * 64}}))
    with pytest.raises(run_sealed.SealError):
        run_sealed.require_seal(tmp_path)


def test_runner_refuses_overwrite(tmp_path):
    run_sealed.new_run_dir("r1", tmp_path)
    with pytest.raises(FileExistsError):
        run_sealed.new_run_dir("r1", tmp_path)
