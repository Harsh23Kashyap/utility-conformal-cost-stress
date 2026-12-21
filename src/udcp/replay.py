"""Replay of the separable-loss branch of the authors' src/main.py (commit f584ba6) from released softmax outputs.

The loop order, the random draws and the score-cache rule follow the authors' code line for line, so that a
seed-42 run reproduces their trials. Greedy and MarginalMax iterations are not scored but consume the same draws.
"""
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CALIBRATION_SIZE = {"CIFAR100": 25_000, "Fitzpatrick": 6_000, "FitzpatrickClean": 3_000}
LAMBDA_INDEPENDENT = {"NeymanPearson", "GreedyCoverageFunction", "GreedyMax"}
SEPARABLE = {"Cumulative", "NeymanPearson"}
SHIPPED_ORDER = ["GreedyCoverageFunction", "GreedyMax", "Cumulative", "MarginalMax", "NeymanPearson"]


@dataclass
class Released:
    softmax: np.ndarray
    labels: np.ndarray
    name: str


def load_released(root, probabilities_id):
    d = Path(root) / probabilities_id
    softmax = np.load(d / "model_predictions.npy", allow_pickle=False)
    labels = np.load(d / "labels.npy", allow_pickle=False)
    name = json.loads((d / "metadata.json").read_text())["dataset"]
    return Released(softmax, labels, name)


def block_of_label(name, num_classes):
    labels = np.arange(num_classes)
    if name == "CIFAR100":
        return labels // 5, 20
    return labels // (num_classes // 10 + 1), 10


def draw_block_costs(rng, name, num_classes):
    """Same call as Dataset._get_separable_penalty: one rng.choice over {1, 2, 3} per block."""
    _, n_blocks = block_of_label(name, num_classes)
    return rng.choice(np.array([1, 2, 3]), size=n_blocks)


def cost_matrix(name, num_classes, num_samples, block_costs):
    block, _ = block_of_label(name, num_classes)
    return np.tile(block_costs[block], (num_samples, 1))


def cumulative_scores(probabilities, penalties, lambda_, labels=None):
    """Cumulative.get_scores; labels=None gives the score of every label (prediction mode)."""
    n_rows = probabilities.shape[0]
    order = probabilities.argsort(1)[:, ::-1]
    srt_probs = np.take_along_axis(probabilities, order, axis=1)
    srt_pen = np.take_along_axis(penalties, order, axis=1)
    if labels is None:
        return srt_probs.cumsum(axis=1) + lambda_ * srt_pen.cumsum(axis=-1), order
    stop = np.where(order == labels[:, None])[1]
    base = srt_probs.cumsum(axis=1)[np.arange(n_rows), stop].reshape(n_rows, -1)
    pen = srt_pen.cumsum(axis=-1)[np.arange(n_rows), stop].reshape(n_rows, -1)
    return base + lambda_ * pen


def cumulative_quantile(cal_scores, alpha, n_cal):
    q_level = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
    return np.quantile(cal_scores, q_level, method="higher")


def cumulative_sets(probabilities, penalties, lambda_, qhat):
    scores, order = cumulative_scores(probabilities, penalties, lambda_)
    return np.take_along_axis(scores <= qhat, order.argsort(axis=1), axis=1)


def ratio_scores(probabilities, penalties, labels=None):
    if labels is None:
        return probabilities / penalties
    return np.take_along_axis(probabilities / penalties, labels[:, None], axis=1)


def ratio_quantile(cal_scores, alpha, n_cal):
    q_level = np.ceil((n_cal + 1) * alpha) / n_cal
    return np.quantile(cal_scores, q_level, method="higher")


def ratio_sets(probabilities, penalties, qhat):
    return ratio_scores(probabilities, penalties) >= qhat


def set_cost(sets, penalties):
    return np.where(sets, penalties, 0).sum(axis=-1)


def replay(root, probabilities_ids, lambdas, n_trials, loss_functions=SHIPPED_ORDER, alphas=(0.1,), seed=42,
           fresh_scores=False):
    """Yield one record per scored (dataset, method, alpha, lambda, trial, fold), in the authors' loop order.

    fresh_scores=True recomputes calibration scores with each trial's own costs instead of the authors' cache.
    """
    rng = np.random.default_rng(seed)
    grid = itertools.product(probabilities_ids, loss_functions, alphas, lambdas, range(n_trials))
    processed = set()
    prev = (None, None, None)
    scores = None
    score_costs = None
    cache = {}
    for pid, loss_function, alpha, lambda_, trial in grid:
        if pid not in cache:
            cache[pid] = load_released(root, pid)
        data = cache[pid]
        n_samples, n_classes = data.softmax.shape
        num_classes = np.unique(data.labels).size
        assert num_classes == n_classes, (pid, num_classes, n_classes)
        n_cal = CALIBRATION_SIZE[data.name]
        n_val = (n_samples - n_cal) // 2
        n_test = n_samples - n_cal - n_val
        base = np.array([0] * n_cal + [1] * n_val + [2] * n_test)
        indicator = rng.choice(base, len(base), replace=False)

        if loss_function in LAMBDA_INDEPENDENT and (pid, trial, loss_function, alpha) in processed:
            continue
        block_costs = draw_block_costs(rng, data.name, num_classes) if loss_function in SEPARABLE else None

        recompute = fresh_scores or prev != (lambda_, alpha, loss_function)
        if loss_function not in SEPARABLE:
            if recompute:
                prev = (lambda_, alpha, loss_function)
            processed.add((pid, trial, loss_function, alpha))
            continue

        penalties = cost_matrix(data.name, num_classes, n_samples, block_costs)
        if recompute:
            if loss_function == "Cumulative":
                scores = cumulative_scores(data.softmax, penalties, lambda_, data.labels)
            else:
                scores = ratio_scores(data.softmax, penalties, data.labels)
            score_costs = block_costs
            prev = (lambda_, alpha, loss_function)

        cal_scores = scores[indicator == 0]
        if loss_function == "Cumulative":
            qhat = cumulative_quantile(cal_scores, alpha, n_cal)
        else:
            qhat = ratio_quantile(cal_scores, alpha, n_cal)

        for fold_name, fold_id, n_fold in (("validation", 1, n_val), ("test", 2, n_test)):
            probs = data.softmax[indicator == fold_id]
            labels = data.labels[indicator == fold_id]
            pen = penalties[indicator == fold_id]
            if loss_function == "Cumulative":
                sets = cumulative_sets(probs, pen, lambda_, qhat)
            else:
                sets = ratio_sets(probs, pen, qhat)
            covered = sets[np.arange(n_fold), labels]
            yield {
                "dataset": data.name, "loss_function": loss_function, "alpha": alpha, "lambda": lambda_,
                "trial_idx": trial, "fold": fold_name,
                "sum_penalties_mean": float(set_cost(sets, pen).mean()),
                "size_mean": float(sets.sum(axis=-1).mean()),
                "empirical_coverage": float(covered.mean()),
                "block_costs": block_costs.tolist(),
                "calibration_block_costs": score_costs.tolist(),
                "calibration_costs_stale": bool(not np.array_equal(score_costs, block_costs)),
            }
        processed.add((pid, trial, loss_function, alpha))
