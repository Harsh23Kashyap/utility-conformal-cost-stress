# Baseline fidelity

Sections Reported, Ours and Tolerance were written on 2026-12-09 before any replay ran. Verdict was added after the development-slice replay.

## Reported

Table 4 of arXiv:2410.01767v2 (appendix.tex, label `table: separable_vs_vanilla`), separable loss, sum of penalties per prediction set, "median-of-means across 10 different runs", alpha = 0.1. The value in parentheses is printed without a definition.

| Dataset | Base Conformal | Penalized Conformal (optimal lambda) | Separable Penalized Ratio |
|---|---|---|---|
| Fitzpatrick Clean | 34.356 (3.790) | 22.257 (2.589) | 17.481 (2.236) |
| Fitzpatrick | 86.373 (8.680) | 72.986 (7.315) | 60.805 (11.300) |
| CIFAR-100 | 29.146 (2.339) | 6.915 (0.477) | 4.442 (0.374) |

Table 7 (Penalized Conformal by lambda, separable) gives the per-lambda medians the Penalized column is drawn from: Fitzpatrick Clean 20.517, 22.257, 24.088, 23.515, 23.780; Fitzpatrick 71.937, 72.986, 83.053, 77.088, 75.293; CIFAR-100 15.039, 6.915, 5.644, 5.846, 6.354, for the five printed lambda columns (header printed as 0.01, 0.01, 0.1, 1, 10; Appendix B gives the grid 0.001, 0.01, 0.1, 1, 10).

## Ours

- Inputs: the released softmax outputs and labels (Hugging Face dataset cmpatino/utility_driven_prediction at revision fe7136c53f44af43b0dc598b809fee35622b9ac0), no retraining. Label: released-output replay.
- Code path: a replay of the separable branch of the authors' `src/main.py` at commit f584ba664bdf9b965e91bfc363dc0dc40a602be5 (`scripts/replay_table4.py`). It walks the same parameter grid in the same order with one `numpy.random.default_rng(42)`, draws every split and every block-cost vector exactly where the authors' loop draws them, keeps the authors' score cache rule (scores are recomputed only when lambda, alpha or the method changes), and computes Cumulative (Base at lambda 0, Penalized at lambda > 0) and NeymanPearson (Ratio). Greedy and MarginalMax iterations are not scored but still consume their split draw, as in the authors' loop.
- The one change: the authors build the penalty matrix with `np.vectorize` over a label-block lookup; the replay uses array indexing on the same block-cost vector. Both give the same integer matrix and use no random numbers.
- Equivalence check before any comparison with the paper: the authors' unmodified `main.py` and the replay run on the same small configuration (Fitzpatrick Clean, methods Cumulative, MarginalMax and NeymanPearson, lambdas 0 and 0.01, 2 trials), and every per-iteration test-fold mean must agree to 1e-9.
- Unknown author configuration: the repository ships `n_trials` 1 and lambdas [0, 0.01], not the configuration behind the tables, and has no table script. The replay therefore scores a fixed list of candidate configurations, all with seed 42, alpha 0.1, n_trials 10, and the shipped method order (GreedyCoverageFunction, GreedyMax, Cumulative, MarginalMax, NeymanPearson):
  - C1: config file as shipped for Fitzpatrick (both Fitzpatrick sets in one run), lambdas [0, 0.001, 0.01, 0.1, 1, 10].
  - C2: as C1 with lambdas [0, 0.01] (the shipped grid).
  - C3: Fitzpatrick Clean alone, lambdas [0, 0.001, 0.01, 0.1, 1, 10].
  - C4: Fitzpatrick alone, lambdas [0, 0.001, 0.01, 0.1, 1, 10].
  - Each candidate is summarized on the test fold and on the validation fold.
- Development slice for this stage: Fitzpatrick and Fitzpatrick Clean only. The CIFAR-100 replay is registered in PROTOCOL.md and runs after the seal.
- Summary statistic: per trial, the mean over the fold of the per-set sum of penalties; then the median over the 10 trials. Spread reported as the standard deviation over the 10 trial means, since the paper does not define its parenthesis.

## Tolerance

Stated before running:

1. Exact: some candidate (C1 to C4, either fold) gives all three Table 4 numbers for a dataset to 3 decimals (absolute difference below 0.0005).
2. Within tolerance: no candidate is exact, but for the best candidate each of the three numbers lies within the printed parenthesis value of the reported number, and the ordering Base > Penalized > Ratio holds.
3. Discrepancy: anything else. A discrepancy is recorded with the numbers, and the extension still runs, since it does not depend on the authors' lambda choice.
4. Coverage sanity in every case: mean empirical test coverage over trials between 0.88 and 0.92 for Base and Ratio.
5. The equivalence check must pass at 1e-9; if it fails, the replay is fixed before any Table 4 comparison is made.

## Verdict

Within tolerance (rule 2), not exact. Label: released-output replay, actual local execution on 2026-12-09.

Equivalence check passed first: on Fitzpatrick Clean (methods Cumulative, MarginalMax, NeymanPearson; lambdas 0 and 0.01; 2 trials) the authors' unmodified `main.py` and the replay agree on all 12 of 12 (method, lambda, trial, fold) cells, maximum absolute difference 0.0 in mean set cost and 0.0 in coverage (`results/dev/author-equivalence/equivalence.json`, receipt `author-main.receipt.json.gz`, 97.9 s).

Best candidate: C2 (the shipped config file and lambda grid [0, 0.01], with n_trials 10), test fold. Median of 10 trial means, our value against the reported value:

| Dataset | Base | Penalized (lambda 0.01) | Ratio |
|---|---|---|---|
| Fitzpatrick Clean | 31.450 vs 34.356 (diff 2.906, printed spread 3.790) | 21.315 vs 22.257 (diff 0.942, spread 2.589) | 17.433 vs 17.481 (diff 0.048, spread 2.236) |
| Fitzpatrick | 86.923 vs 86.373 (diff 0.550, spread 8.680) | 77.235 vs 72.986 (diff 4.249, spread 7.315) | 61.038 vs 60.805 (diff 0.233, spread 11.300) |

All six numbers lie inside the printed spread and Base > Penalized > Ratio holds on both datasets. Mean test coverage over the 10 trials: Base 0.898 and 0.908, Ratio 0.900 and 0.899 (Fitzpatrick Clean, Fitzpatrick). No candidate in C1 to C4 on either fold reproduced any Table 4 number to 3 decimals, so the authors' exact configuration is still unknown. Under C1 (full lambda grid in one run), Penalized at lambda 0.01 on Fitzpatrick is 85.031, outside the spread; the Penalized column is the least stable part of the table. All candidate summaries: `results/dev/table4-replay/C1-summary.json` to `C4-summary.json`.

Code finding from the replay (authored diagnostic): the authors' loop recomputes calibration scores only when lambda, alpha or the method changes, while every trial draws fresh block costs. So in 9 of 10 trials of every Penalized (lambda > 0) and Ratio cell, the threshold is calibrated with trial 0's costs and the sets are built and scored with that trial's costs (`calibration_costs_stale` in the iteration files). Base (lambda 0) is unaffected because its score ignores costs. Under C2 the per-trial test coverage of Penalized at lambda 0.01 on Fitzpatrick Clean ranges from 0.858 to 0.952, against 0.885 to 0.909 for Base. A replay with scores recomputed every trial is registered in PROTOCOL.md as a secondary measure.

Two further facts from the inputs: the released Fitzpatrick Clean labels have 48 classes (Table 3 says 49), and the CIFAR-100 replay (C5, C6) has not run; it is registered for the execution stage.

## Verdict, CIFAR-100 (sealed run, after the seal)

Within tolerance (rule 2), not exact. Label: released-output replay, actual local execution on 2026-12-09, sealed run `results/runs/replay-cifar-1/` (one receipt, exit 0, 56.4 s).

Best candidate: C5 (lambdas [0, 0.001, 0.01, 0.1, 1, 10], seed 42, 10 trials), test fold, median of 10 trial means against Table 4: Base 29.718 vs 29.146 (diff 0.572, printed spread 2.339); Penalized at lambda 0.01, the Table 7 column that Table 4 prints, 6.853 vs 6.915 (diff 0.062, spread 0.477); Ratio 4.531 vs 4.442 (diff 0.089, spread 0.374). C6 (lambdas [0, 0.01]) is also inside every spread: 27.427, 7.132, 4.271. Base > Penalized > Ratio holds in both. Mean test coverage: C5 Base 0.899, Ratio 0.906; C6 Base 0.902, Ratio 0.896. Under C5 the lowest Penalized median is at lambda 0.1 (6.277), not 0.01, the same Table 4 versus Table 7 mismatch recorded for the other datasets.

Fresh-score replays (secondary measure): recomputing calibration scores every trial narrows the per-trial test coverage range of Penalized at lambda 0.01 from 0.886 to 0.933 (cached, C6) to 0.896 to 0.907 (fresh) on CIFAR-100, and from 0.858 to 0.952 to 0.888 to 0.920 on Fitzpatrick Clean and 0.878 to 0.932 to 0.886 to 0.917 on Fitzpatrick (cached values from the pre-seal C2 run). Median set cost, cached then fresh: Penalized 7.132 to 7.021, 21.315 to 23.326, 77.235 to 77.596; Ratio 4.271 to 4.354, 17.433 to 17.281, 61.038 to 62.925 (CIFAR-100, Fitzpatrick Clean, Fitzpatrick). Base is unchanged, as expected.
