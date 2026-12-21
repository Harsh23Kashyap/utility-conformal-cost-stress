# Protocol: cost misspecification in utility-directed conformal prediction

## Status at registration

UNRUN; locally frozen on 2026-12-09 by `prt seal` (results/freeze.json). A first seal of the same day was set aside before any run because this file then held local absolute paths; it is kept as results/freeze-superseded-1.json, and the only change since is the wording of the two commands under Unrun. Nothing in the evaluation cohort has been computed. What was looked at before the seal is listed in results/exposure-ledger.md.

## Question

The Separable Penalized Ratio set of Cortes-Gomez et al. (ICLR 2025, arXiv:2410.01767v2) is cheapest when the cost table is exact. When the table a user supplies is partly wrong, how much of its advantage survives, and from what level of error is the cost-blind threshold set (THR) the better choice?

## Hypothesis

Mechanism: THR minimizes expected set size at the coverage level (Sadinle et al. 2019). When assumed costs carry no information about true costs, expected true cost is proportional to size, so Ratio built on those costs should cost more than THR; with exact costs it should cost less. Most of the drop from APS (Base) to Ratio should come from the change of score family, which THR shares.

- H1: THR's retained share of the Base-to-Ratio gain is at least 0.5 on each of the three datasets.
- H2: Delta(rho) = true cost of Ratio(c-hat) minus true cost of THR is below zero at rho = 0 and above zero at rho = 1, with the 95% interval excluding zero, on each dataset.
- H3: mean Delta is non-decreasing over rho = 0, 0.25, 0.5, 1 on each dataset.

## Data

Released EfficientNet-B0 softmax outputs and labels, Hugging Face cmpatino/utility_driven_prediction at revision fe7136c53f44af43b0dc598b809fee35622b9ac0 (MIT): Fitzpatrick Clean (4,709 x 48), Fitzpatrick (8,289 x 114), CIFAR-100 (50,000 x 100). The sha256 of each file is in FEASIBILITY.md. Costs are synthetic, as in the paper: one cost per label block drawn uniformly from {1, 2, 3}, with the authors' blocks (CIFAR-100: 20 blocks of 5 labels; Fitzpatrick sets: label // (K // 10 + 1), 10 blocks). The study is a stress test of the method under synthetic costs, not a claim about real clinical costs.

## Evaluation cohort

- Rule fixed now: units 0 to 199 for each dataset; dataset index 0 Fitzpatrick Clean, 1 Fitzpatrick, 2 CIFAR-100. Unit u of dataset d uses `numpy.random.SeedSequence(entropy=20261209, spawn_key=(d, u))` (`stress.pair_seed`).
- Per unit, in this order from that generator: a random permutation of the split labels (calibration size as in the authors' code: 3,000, 6,000, 25,000; the rest split in half into validation and test, validation taking the floor), the true block costs, a random order of blocks, and one re-draw value per block.
- Development slice used before the seal: units 10,000 to 10,019 on datasets 0 and 1 only. No CIFAR-100 unit and no unit below 10,000 has been run.

## Methods

alpha = 0.1 throughout. For each unit and each rho in {0, 0.25, 0.5, 1}, the assumed costs c-hat equal the true costs except on the first round(rho x B) blocks of the unit's block order, which take that block's re-draw value (B is the number of blocks). The assumed costs are nested across rho, and a re-drawn block can keep its old value by chance.

All sets are calibrated on the calibration fold and evaluated on the test fold; true cost of a set is the sum of the true costs of its labels, averaged over test points.

- Base: APS (the authors' Cumulative score at lambda 0). Uses no costs.
- THR: the Ratio score with every cost equal to 1, i.e. keep labels with p-hat(y|x) at or above the conformal alpha quantile of p-hat(true label). Uses no costs.
- Ratio(c-hat): keep labels with p-hat(y|x) / c-hat(y) at or above the conformal alpha quantile of p-hat / c-hat at the true label, quantile level ceil((n+1) alpha) / n, method "higher" (as in the authors' NeymanPearson class).
- Penalized(c-hat): the Cumulative score with c-hat, lambda chosen from {0.001, 0.01, 0.1, 1, 10} as the value with the lowest mean assumed-cost set cost on the validation fold, then evaluated on the test fold with true costs.
- Ratio(c) is Ratio at rho = 0 and is the oracle for the retained share.

Code: `src/udcp/stress.py`, run by `scripts/run_sealed.py launch extension <run>`; tests in `tests/test_udcp.py` check the set functions against the replay of the authors' code.

## Control

THR is the strongest equally informed control: same classifier outputs, same calibration fold, same coverage target, and no cost table, which is exactly what a user falls back to when the table is in doubt. Base is kept as the paper's own reference point.

## Primary endpoint

Delta(rho) for the Ratio family, per dataset and per rho: mean over the 200 units of [true cost of Ratio(c-hat) minus true cost of THR], with a 95% interval. The same quantity is reported in share units: the retained share S(rho) = mean(Base - Ratio(c-hat)) / mean(Base - Ratio(c)), set against THR's share S_THR = mean(Base - THR) / mean(Base - Ratio(c)); S(rho) above S_THR is the same statement as Delta(rho) below zero.

Numerical targets: H2 (sign of Delta at rho 0 and rho 1, interval excluding zero) and H1 (S_THR at least 0.5).

## Analysis plan

- Independent unit: one (split, cost-draw) unit; all methods and all rho values are paired within a unit. Datasets are analysed separately; no pooling and no clustering beyond the unit.
- Interval: percentile bootstrap over units, 2,000 resamples, generator seed 0, for Delta, S(rho) and S_THR.
- Minimum detectable effect: on the development slice the per-unit SD of Delta was 0.48 to 0.76 cost units on Fitzpatrick Clean and 1.15 to 1.28 on Fitzpatrick, so at 200 units the projected half-width is 0.07 to 0.11 and 0.16 to 0.18, and the effect detectable with 80% power at 5% two-sided is about 0.10 to 0.15 and 0.23 to 0.25 cost units. Development-slice Delta at rho 0 and rho 1 was -1.00 and +0.45 (Fitzpatrick Clean) and -2.80 and +1.11 (Fitzpatrick), several times the projected half-widths. The ordering Base > Penalized > Ratio at rho 0 held on both development datasets. CIFAR-100 is unmeasured.
- Discordant-pair floor: a sign claim for Delta also needs at least 20 of 200 units where Ratio and THR differ in true cost, and more units on the claimed side than on the other.
- Equivalence margin for a tie: |Delta| below 2% of the dataset's mean Base cost, with the whole 95% interval inside that margin.
- Inconclusive: an interval that contains zero and is not inside the margin.
- Seeds: as in Evaluation cohort; no other randomness.
- H3 is judged on the point estimates; a decrease smaller than the margin between two adjacent rho values does not count against it.

## Secondary measures

- The same Delta, S(rho) and intervals for the Penalized family, and the lambda it picks.
- Mean test coverage and mean set size for every method and rho (expected 0.88 to 0.92 coverage).
- Crossover: the smallest rho in the grid at which the Ratio Delta interval lies above zero.
- CIFAR-100 Table 4 replay (candidates C5: lambdas [0, 0.001, 0.01, 0.1, 1, 10]; C6: [0, 0.01]; seed 42, 10 trials), judged with the tolerance in BASELINE_FIDELITY.md.
- Fresh-score replays (C2-fresh for the two Fitzpatrick sets, C6-fresh for CIFAR-100): the authors' loop with calibration scores recomputed each trial, compared with the cached runs on median set cost and on the range of per-trial coverage.

## Costs

Measured on the development slice: 0.26 s per unit on Fitzpatrick Clean and 0.53 s on Fitzpatrick. Estimated, not measured: about 3 s per unit on CIFAR-100. Expected total for the extension, about 15 minutes, plus about the same for the clean rerun; CIFAR-100 replays under 10 minutes. CPU only, no network, no paid service.

## Rerun tolerance

Everything is seeded and runs on the same locked environment, so the clean rerun (a second `launch extension` into a new run folder) must reproduce every number in summary.json exactly (absolute difference below 1e-12). Any difference is a non-match and is reported beside the affected result.

## Failure handling

A failed run keeps its folder, receipt and logs. The runner refuses to write into an existing run folder and refuses to start if any sealed file changed. Any change to code or protocol after the seal goes in AMENDMENT-<n>.md with a new seal entry and a new run folder; the first results are never edited. If CIFAR-100 does not fit in memory or time, the two Fitzpatrick datasets are reported alone and the gap is stated.

## Validation scope

A separate validator, written without importing `src/udcp`, recomputes from the raw unit files and the released arrays: (1) Delta, S(rho), S_THR and their intervals from the unit JSONL files; (2) the sets and true costs of five units per dataset from the released softmax outputs, using the protocol text and the paper's definitions. The validator also feeds corrupted unit files (a flipped sign, a dropped unit, a swapped method) and must reject each.

## Unrun

All of the following are unrun at registration:

- From the toolkit folder beside the package: `python3 -m prt heavy -- <package>/environment/.venv/bin/python <package>/scripts/run_sealed.py launch replay-cifar replay-cifar-1`, where `<package>` is the absolute path of this package.
- `python3 -m prt heavy -- <package>/environment/.venv/bin/python <package>/scripts/run_sealed.py launch extension extension-1`, same folder and placeholder.
- Clean rerun: the same command with run name `extension-rerun-1`.
- The validator in validate/ (not yet written; a different agent writes it).
- ImageNet and iNaturalist replays, and every non-separable (greedy) method: out of scope.
