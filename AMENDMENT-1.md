# Amendment 1: cost spread crossed with table error

## Status at registration

UNRUN; locally frozen by `prt seal` into results/freeze-amendment-1.json before any evaluation-cohort unit of this sweep was computed. PROTOCOL.md, its seal (results/freeze.json) and every sealed run folder are unchanged; this amendment adds a new step with its own code, seal and run folder.

## Why

The sealed study drew every cost from {1, 2, 3}, so its retained shares and its crossover hold only for that narrow spread (highest cost three times the lowest). A review panel asked how the result moves when costs differ more. Two further gaps: the sealed Penalized grid had its lower edge (0.001) picked in 1,599 of 1,600 Fitzpatrick cells, so its minimum was not bracketed, and the sealed rho grid had four levels, too coarse to place a break-even point.

## Question

As the spread of block costs widens, how much of the Ratio set's advantage over the cost-blind threshold set (THR) does an exact cost table buy, and at what fraction of wrong table entries does that advantage reach zero?

## Hypotheses

Mechanism: the wider the spread, the more a set gains by dropping costly labels, so an exact table is worth more and a cost-blind set keeps less of the gain; a table with independent random entries is also more harmful when its entries differ by a factor of 100 than by a factor of 3.

- A-H1 (primary target): on each dataset, THR's retained share S_THR under costs {1, 10, 100} is lower than under {1, 2, 3}; the paired 95% interval of the difference lies below zero.
- A-H2 (secondary): on each dataset, Delta at rho 1 as a percent of THR cost is higher under {1, 10, 100} than under {1, 2, 3}. Judged on point estimates, reported with each interval.
- No directional prediction for the break-even level or the crossover; both are reported as descriptive sensitivity boundaries on the tested grid.

## Data

Unchanged from PROTOCOL.md: the released softmax outputs and labels of Fitzpatrick Clean, Fitzpatrick and CIFAR-100 at Hugging Face revision fe7136c, the same label blocks (10 blocks on the Fitzpatrick sets, 20 on CIFAR-100), alpha 0.1, the same calibration sizes and fold rule. Costs remain synthetic: this is a stress test, not a claim about real costs.

## Evaluation cohort

Units 0 to 199 per dataset, the same units as the sealed study. Unit u of dataset d uses the sealed generator `SeedSequence(entropy=20261209, spawn_key=(d, u))` and draws, in the sealed order, the split permutation, one cost index in {0, 1, 2} per block, the block order and one re-draw index per block. `rng.choice` over three values and `rng.integers(0, 3)` consume the same stream, so the {1, 2, 3} arm equals the sealed draws (checked in tests/test_spread.py). The log-normal arm draws its true and re-draw values from a child generator, `spawn_key=(d, u, 1)`, and shares the split and block order.

## Arms

- Cost spreads: s123 = {1, 2, 3}; s139 = {1, 3, 9}; s1_10_100 = {1, 10, 100}, each mapped from the same index per block, so the three discrete spreads rank blocks the same way; lognormal = exp(Z) with Z standard normal, sigma 1, continuous, one value per block.
- Table error: t = 0, 1, ..., 10 tenths. The first (t x B) // 10 blocks of the unit's block order take their re-draw value (integer floor division, no rounding function involved): 0 to 10 blocks on the Fitzpatrick sets, 0 to 20 in steps of 2 on CIFAR-100. rho = t / 10. Assumed costs are nested in t; a re-drawn block keeps its value by chance with probability 1/3 on the discrete spreads, so the share of blocks actually changed is recorded per level. The sealed rho 0, 0.5 and 1 are t = 0, 5 and 10; sealed rho 0.25 is not on this grid.
- Systematic bias: at t = 0, assumed costs = s x true costs for s in {0.5, 0.75, 1.5, 2.0}, per spread. Ratio sets are invariant to a common scale of all costs (the score p / (s c) and its quantile both divide by s), so Ratio is expected to equal the exact-cost Ratio; this is a deterministic consequence of the definition, recorded as a check and not as evidence. Penalized re-selects lambda and can change.
- Lambda grid for Penalized: {0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.1, 1, 10}, selection as sealed (lowest mean assumed-cost set cost on the validation fold, first value on ties). lambda 0 is Base. Picks at 0 or 10 are counted as grid-edge picks.

## Methods

Base, THR, Ratio(c-hat) and Penalized(c-hat) as in PROTOCOL.md Methods, including the sealed quantile convention (Ratio level ceil((n+1) alpha) / n, method "higher"). Penalized sets are prefixes of the labels sorted by p-hat (both cumulative sums are non-decreasing when costs are positive and lambda is at least 0), so `src/udcp/spread.py` reads set size, set cost and coverage from cumulative sums at the prefix length; tests/test_spread.py checks this against the sealed full-set function on 5 lambdas and two spreads, and checks that the s123 arm reproduces the sealed per-unit Base, THR, Ratio and Penalized values at rho 0, 0.5 and 1 with the sealed lambda grid. Run by `scripts/run_amendment.py launch amendment-1`, which checks both seals and also compares its s123 arm with results/runs/extension-1 at the shared levels.

## Control

THR, the cost-blind set of Sadinle, Lei and Wasserman (2019) that the paper cites: same classifier outputs, calibration fold and coverage target, no cost table. Its size optimality assumes the true conditional probabilities, which a fitted classifier does not supply, so it is an equally informed control, not an optimal one.

## Primary endpoint

Per dataset and spread: the curve Delta(t) = mean over 200 units of [true cost of Ratio(c-hat at t) minus true cost of THR], with Delta also as a percent of mean THR cost, and S_THR = mean(Base minus THR) / mean(Base minus Ratio(c)). Target: A-H1.

## Analysis plan

- Unit, pairing and resampling as sealed: one (split, cost-draw) unit; every arm, level and method paired within a unit; percentile bootstrap over units, 2,000 resamples, generator seed 0, one shared index draw per dataset so all arms are paired inside each resample. These are conditional Monte Carlo intervals over resplits and cost draws of one fixed set of released outputs from one classifier, not intervals for new data.
- Simultaneous band: for each (dataset, spread) family, a sup-t bootstrap band over the 11 levels of Delta, at level 1 minus 0.05 / 12 (Bonferroni over the 12 families), so all 132 Delta bands hold jointly at about 95%.
- Crossover: the smallest tested level whose band lies above zero; also reported with pointwise 95% intervals.
- Break-even: the first level at which the mean Delta curve reaches zero from below, linear between adjacent levels, with a percentile interval over the resamples in which a crossing exists and the count of such resamples.
- Tie margin: as sealed, |Delta| below 2% of the arm's mean Base cost with the whole pointwise interval inside it.
- Discordant-pair floor as sealed: a sign claim needs at least 20 of 200 units where Ratio and THR differ and more on the claimed side.
- Coverage: paired Ratio-minus-THR coverage difference per level with its interval; mean coverage of every method.
- Lambda: pick counts per level and grid-edge counts; if more than 5% of a level's picks sit at an edge, the Penalized result at that level is labelled as at the edge of the grid.

## Exposure before this seal

The full sealed results of the {1, 2, 3} arm at rho 0, 0.25, 0.5 and 1 were known (results/runs/extension-1, FINDINGS.md), so the s123 arm is not blind and A-H1 compares a new arm with a known one. Before this seal the new code ran only on synthetic data (tests) and on development units 10,000 and 10,001 of each dataset for timing (0.10, 0.37 and 2.94 s per unit); their outputs were not inspected. No other spread, level or scale of the evaluation cohort was computed.

## Costs

Estimated from the timing: about 11 minutes of CPU for 600 units plus the bootstrap, one process, under 2 GB of memory. Run through `prt heavy` with PRT_HEAVY_GB=2.

## Rerun tolerance

A clean rerun into a new folder from a fresh environment built from environment/uv.lock must reproduce every number in summary.json and every unit file leaf to an absolute difference below 1e-12.

## Failure handling

As sealed: a failed run keeps its folder, receipt and logs; the runner refuses an existing folder and refuses to start if either seal changed; any correction goes in AMENDMENT-2.md with a new seal and run folder.

## Validation scope

A second implementation, written without importing src/udcp or scripts/, recomputes from the unit files every Delta, S_THR, share-difference interval, band, crossover and break-even, rebuilds the sets of at least three units per dataset and spread from the released arrays, and rejects planted corruptions (a flipped sign, a dropped unit, swapped spreads, a shifted level).

## Unrun

At registration all of these are unrun (`<package>` is this package's absolute path, `<toolkit>` the toolkit folder):

- `cd <toolkit> && PRT_HEAVY_GB=2 python3 -m prt heavy -- <package>/environment/.venv/bin/python <package>/scripts/run_amendment.py launch amendment-1`
- the second implementation in validate/ and its record results/amendment-1-validation.json
- the clean rerun: the same command with a fresh venv and run name `amendment-1-rerun-1`, then validate/compare_rerun.py on the two folders
