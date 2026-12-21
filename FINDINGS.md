# Findings

Paper: Cortes-Gomez, Patino, Byun, Wu, Horvitz, Wilder, "Utility-Directed Conformal Prediction: A Decision-Aware Framework for Actionable Uncertainty Quantification", ICLR 2025, arXiv:2410.01767v2. Inputs: the authors' released EfficientNet-B0 softmax outputs and labels (Hugging Face cmpatino/utility_driven_prediction, revision fe7136c, MIT). Costs are synthetic, as in the paper, so this is a stress test of the method, not a statement about real clinical costs.

Terms used below. Ratio is the paper's Separable Penalized Ratio set. THR is the equal-cost threshold set of Sadinle, Lei and Wasserman (2019), which the paper cites but does not run: same classifier outputs, calibration fold and coverage target, and no cost table. Its size optimality holds when the true conditional probabilities are known, which a fitted classifier does not give, so THR is an equally informed control, not an optimal one. Delta is the mean true cost per set of Ratio minus that of THR over 200 units; negative means Ratio is cheaper. A unit is one fresh calibration, validation and test split with one fresh draw of block costs; all methods and error levels are paired inside a unit. Every interval is a 95% conditional Monte Carlo interval over resplits and cost draws of one fixed set of released outputs from one classifier (percentile bootstrap over units). It is not an interval for new data or a new classifier. The tie margin, sealed before the runs, is 2% of the mean APS (Base) cost of the same arm; a difference is a tie when its whole interval lies inside the margin.

## Primary result: the cost spread decides how much the table is worth (AMENDMENT-1)

Question, locally hash-sealed in AMENDMENT-1.md before any unit of the sweep ran: as block costs spread wider, how much of the Ratio set's advantage over THR does an exact cost table buy, and at what share of re-drawn table entries does that advantage reach zero? Arms: costs {1, 2, 3} (the paper's setting), {1, 3, 9}, {1, 10, 100} and log-normal exp(N(0, 1)), each crossed with 11 table-error levels rho = 0, 0.1, ..., 1. At level rho = t / 10, the first (t x B) // 10 blocks of a random block order get a re-drawn cost, with integer floor division and B = 10 blocks on the Fitzpatrick sets, 20 on CIFAR-100. On the discrete spreads a re-draw keeps the old value with probability 1/3, so at rho 1 about 6.7 of 10 and 13.4 of 20 blocks actually change; on the log-normal arm every re-drawn block changes. Same 200 units per dataset as the sealed study.

| Dataset | Costs | THR share S_THR | Delta, exact table | Delta, every block re-drawn | THR cheaper, of 200 | Band crossover | Break-even rho |
|---|---|---|---|---|---|---|---|
| Fitzpatrick Clean | {1, 2, 3} | 0.937 [0.932, 0.941] | -1.048 (-5.3%) | +0.223 [+0.128, +0.316] (+1.1%) (tie) | 123 | 1.0 | 0.84 [0.78, 0.90] |
| Fitzpatrick Clean | {1, 3, 9} | 0.822 [0.815, 0.829] | -7.218 (-17.0%) | +2.561 [+1.952, +3.184] (+6.0%) | 148 | 0.9 | 0.74 [0.68, 0.80] |
| Fitzpatrick Clean | {1, 10, 100} | 0.660 [0.650, 0.669] | -146.452 (-40.6%) | +111.920 [+93.751, +130.646] (+31.1%) | 162 | 0.7 | 0.56 [0.51, 0.61] |
| Fitzpatrick Clean | log-normal | 0.766 [0.752, 0.779] | -3.750 (-24.0%) | +1.155 [+0.824, +1.531] (+7.4%) | 147 | 1.0 | 0.82 [0.75, 0.87] |
| Fitzpatrick | {1, 2, 3} | 0.874 [0.867, 0.881] | -2.816 (-4.2%) | +0.943 [+0.723, +1.163] (+1.4%) (tie) | 147 | 0.9 | 0.78 [0.72, 0.82] |
| Fitzpatrick | {1, 3, 9} | 0.668 [0.657, 0.679] | -21.113 (-14.5%) | +8.517 [+6.972, +10.060] (+5.9%) | 155 | 0.9 | 0.74 [0.70, 0.77] |
| Fitzpatrick | {1, 10, 100} | 0.438 [0.427, 0.449] | -463.503 (-37.4%) | +290.947 [+249.935, +335.643] (+23.5%) | 165 | 0.8 | 0.63 [0.58, 0.68] |
| Fitzpatrick | log-normal | 0.623 [0.607, 0.638] | -9.203 (-17.7%) | +3.287 [+2.540, +4.072] (+6.3%) | 149 | 0.9 | 0.74 [0.68, 0.80] |
| CIFAR-100 | {1, 2, 3} | 0.993 [0.993, 0.993] | -0.175 (-3.8%) | +0.218 [+0.202, +0.235] (+4.8%) (tie) | 193 | 0.5 | 0.44 [0.41, 0.46] |
| CIFAR-100 | {1, 3, 9} | 0.976 [0.975, 0.976] | -1.327 (-13.3%) | +2.023 [+1.880, +2.170] (+20.2%) | 198 | 0.5 | 0.39 [0.37, 0.42] |
| CIFAR-100 | {1, 10, 100} | 0.941 [0.940, 0.943] | -28.741 (-33.5%) | +98.845 [+91.843, +106.191] (+115.2%) | 199 | 0.3 | 0.23 [0.20, 0.26] |
| CIFAR-100 | log-normal | 0.966 [0.964, 0.967] | -0.733 (-19.1%) | +1.093 [+0.966, +1.228] (+28.5%) | 194 | 0.5 | 0.39 [0.34, 0.44] |

Percentages are Delta as a percent of the arm's mean THR cost. S_THR = mean(Base minus THR) / mean(Base minus Ratio with the exact table). Band crossover is the first tested rho whose simultaneous band lies above zero (sup-t band over the 11 levels, level 1 minus 0.05/12, Bonferroni over the 12 dataset and spread families). Break-even is where the mean Delta curve first reaches zero, linear between levels, with a percentile interval; a crossing existed in 2,000 of 2,000 resamples in every arm.

- Sealed target A-H1 met on all three datasets: THR keeps less of the gain under {1, 10, 100} than under {1, 2, 3}. Paired differences in S_THR: -0.277 [-0.284, -0.270] on Fitzpatrick Clean, -0.436 [-0.444, -0.429] on Fitzpatrick, -0.052 [-0.053, -0.050] on CIFAR-100. The {1, 2, 3} retained shares (0.937, 0.874, 0.993) are the upper end of a range that falls to 0.660, 0.438 and 0.941 at a 100-fold spread.
- Sealed secondary A-H2 met on all three: with every block re-drawn, Delta as a percent of THR cost is higher under {1, 10, 100}, by +29.9 [+25.5, +34.4], +22.1 [+19.1, +25.3] and +110.4 [+103.3, +117.2] percentage points.
- The wider the spread, the more an exact table saves and the more a wrong table costs. Under {1, 10, 100}, an exact table cuts the cost per set by 40.6%, 37.4% and 33.5% of THR's cost, and THR is cheaper once about 56%, 63% and 23% of blocks are re-drawn (break-even rho 0.56, 0.63, 0.23). Under {1, 2, 3} the break-even points are 0.84, 0.78 and 0.44.
- Tie verdicts: under {1, 2, 3}, every rho 1 cell lies inside the tie margin, on all three datasets, and all 11 CIFAR-100 levels do. Under {1, 3, 9}, {1, 10, 100} and log-normal, no rho 1 cell lies inside it, so THR is cheaper beyond the margin there.
- Three pointwise crossovers sit on a resampling boundary: the second implementation's own resampling stream moves Fitzpatrick Clean {1, 2, 3} from 1.0 to 0.9, Fitzpatrick Clean {1, 3, 9} from 0.9 to 0.8 and Fitzpatrick log-normal from 0.9 to 0.8. Every band crossover and every tie verdict agrees between the two streams, so the band crossovers above are the ones to quote.
- These crossovers and break-even points are sensitivity boundaries on the tested grid. A user cannot observe rho, so they are not a rule for when to trust a given table.
- Coverage: the paired Ratio-minus-THR coverage difference has an interval inside [-0.0025, +0.0022] at every level of every arm. Ratio's mean coverage is 0.8967 to 0.9006.
- Systematic bias (all assumed costs scaled by 0.5, 0.75, 1.5 or 2.0 at rho 0): Ratio sets were unchanged on 200 of 200 units in every arm. This follows from the definition of the Ratio score (scaling every cost scales the score and its quantile alike), so it is a check, not evidence. Only Penalized changes under scaling, because it re-selects lambda.
- Penalized with the extended lambda grid {0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.1, 1, 10}: the pick never sat at the grid edge (0 or 10), except 1 to 8 of 200 units at each level of the CIFAR-100 log-normal arm, under the sealed 5% rule. On Fitzpatrick with {1, 2, 3} it picked 1e-4 in 194 of 200 units with an exact table, and its cost minus THR was +0.029 [-0.080, +0.143], an interval that contains zero. On Fitzpatrick Clean and CIFAR-100 with {1, 2, 3}, Penalized stayed dearer than THR at every level (lowest interval bound +0.620 and +1.242).

## The sealed {1, 2, 3} study (PROTOCOL.md)

This is the original locally hash-sealed endpoint, with rho in {0, 0.25, 0.5, 1}. At rho, the first round(rho x B) blocks of the unit's block order are re-drawn, with Python round(), which rounds half to even: 0, 2, 5 and 10 of 10 blocks on the Fitzpatrick sets, 0, 5, 10 and 20 of 20 on CIFAR-100. At rho 1 the share of block costs that actually changed was 0.674, 0.669 and 0.668. The sealed intervals used 2,000 resamples.

| Dataset | rho 0 (exact) | rho 0.25 | rho 0.5 | rho 1 |
|---|---|---|---|---|
| Fitzpatrick Clean | -1.048 [-1.122, -0.975] | -0.834 [-0.914, -0.750] | -0.455 [-0.534, -0.372] | +0.223 [+0.128, +0.316] |
| Fitzpatrick | -2.816 [-2.981, -2.657] | -2.175 [-2.357, -1.983] | -1.015 [-1.209, -0.811] | +0.943 [+0.723, +1.163] |
| CIFAR-100 | -0.175 [-0.182, -0.168] | -0.076 [-0.087, -0.066] | +0.028 [+0.015, +0.041] | +0.218 [+0.202, +0.235] |

As a percent of THR cost (post hoc, 10,000 resamples): rho 0 -5.3%, -4.2%, -3.8%; rho 1 +1.1%, +1.4%, +4.8%.

Units where Ratio was cheaper versus THR cheaper, out of 200: at rho 0, 194/6, 199/1 and 200/0; at rho 1, 77/123, 53/147 and 7/193.

- Signs: with an exact table, Ratio is cheaper than THR on all three datasets, and the intervals exclude zero. With every block re-drawn, THR is cheaper on all three, with intervals above zero. The first tested rho with an interval above zero is 1 on both Fitzpatrick sets and 0.5 on CIFAR-100.
- Size against the sealed tie margin (0.702, 1.735 and 0.584 cost units): only the two Fitzpatrick sets at rho 0 and 0.25 clear it. Every rho 1 interval and every CIFAR-100 interval lies inside it. Under these costs THR's advantage at rho 1 is a tie by the sealed rule, and so is the whole CIFAR-100 row.
- The three sealed hypotheses were met as sealed (H1 THR share at least 0.5; H2 the sign of Delta at rho 0 and rho 1 with intervals excluding zero, plus the discordant-pair floor; H3 Delta non-decreasing in rho). H3 on CIFAR-100 is a weak test: the whole Delta range there (0.393) is smaller than the 0.584 margin.
- Coverage: the paired Ratio-minus-THR coverage difference (post hoc, 10,000 resamples) has an interval inside [-0.0011, +0.0008] at every sealed rho on every dataset.

## Control beside it

THR keeps most of the paper's gain over APS when costs come from {1, 2, 3}: 0.937 [0.932, 0.941] on Fitzpatrick Clean, 0.874 [0.867, 0.881] on Fitzpatrick and 0.993 [0.993, 0.993] on CIFAR-100. Mean true cost per set with an exact table: Base 35.113, THR 19.647, Ratio 18.598 (Fitzpatrick Clean); Base 86.749, THR 67.163, Ratio 64.347 (Fitzpatrick); Base 29.203, THR 4.597, Ratio 4.422 (CIFAR-100). Under these costs most of the drop from Base to Ratio comes from the change of score family (APS to a threshold on p-hat), which THR shares, and the cost table accounts for the remaining 6.3%, 12.6% and 0.7%. These shares hold for costs drawn from {1, 2, 3}; the cost-spread sweep above shows how they fall as the spread widens.

Penalized Conformal, the paper's other method, on the sealed lambda grid {0.001, 0.01, 0.1, 1, 10}: it costs more than THR at every sealed rho on every dataset, with exact costs by +0.708 [+0.627, +0.793], +6.063 [+5.797, +6.338] and +1.268 [+1.242, +1.296] (THR cheaper in 183, 200 and 200 of 200 units). Its pick sat at 0.001, the lower edge of that grid, in 1,599 of 1,600 Fitzpatrick cells and at 0.1 in all 800 CIFAR-100 cells. This comparison holds for that grid only: with the extended grid, Penalized on Fitzpatrick moves to within an interval of THR (above).

## Reproduction of the paper's Table 4

This is a code-equivalent replay that is consistent with Table 4, not a reproduction of it. The replay was first checked against the authors' unmodified main.py on a small configuration: they agreed in 12 of 12 cells, maximum difference 0.0. It then ran the separable branch of the authors' loop on the released outputs (seed 42, 10 trials, median of trial means). The configuration behind the paper's tables is not in the repository, which ships n_trials 1 and lambdas [0, 0.01] and has no table script, so several candidate configurations were scored and the closest was chosen per dataset: C2 (the shipped grid) for both Fitzpatrick sets and C5 (lambdas [0, 0.001, 0.01, 0.1, 1, 10]) for CIFAR-100.

| Dataset | Base | Penalized | Ratio |
|---|---|---|---|
| Fitzpatrick Clean, ours vs paper | 31.450 vs 34.356 | 21.315 vs 22.257 | 17.433 vs 17.481 |
| Fitzpatrick, ours vs paper | 86.923 vs 86.373 | 77.235 vs 72.986 | 61.038 vs 60.805 |
| CIFAR-100, ours vs paper | 29.718 vs 29.146 | 6.853 vs 6.915 | 4.531 vs 4.442 |

All nine lie inside the paper's printed spread, and none matches to 3 decimals. The paper does not define its parenthesis, and the spread is wide: it admits up to 18.6% (11.300 on 60.805). One configuration for all nine cells, the shipped grid (C2 on Fitzpatrick, C6 on CIFAR-100: 27.427, 7.132, 4.271), also keeps all nine inside the spread. The Fitzpatrick rows come from the pre-seal development replay; the CIFAR-100 rows come from the sealed run.

## What failed or differs

- No exact Table 4 match on any dataset; the authors' configuration is unknown.
- A score cache in the released loop. Calibration scores are recomputed only when lambda, alpha or the method changes, while every trial draws new block costs. If the tables were made with n_trials above 1 in one invocation, then in 9 of 10 trials of every Penalized and Ratio cell the threshold was calibrated with trial 0's costs. The shipped config has n_trials 1, where this does not arise, so whether it affected the published tables depends on how they were run, which is a question for the authors. In our 10-trial replay, per-trial test coverage of Penalized at lambda 0.01 on Fitzpatrick Clean ranges from 0.858 to 0.952, against 0.885 to 0.909 for Base; recomputing scores every trial narrows it to 0.888 to 0.920. Base is unaffected because its score ignores costs. Neither the sealed study nor the amendment uses this loop.
- The paper text gives costs as {i/4}; the code draws {1, 2, 3} per label block, and the code matches the tables.
- Table 4's "optimal lambda" entries are not the row minima of Table 7 on any of the five datasets. In our CIFAR-100 replay the lowest Penalized median is at lambda 0.1 (6.277), while Table 4 prints the lambda 0.01 value.
- The released Fitzpatrick Clean labels have 48 classes; Table 3 says 49.
- One seeded generator advances through every cell of the authors' loop, so methods are compared on different splits and cost draws. The sealed study and the amendment pair them inside each unit instead.
- The Ratio quantile convention (level ceil((n+1) alpha) / n, numpy method "higher", the authors' own) puts the threshold at rank 302 of 3,000, 602 of 6,000 and 2,502 of 25,000 calibration scores. Under exchangeability that gives marginal coverage of 0.89937, 0.89968 and 0.89992, just under the 0.9 target. The gap is too small to change the cost comparison. It does mean the 0.9 guarantee cannot be quoted as is.

## Checks on these numbers

- AMENDMENT-1: the {1, 2, 3} arm equals the sealed run at the shared levels on 200 of 200 units per dataset (maximum difference 0.0). A second implementation, written without importing the study code, rebuilt all 600 units from the released arrays (351,200 unit-file values, 0 mismatched), passed 77 of 77 checks and rejected 16 of 16 planted corruptions. A clean rerun in a fresh environment matched all 357,556 output values (unit files plus summary) to within 1e-12, and all four output files were byte-identical.
- Sealed study: a clean rerun in a fresh environment matched 51,120 of 51,120 values to within 1e-12, and the extension output files were byte-identical between the two runs. A second implementation passed 46 of 46 checks and rejected 10 of 10 planted corruptions. Post hoc, with 10,000 resamples instead of the sealed 2,000, every interval kept its sign.

## Limits

- Synthetic costs, one cost per label block. Costs that vary inside a block, and a single badly underpriced block, were not tested. Uniform scaling was tested but cannot move Ratio, by definition.
- Table errors are independent re-draws from the same spread. The break-even points describe this error model on the tested grid; rho is not observable in practice.
- One classifier per dataset (the released EfficientNet-B0 outputs). Units resample splits and cost draws, not training, so the intervals are conditional on that classifier and those outputs.
- Three of the paper's five datasets; ImageNet and iNaturalist were not downloaded, and the greedy non-separable methods were not run.
- The tie margin is 2% of APS cost, the paper's reference point. Against THR's own cost the same differences are larger, which is why the percentages are reported too.
- Penalized picks lambda on the validation fold using thresholds fitted on the calibration fold, so its coverage after selection is not guaranteed by construction; its measured mean coverage was 0.8978 to 0.9005 across the amendment's arms and levels.
- No result is split by Fitzpatrick skin type. The released files used here hold softmax outputs and one condition label per image (114 classes on Fitzpatrick, 48 on Fitzpatrick Clean) and no skin-type field, so the study says nothing about whether a wrong cost table costs one skin-type group more than another.
- S_THR intervals are pointwise 95% per dataset; the bands, not the S_THR intervals, carry the multiplicity adjustment.

## Unrun

- ImageNet and iNaturalist replays, and every non-separable (greedy) method: out of scope in both sealed documents; no command was written.
- Within-block cost variation and a single underpriced block: not designed; no command was written.
- The second implementation for the replay does not rebuild single replay trials from the softmax arrays; it recomputes every summary cell from the iteration files.
