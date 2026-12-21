# Claims

Every sentence and number meant for the website or the email. claims.json holds the same list with JSON pointers into the result files. private/scratch/build_claims.py resolved every pointer, checked that every display value appears in its sentence, and re-read 129 of the numbers from their pointers and matched them to the sentence after rounding. Labels follow the package evidence labels. Intervals are 95% conditional Monte Carlo intervals over resplits and cost draws of the released outputs of one classifier. Claims C20 to C30 come from AMENDMENT-1, the cost-spread sweep; C31 is post hoc.

## C1 (clean rerun)

With costs drawn from {1, 2, 3}, the cost-blind threshold set keeps 0.937, 0.874 and 0.993 of the cost reduction that the Separable Penalized Ratio set achieves over APS on Fitzpatrick Clean, Fitzpatrick and CIFAR-100 (200 paired units each; conditional Monte Carlo 95% intervals 0.932 to 0.941, 0.867 to 0.881, 0.993 to 0.993).

Evidence: `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/share_thr`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/share_thr`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/share_thr`, `results/rerun.json#/matched`

## C2 (clean rerun)

With exact costs, the Ratio set costs 1.048, 2.816 and 0.175 less per set than the threshold set (95% intervals -1.122 to -0.975, -2.981 to -2.657, -0.182 to -0.168), which is 5.3%, 4.2% and 3.8% of the threshold set's cost.

Evidence: `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/ratio_rho0.0`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/ratio_rho0.0`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/ratio_rho0.0`, `results/posthoc-fix1.json#/sealed/FitzpatrickClean/ratio/0.0/delta_pct_of_thr`, `results/posthoc-fix1.json#/sealed/Fitzpatrick/ratio/0.0/delta_pct_of_thr`, `results/posthoc-fix1.json#/sealed/CIFAR100/ratio/0.0/delta_pct_of_thr`

## C3 (clean rerun)

When every block cost is re-drawn (0.674, 0.669 and 0.668 of block costs actually change), the Ratio set costs 0.223, 0.943 and 0.218 more per set than the threshold set (95% intervals 0.128 to 0.316, 0.723 to 1.163, 0.202 to 0.235), or 1.1%, 1.4% and 4.8% of its cost; all three lie inside the sealed tie margin.

Evidence: `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/ratio_rho1.0`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/ratio_rho1.0`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/ratio_rho1.0`, `results/posthoc-summary.json#/datasets/FitzpatrickClean/blocks_changed_fraction/rho1.0`, `results/posthoc-summary.json#/datasets/Fitzpatrick/blocks_changed_fraction/rho1.0`, `results/posthoc-summary.json#/datasets/CIFAR100/blocks_changed_fraction/rho1.0`, `results/posthoc-fix1.json#/sealed/FitzpatrickClean/ratio/1.0/delta_pct_of_thr`, `results/posthoc-fix1.json#/sealed/Fitzpatrick/ratio/1.0/delta_pct_of_thr`, `results/posthoc-fix1.json#/sealed/CIFAR100/ratio/1.0/delta_pct_of_thr`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s123/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s123/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s123/levels/10/ratio/inside_tie_margin`

## C4 (clean rerun)

Out of 200 units, the Ratio set is cheaper than the threshold set in 194, 199 and 200 with exact costs, and the threshold set is cheaper in 123, 147 and 193 once every block is re-drawn.

Evidence: `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/ratio_rho0.0/units_method_cheaper_than_thr`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/ratio_rho0.0/units_method_cheaper_than_thr`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/ratio_rho0.0/units_method_cheaper_than_thr`, `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/ratio_rho1.0/units_thr_cheaper_than_method`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/ratio_rho1.0/units_thr_cheaper_than_method`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/ratio_rho1.0/units_thr_cheaper_than_method`

## C5 (clean rerun)

On the sealed grid, the first rho whose interval lies above zero is 1 on both Fitzpatrick sets and 0.5 on CIFAR-100 (+0.028, 95% interval 0.015 to 0.041), where rho is the share of blocks whose cost is re-drawn; by the sealed tie margin these differences are ties.

Evidence: `results/runs/extension-1/summary.json#/datasets/CIFAR100/ratio_rho0.5`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/ratio_rho0.5`, `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/ratio_rho0.5`, `results/extension-validation.json#/recomputed/hypotheses`, `results/posthoc-summary.json#/datasets/CIFAR100/ratio`

## C6 (actual local execution)

Against the sealed tie margin of 2% of the mean APS cost (0.702, 1.735 and 0.584 cost units), the Ratio set's advantage clears the margin only on the two Fitzpatrick sets at rho 0 and 0.25; every other Ratio-minus-threshold interval lies inside it.

Evidence: `results/posthoc-summary.json#/datasets/FitzpatrickClean/equivalence_margin`, `results/posthoc-summary.json#/datasets/Fitzpatrick/equivalence_margin`, `results/posthoc-summary.json#/datasets/CIFAR100/equivalence_margin`, `results/posthoc-summary.json#/datasets/FitzpatrickClean/ratio`, `results/posthoc-summary.json#/datasets/Fitzpatrick/ratio`, `results/posthoc-summary.json#/datasets/CIFAR100/ratio`

## C7 (clean rerun)

On the sealed lambda grid (0.001 to 10), Penalized Conformal costs more than the threshold set at every sealed rho on every dataset, including with exact costs (+0.708, +6.063 and +1.268 per set).

Evidence: `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/penalized_rho0.0/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/penalized_rho0.25/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/penalized_rho0.5/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/penalized_rho1.0/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/penalized_rho0.0/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/penalized_rho0.25/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/penalized_rho0.5/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/penalized_rho1.0/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/penalized_rho0.0/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/penalized_rho0.25/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/penalized_rho0.5/delta_vs_thr_ci95`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/penalized_rho1.0/delta_vs_thr_ci95`

## C8 (actual local execution)

Penalized Conformal picked lambda 0.001, the lowest value in the sealed grid, in 1,599 of 1,600 Fitzpatrick cells, and 0.1 in all 800 CIFAR-100 cells.

Evidence: `results/posthoc-summary.json#/datasets/FitzpatrickClean/penalized_lambda_counts`, `results/posthoc-summary.json#/datasets/Fitzpatrick/penalized_lambda_counts`, `results/posthoc-summary.json#/datasets/CIFAR100/penalized_lambda_counts`

## C9 (clean rerun)

Mean test coverage stayed between 0.897 and 0.900 for every method at every rho on every dataset, against a target of 0.9, and the paired Ratio-minus-threshold coverage difference has a 95% interval inside -0.0011 to +0.0008 at every sealed rho on every dataset.

Evidence: `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/mean_coverage`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/mean_coverage`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/mean_coverage`, `results/posthoc-fix1.json#/sealed/FitzpatrickClean/ratio`, `results/posthoc-fix1.json#/sealed/Fitzpatrick/ratio`, `results/posthoc-fix1.json#/sealed/CIFAR100/ratio`

## C10 (released-output replay)

A code-equivalent replay of the released outputs is consistent with Table 4 but does not reproduce it: with the closest candidate configuration chosen per dataset, all nine numbers fall inside the paper's printed spread and none matches to 3 decimals: Fitzpatrick Clean 31.450, 21.315, 17.433 against 34.356, 22.257, 17.481; Fitzpatrick 86.923, 77.235, 61.038 against 86.373, 72.986, 60.805; CIFAR-100 29.718, 6.853, 4.531 against 29.146, 6.915, 4.442.

Evidence: `results/dev/table4-replay/C2-summary.json#/cells/6/median_of_means`, `results/dev/table4-replay/C2-summary.json#/cells/7/median_of_means`, `results/dev/table4-replay/C2-summary.json#/cells/8/median_of_means`, `results/dev/table4-replay/C2-summary.json#/cells/0/median_of_means`, `results/dev/table4-replay/C2-summary.json#/cells/1/median_of_means`, `results/dev/table4-replay/C2-summary.json#/cells/2/median_of_means`, `results/runs/replay-cifar-1/C5-summary.json#/cells/0/median_of_means`, `results/runs/replay-cifar-1/C5-summary.json#/cells/2/median_of_means`, `results/runs/replay-cifar-1/C5-summary.json#/cells/6/median_of_means`, `BASELINE_FIDELITY.md`

## C11 (actual local execution)

Before any comparison with the paper, the replay matched the authors' unmodified main.py in 12 of 12 cells, maximum difference 0.0.

Evidence: `results/dev/author-equivalence/equivalence.json`

## C12 (authored diagnostic)

If the tables were made with n_trials above 1 in one invocation, the released loop's score cache calibrates 9 of 10 trials of every Penalized and Ratio cell on trial 0's costs; the shipped config has n_trials 1, where this does not arise.

Evidence: `results/dev/table4-replay/C2-summary.json#/cells/1/trials_with_stale_calibration_costs`, `BASELINE_FIDELITY.md`

## C13 (released-output replay)

In a 10-trial replay under that cache, per-trial coverage of Penalized at lambda 0.01 on Fitzpatrick Clean ranges from 0.858 to 0.952 (Base 0.885 to 0.909); recomputing scores every trial narrows it to 0.888 to 0.920.

Evidence: `results/dev/table4-replay/C2-iterations.jsonl`, `results/runs/replay-cifar-1/C2-fresh-summary.json`, `BASELINE_FIDELITY.md`

## C14 (clean rerun)

A clean rerun in a fresh environment reproduced 51,120 of 51,120 output values to within 1e-12.

Evidence: `results/rerun.json`

## C15 (separately implemented local validation)

A second implementation passed 46 of 46 checks and rejected 10 of 10 planted corruptions of the unit files.

Evidence: `results/extension-validation.json#/checks`, `results/extension-validation.json#/corruption_tests`

## C16 (actual local execution)

With 10,000 bootstrap resamples instead of the sealed 2,000, every interval keeps its sign.

Evidence: `results/posthoc-summary.json`, `results/runs/extension-1/summary.json`

## C17 (actual local execution)

Costs are synthetic, as in the paper: one cost per label block drawn from {1, 2, 3} in the sealed study; this is a stress test of the method, not a statement about real clinical costs.

Evidence: `PROTOCOL.md`, `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/n_units`

## C18 (clean rerun)

Mean true cost per set with exact costs: APS 35.113, threshold 19.647, Ratio 18.598 on Fitzpatrick Clean; APS 86.749, threshold 67.163, Ratio 64.347 on Fitzpatrick; APS 29.203, threshold 4.597, Ratio 4.422 on CIFAR-100.

Evidence: `results/runs/extension-1/summary.json#/datasets/FitzpatrickClean/mean_true_cost`, `results/runs/extension-1/summary.json#/datasets/Fitzpatrick/mean_true_cost`, `results/runs/extension-1/summary.json#/datasets/CIFAR100/mean_true_cost`

## C19 (actual local execution)

The labels fall into 10, 10 and 20 cost blocks on Fitzpatrick Clean, Fitzpatrick and CIFAR-100, and each unit draws one cost per block.

Evidence: `results/posthoc-summary.json#/datasets/FitzpatrickClean/n_blocks`, `results/posthoc-summary.json#/datasets/Fitzpatrick/n_blocks`, `results/posthoc-summary.json#/datasets/CIFAR100/n_blocks`

## C20 (clean rerun)

When block costs spread from 1 to 100 instead of 1 to 3, the threshold set keeps 0.660, 0.438 and 0.941 of the Ratio set's gain over APS instead of 0.937, 0.874 and 0.993; the paired differences are -0.277, -0.436 and -0.052 (95% intervals -0.284 to -0.270, -0.444 to -0.429, -0.053 to -0.050).

Evidence: `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s123/share_thr`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s1_10_100/share_thr`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s123/share_thr`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s1_10_100/share_thr`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s123/share_thr`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s1_10_100/share_thr`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/minus_s123/s1_10_100/share_thr`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/minus_s123/s1_10_100/share_thr`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/minus_s123/s1_10_100/share_thr`, `results/amendment-1-rerun.json#/matched`

## C21 (clean rerun)

Under costs {1, 3, 9} the threshold set keeps 0.822, 0.668 and 0.976 of that gain, and under log-normal costs 0.766, 0.623 and 0.966.

Evidence: `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s139/share_thr`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/lognormal/share_thr`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s139/share_thr`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/lognormal/share_thr`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s139/share_thr`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/lognormal/share_thr`

## C22 (clean rerun)

Under costs {1, 10, 100}, an exact table cuts the cost per set by 40.6%, 37.4% and 33.5% of the threshold set's cost, and with every block re-drawn the threshold set is cheaper by 31.1%, 23.5% and 115.2% of its cost, each interval outside the tie margin.

Evidence: `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s1_10_100/levels/0/ratio`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s1_10_100/levels/10/ratio`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s1_10_100/levels/0/ratio`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s1_10_100/levels/10/ratio`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s1_10_100/levels/0/ratio`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s1_10_100/levels/10/ratio`

## C23 (clean rerun)

With every block re-drawn, the threshold set is cheaper in 162, 165 and 199 of 200 units under costs {1, 10, 100}, against 123, 147 and 193 under {1, 2, 3}.

Evidence: `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s1_10_100/levels/10/ratio/units_thr_cheaper`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s1_10_100/levels/10/ratio/units_thr_cheaper`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s1_10_100/levels/10/ratio/units_thr_cheaper`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s123/levels/10/ratio/units_thr_cheaper`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s123/levels/10/ratio/units_thr_cheaper`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s123/levels/10/ratio/units_thr_cheaper`

## C24 (clean rerun)

On an 11-level grid of table error, the mean Ratio-minus-threshold curve reaches zero at rho 0.56, 0.63 and 0.23 under costs {1, 10, 100}, against 0.84, 0.78 and 0.44 under {1, 2, 3}, where rho is the share of blocks whose cost is re-drawn.

Evidence: `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s1_10_100/break_even_tenths`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s1_10_100/break_even_tenths`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s1_10_100/break_even_tenths`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s123/break_even_tenths`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s123/break_even_tenths`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s123/break_even_tenths`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s1_10_100/break_even_ci95`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s1_10_100/break_even_ci95`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s1_10_100/break_even_ci95`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s123/break_even_ci95`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s123/break_even_ci95`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s123/break_even_ci95`

## C25 (clean rerun)

With simultaneous bands over the 11 levels, the first level where the threshold set is cheaper is rho 1.0, 0.9 and 0.5 under costs {1, 2, 3} and 0.7, 0.8 and 0.3 under {1, 10, 100}.

Evidence: `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s123/crossover_band`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s123/crossover_band`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s123/crossover_band`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s1_10_100/crossover_band`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s1_10_100/crossover_band`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s1_10_100/crossover_band`, `results/amendment-1-validation.json#/resampling_sensitive_verdicts`

## C26 (clean rerun)

Under costs {1, 2, 3} every difference with all blocks re-drawn lies inside the tie margin; under {1, 3, 9}, {1, 10, 100} and log-normal costs none does.

Evidence: `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s123/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s123/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s123/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s139/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s139/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s139/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s1_10_100/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s1_10_100/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s1_10_100/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/lognormal/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/lognormal/levels/10/ratio/inside_tie_margin`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/lognormal/levels/10/ratio/inside_tie_margin`

## C27 (clean rerun)

With an extended lambda grid down to 1e-4, Penalized Conformal on Fitzpatrick with exact {1, 2, 3} costs is within +0.029 of the threshold set (95% interval -0.080 to +0.143).

Evidence: `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s123/levels/0/penalized`

## C28 (clean rerun)

Scaling every assumed cost by 0.5 to 2.0 leaves the Ratio set unchanged on 200 of 200 units, which follows from the definition of its score and is a check, not evidence.

Evidence: `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s123/scales`, `results/runs/amendment-1/summary.json#/datasets/FitzpatrickClean/arms/s1_10_100/scales`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s123/scales`, `results/runs/amendment-1/summary.json#/datasets/Fitzpatrick/arms/s1_10_100/scales`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s123/scales`, `results/runs/amendment-1/summary.json#/datasets/CIFAR100/arms/s1_10_100/scales`

## C29 (separately implemented local validation)

For the cost-spread sweep, a second implementation rebuilt all 600 units from the released arrays (351,200 unit-file values, 0 mismatched), passed 77 of 77 checks and rejected 16 of 16 planted corruptions.

Evidence: `results/amendment-1-validation.json#/n_unit_leaves_rebuilt`, `results/amendment-1-validation.json#/n_checks_ok`, `results/amendment-1-validation.json#/corruption_tests`, `results/amendment-1-validation.json#/passed`

## C30 (clean rerun)

A clean rerun of the cost-spread sweep in a fresh environment matched 357,556 of 357,556 output values to within 1e-12.

Evidence: `results/amendment-1-rerun.json#/n_leaves_compared`, `results/amendment-1-rerun.json#/matched`

## C31 (actual local execution)

The authors' Ratio quantile rule puts the threshold at rank 302 of 3,000 calibration scores on Fitzpatrick Clean, which gives marginal coverage of 0.89937 rather than 0.9 (0.89968 and 0.89992 at 6,000 and 25,000 scores).

Evidence: `results/posthoc-fix1.json#/sealed/FitzpatrickClean/quantile_convention`, `results/posthoc-fix1.json#/sealed/Fitzpatrick/quantile_convention`, `results/posthoc-fix1.json#/sealed/CIFAR100/quantile_convention`

## C32 (released-output replay)

One configuration for all nine cells, the shipped lambda grid, also keeps every Table 4 number inside the printed spread; on CIFAR-100 it gives 27.427, 7.132 and 4.271.

Evidence: `results/runs/replay-cifar-1/C6-summary.json#/cells/0/median_of_means`, `results/runs/replay-cifar-1/C6-summary.json#/cells/1/median_of_means`, `results/runs/replay-cifar-1/C6-summary.json#/cells/2/median_of_means`, `BASELINE_FIDELITY.md`
