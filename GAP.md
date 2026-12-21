# Gap

Paper: Cortes-Gomez, Patiño, Byun, Wu, Horvitz, Wilder, "Utility-Directed Conformal Prediction: A Decision-Aware Framework for Actionable Uncertainty Quantification", ICLR 2025, arXiv:2410.01767v2.

## Demonstrated

- Two ways to build conformal prediction sets that keep marginal coverage (1 - alpha = 0.9) while lowering a user-supplied set cost: Penalized Conformal (the APS score plus lambda times the running cost, lambda tuned on a validation fold) and, for separable costs, the hyperparameter-free Separable Penalized Ratio (keep labels whose p-hat(y|x) / cost(y) clears a conformal threshold; Proposition 2 shows this is optimal when p-hat is the true conditional).
- Data: EfficientNet-B0 softmax outputs on CIFAR-100, ImageNet, iNaturalist, Fitzpatrick and Fitzpatrick Clean. Separable costs are synthetic: each block of labels gets a cost drawn from {1, 2, 3} in the code (the text says {i/4}).
- Table 4: Ratio lowers the mean set cost against Base Conformal (APS) by 84.8% on CIFAR-100, 49.1% on Fitzpatrick Clean and 29.6% on Fitzpatrick (median of means over 10 runs).
- Assumption throughout: the cost function given to the method is the cost the user will pay. The paper never varies it.

## Reproducible here

- The released softmax outputs and labels (MIT, Hugging Face revision fe7136c) let Table 4 be recomputed without retraining. A replay of the authors' loop matches their unmodified code exactly on a small configuration, and on Fitzpatrick and Fitzpatrick Clean it lands inside the printed spread of all six Table 4 numbers, not exactly (BASELINE_FIDELITY.md).
- CIFAR-100 runs at full size on this laptop (50,000 x 100 array); ImageNet and iNaturalist are not downloaded, and the greedy non-separable methods are out of scope (about 12 hours for ImageNet per the README).

## Weakness

1. Costs are assumed exact. In practice a cost table is an estimate (a clinician's guess at the harm of each diagnosis group, a planner's guess at the price of each memory tier). How much of the gain survives a wrong table, and when a user should stop trusting it, is not studied.
2. The comparison point is APS. The paper cites Sadinle et al. (2019) for the equal-cost case (body.tex line 117) but never runs that set, the cost-blind threshold set (THR), as a baseline. THR needs no costs. If THR already captures most of the gain over APS, the cost table adds only the remainder, and a misspecified table can lose it.
3. In the released loop, calibration scores are cached across trials while each trial draws new costs, so 9 of 10 trials of every Penalized and Ratio cell calibrate on trial 0's costs (found in this replay; see BASELINE_FIDELITY.md).
4. Methods are compared on different splits and cost draws (one generator advances through every cell), so differences between columns mix method and draw.
5. Table 4's "optimal lambda" entries are not the row minima of Table 7, and no script records how lambda was chosen.

## Prior work

Searched on 2026-12-09: arXiv API queries on conformal prediction with cost, utility, decision, misspecification and cost-sensitive terms, plus the 30 works OpenAlex lists as citing the paper (W4403852112). Read at abstract level; full texts not read.

- Kiyani, Pappas, Roth, Hassani, arXiv:2502.02561: prediction sets as the right object for risk-averse agents, max-min action policy. Costs and utilities are taken as known.
- Wang and Dobriban, arXiv:2602.00989: risk-optimal conformal sets against a worst-case distribution consistent with coverage. The loss is known.
- Lekeufack et al., arXiv:2310.05921 (Conformal Decision Theory): calibrates decisions directly on realized loss; a different route around needing a model of costs, not a test of a wrong cost table.
- Zhou and Zhu, arXiv:2510.07750: traces the miscoverage-regret frontier for robust predict-then-optimize policies; misspecification of the decision cost is not the question.
- Futami, Huang, Takeuchi, arXiv:2609.36532: utility calibration over label hierarchies; it audits a given utility rather than asking what happens when the utility is wrong.

None of the abstracts read studies sets built with one cost table and scored with another, and none compares the paper's Ratio set with the cost-blind threshold set. This is a statement about abstracts, not full texts.

## Outcomes

- Useful: on the evaluation cohort, a clear crossover. With exact costs Ratio is cheaper than THR (interval below zero), and from some misspecification level on it is dearer (interval above zero). That gives a user a rule for when to trust the table and when to fall back to THR, plus a measured share of the paper's gain that needs no costs.
- Tie: the Ratio-minus-THR difference sits inside the equivalence margin at every rho, meaning the cost table neither helps nor hurts at the scale tested.
- Failure: Ratio stays cheaper than THR even with fully re-drawn costs on all three datasets (the mechanism below is wrong), or the intervals are too wide to sign any difference.
