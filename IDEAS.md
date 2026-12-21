# Ideas

## Candidates

1. Cost misspecification with a cost-blind control (chosen). Build sets with assumed block costs in which a fraction rho of blocks were re-drawn, score them with the true costs, and compare with Base (APS) and with THR (Ratio with all costs equal). Cheap on released outputs, ties to when a cost estimate is good enough to act on.
2. Fresh-score replay of Table 4. Recompute calibration scores every trial so that calibration and test use the same costs, and report how Table 4's Penalized and Ratio columns and their per-trial coverage move. A correction to the released loop, not a new question; kept as a secondary measure.
3. Paired comparison of the paper's methods. Give Base, Penalized and Ratio the same split and the same cost draw per unit so the interval measures the method and not the draw. Folded into candidate 1, which is paired by construction.
4. Lambda selection rule. Recover which rule produced Table 4's "optimal lambda" (validation minimum, test minimum, a fixed column) and its effect on the reported gain. Limited value: the replay already shows the Penalized column moves by more than its printed spread across configurations.
5. Probability miscalibration. The Ratio set is optimal when p-hat is the true conditional. Temperature-scale the released softmax outputs away from and toward calibration and measure the Ratio-minus-THR gap. A good second stress test, left for later because it changes p-hat rather than the cost table, which is the part of the method a user supplies.
6. Conditional coverage by cost block. Check whether Ratio meets coverage within expensive and cheap blocks separately, since it trades coverage across blocks by design. Diagnostic only; the paper already states its guarantee is marginal.

## Novelty check

Ten-minute search on 2026-12-09 (arXiv API; OpenAlex list of the 30 works citing the paper). Closest five, read at abstract level:

- arXiv:2502.02561, Decision Theoretic Foundations for Conformal Prediction (Kiyani, Pappas, Roth, Hassani): https://arxiv.org/abs/2502.02561
- arXiv:2602.00989, Optimal Decision-Making Based on Prediction Sets (Wang, Dobriban): https://arxiv.org/abs/2602.00989
- arXiv:2310.05921, Conformal Decision Theory (Lekeufack et al.): https://arxiv.org/abs/2310.05921
- arXiv:2510.07750, Calibrating Decision Robustness via Inverse Conformal Risk Control (Zhou, Zhu): https://arxiv.org/abs/2510.07750
- arXiv:2609.36532, Hierarchical Utility Calibration for Structured Multiclass Decisions (Futami, Huang, Takeuchi): https://arxiv.org/abs/2609.36532

None of the five abstracts mentions a misspecified cost or loss, and none compares the Ratio set against the equal-cost threshold set of Sadinle et al. (2019). The search did not read full texts, so a buried experiment of this kind cannot be ruled out.

## Chosen hypothesis

Mechanism. With exact costs the Ratio set {y : p(y|x) / c(y) >= t} is the cheapest set at the coverage level (Proposition 2). With assumed costs c-hat the set ranks labels by p / c-hat. When c-hat carries no information about c (rho = 1), the expected true cost of a set is the mean block cost times its size, and THR minimizes expected size at the coverage level (Sadinle et al. 2019), so Ratio with c-hat should cost more than THR. In between, each re-drawn block moves the ranking away from both optima. Most of the drop from APS to Ratio should come from the change of score family (APS adds labels by cumulative mass, the threshold score does not), which THR shares.

Predictions on the evaluation cohort (200 units per dataset, three datasets), stated so the outcomes can be told apart:

- H1: THR keeps most of the Base-to-Ratio gain: its retained share is at least 0.5 on each dataset.
- H2: Ratio minus THR in true cost is below zero at rho = 0 and above zero at rho = 1, with 95% intervals excluding zero, on each dataset.
- H3: the Ratio-minus-THR difference rises with rho (its mean at rho 0, 0.25, 0.5, 1 is non-decreasing).
- Coverage stays within 0.88 to 0.92 for every method and rho, since the score is exchangeable whatever costs it uses.

If H2 fails because Ratio stays cheaper at rho = 1, the mechanism is wrong and the cost table helps even when it is noise. If H1 fails, the paper's gain over APS depends on the costs and the fallback question has a different answer.
