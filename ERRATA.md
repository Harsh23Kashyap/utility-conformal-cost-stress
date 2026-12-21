# Errata

Sealed files (PROTOCOL.md, AMENDMENT-1.md) and first records are never edited. The sentences below are corrected here instead, after a review of the package on 14 Dec 2026. FINDINGS.md, CLAIMS.md and claims.json already use the corrected wording.

## PROTOCOL.md (sealed in results/freeze.json)

- Hypotheses, Mechanism: "THR minimizes expected set size at the coverage level (Sadinle et al. 2019)." Correction: THR minimizes expected set size when the true conditional probabilities are known (Sadinle, Lei and Wasserman, arXiv:1609.00451, Theorem 1). A fitted classifier does not give them, so on these outputs THR is an equally informed control, not a size-optimal set.
- Control: "THR is the strongest equally informed control". Correction: drop "strongest". THR is the equal-cost set of Sadinle et al. that the paper cites, with the same classifier outputs, calibration fold and coverage target as Ratio, and no cost table. No claim is made that no stronger cost-blind control exists.
- Methods: "the first round(rho x B) blocks". Correction: the code uses Python round(), which rounds half to even, so rho 0.25 re-draws 2 of 10 blocks on the Fitzpatrick sets (round(2.5) is 2) and 5 of 20 on CIFAR-100. At rho 1 the share of block costs that actually changed was 0.674, 0.669 and 0.668, because a re-draw can land on the old value.
- Analysis plan: the 95% intervals are conditional Monte Carlo intervals over resplits and cost draws of one fixed set of released outputs from one classifier. They are not intervals for new data or a new classifier.
- Methods, Ratio quantile: the sealed convention (level ceil((n+1) alpha) / n, method "higher", the authors' own) gives marginal coverage of 0.89937, 0.89968 and 0.89992 at 3,000, 6,000 and 25,000 calibration scores, just under the 0.9 target (results/posthoc-fix1.json).

## GAP.md (first record)

- Outcomes, Useful: "That gives a user a rule for when to trust the table and when to fall back to THR". Withdrawn. A user cannot observe rho, so a crossover on the tested grid is a sensitivity boundary, not a rule.

## FINDINGS.md before fix round 1 (replaced in full on 14 Dec)

- "Once every block is re-drawn, THR beats Ratio on all three." Under costs {1, 2, 3} every rho 1 interval lies inside the sealed tie margin, so this is a tie by the sealed rule. The signs are clear, but no cell there counts as a win.
- "none of these cost differences comes from giving up coverage". Replaced by the paired Ratio-minus-THR coverage difference, whose 95% interval lies inside [-0.0011, +0.0008] at every sealed rho on every dataset.
- "Penalized Conformal ... costs more than THR at every rho on every dataset". This holds on the sealed lambda grid {0.001, 0.01, 0.1, 1, 10} only. With the AMENDMENT-1 grid down to 1e-4, Penalized on Fitzpatrick with exact {1, 2, 3} costs is +0.029 [-0.080, +0.143] against THR.
- The Table 4 section called the replay a reproduction within tolerance. It is a code-equivalent replay that is consistent with Table 4, not a reproduction, with the closest candidate configuration chosen per dataset.
- The score-cache finding was stated without its condition. It applies only if the tables were made with n_trials above 1 in one invocation; the shipped config has n_trials 1.
