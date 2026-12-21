# Exposure ledger

Everything looked at before the seal, so the reader can judge what the registered design could have been tuned on.

| Date | What was run | Data seen | Seeds or units | Output |
|---|---|---|---|---|
| 2026-12-09 | Authors' main.py vs replay equivalence | Fitzpatrick Clean released outputs | author seed 42, 2 trials | results/dev/author-equivalence/ |
| 2026-12-09 | Table 4 replay candidates C1 to C4 | Fitzpatrick and Fitzpatrick Clean released outputs, validation and test folds | author seed 42, 10 trials | results/dev/table4-replay/ |
| 2026-12-09 | Discriminating-power check for the stress test | Fitzpatrick Clean and Fitzpatrick released outputs | stress units 10000 to 10019 (development offset) per dataset | results/dev/discrimination/ |

Not seen before the seal: any CIFAR-100 output (labels were loaded once to check shapes and class count, no method was scored), and stress units 0 to 199 on any dataset (the evaluation cohort).

What the development slice showed and what changed because of it: the cost-blind threshold set (THR, the Ratio score with all costs equal) kept 0.941 (Fitzpatrick Clean) and 0.875 (Fitzpatrick) of the Base-to-Ratio gain with no costs at all, on 20 development units each. The pre-scout outcome, the share of the gain over Base that survives misspecification, therefore cannot by itself tell cost use apart from the switch from the APS score to a threshold score. THR was added as the control and the primary endpoint was written relative to it before the seal.
