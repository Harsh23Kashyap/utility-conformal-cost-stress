# Cost errors in utility-directed conformal prediction

[Open the website](https://harsh-conformal-costs.dhruv249983.chatgpt.site) · [Browse the source](https://github.com/Harsh23Kashyap/utility-conformal-cost-stress)

**Project guide:** [Results and limitations](FINDINGS.md) · [Study plan](PROTOCOL.md) · [Website setup](website/README.md) · [Release notes](SOURCE_RELEASE_NOTES.md)

A replay and stress test of "Utility-Directed Conformal Prediction: A Decision-Aware Framework for Actionable Uncertainty Quantification" (Cortes-Gomez, Patino, Byun, Wu, Horvitz, Wilder; ICLR 2025; arXiv:2410.01767v2), run on the authors' released EfficientNet-B0 softmax outputs.

## Question

The paper's Separable Penalized Ratio set (Ratio) is the cheapest 90%-coverage set when the cost table is exact. How much of its gain over APS does the cost-blind threshold set (THR, Sadinle, Lei and Wasserman 2019, which the paper cites but does not run) get without any costs, and how does the value of an exact table change as costs spread wider?

## Finding

200 paired units per dataset; a unit is one fresh split and one fresh cost draw, with every method paired inside it. Intervals are 95% conditional Monte Carlo intervals over resplits and cost draws of the one set of released outputs (percentile bootstrap over units), not intervals for new data or a new classifier. Costs are synthetic, one per label block, as in the paper.

Share of Ratio's gain over APS that THR keeps (S_THR), and Ratio minus THR cost per set with every block re-drawn, as a percent of THR's cost:

| Dataset | S_THR, costs {1, 2, 3} | S_THR, costs {1, 10, 100} | Every block re-drawn, {1, 2, 3} | Every block re-drawn, {1, 10, 100} |
|---|---|---|---|---|
| Fitzpatrick Clean | 0.937 [0.932, 0.941] | 0.660 [0.650, 0.669] | +1.1% (tie) | +31.1% |
| Fitzpatrick | 0.874 [0.867, 0.881] | 0.438 [0.427, 0.449] | +1.4% (tie) | +23.5% |
| CIFAR-100 | 0.993 [0.993, 0.993] | 0.941 [0.940, 0.943] | +4.8% (tie) | +115.2% |

- Under {1, 10, 100}, an exact table cuts the cost per set by 40.6%, 37.4% and 33.5% of THR's cost; under {1, 2, 3}, by 5.3%, 4.2% and 3.8%.
- The mean advantage reaches zero once 0.56, 0.63 and 0.23 of blocks are re-drawn under {1, 10, 100}, against 0.84, 0.78 and 0.44 under {1, 2, 3}. These are sensitivity boundaries on an 11-level grid; a user cannot observe the share of wrong entries.
- "Tie" means the whole interval lies inside the sealed margin of 2% of the mean APS cost. Under {1, 2, 3} every fully re-drawn cell is a tie; under {1, 3, 9}, {1, 10, 100} and log-normal costs none is.
- The paired Ratio-minus-THR coverage difference has an interval inside [-0.0025, +0.0022] at every level of every arm.
- Scaling every assumed cost by 0.5 to 2.0 leaves Ratio unchanged on 200 of 200 units. That follows from the definition of its score, so it is a check, not evidence.

The cost-spread sweep is AMENDMENT-1.md, sealed before it ran; the first sealed study (PROTOCOL.md, costs {1, 2, 3} only) is reported beside it. Full numbers, the {1, 3, 9} and log-normal arms, Penalized Conformal and the limits are in FINDINGS.md. Every display number is traced to its result file in CLAIMS.md and claims.json. Corrections to sealed sentences are in ERRATA.md.

## What was reproduced, extended and built

- Replayed (`released-output replay`): Table 4, separable loss. A code-equivalent replay is consistent with Table 4 but does not reproduce it: with the closest candidate configuration chosen per dataset, all nine numbers fall inside the printed spread and none matches to 3 decimals (BASELINE_FIDELITY.md). The replay equals the authors' unmodified main.py on 12 of 12 cells of a small configuration.
- Extended (`clean rerun`): the sealed {1, 2, 3} cost-error study and the AMENDMENT-1 cost-spread sweep (4 spreads by 11 table-error levels, a uniform-scale arm, and a Penalized lambda grid from 0 to 10).
- Checked (`separately implemented local validation`): a second implementation in validate/ for each run. For the sweep it rebuilt all 600 units from the released arrays (351,200 unit-file values, 0 mismatched), passed 77 of 77 checks and rejected 16 of 16 planted corruptions. Clean reruns in fresh environments matched 51,120 of 51,120 and 357,556 of 357,556 output values to within 1e-12.
- Website (`locally QA checked`): a static page with the replay, the cost-spread sweep, the sealed study and an inspector for the 600 paired units, with a downloadable unit record and a checker for it.

## Install and run

Python 3.12 and uv. Inputs are about 25 MB from the authors' Hugging Face dataset; `python3 scripts/fetch_inputs.py` downloads them and checks the sha256 table in environment/README.md.

```
python3 scripts/fetch_inputs.py
cd environment && uv sync --python 3.12 --frozen && cd ..
environment/.venv/bin/python -B -m pytest -q -p no:cacheprovider tests
environment/.venv/bin/python -B scripts/run_sealed.py launch extension <new-run-name>
environment/.venv/bin/python -B scripts/run_amendment.py launch <new-run-name>
environment/.venv/bin/python -B validate/validate_amendment.py results/runs/<new-run-name> <out.json>
python3 validate/compare_rerun.py <out.json> results/runs/amendment-1:results/runs/<new-run-name>
```

On an Apple M4 Pro the sealed study takes about 7 minutes and the sweep about 11 to 13 minutes. Each code folder has its own README.

Website:

```
cd website && npm ci && npm run build && npm run check && npm run preview
```

## Evidence labels

`released-output replay` for the Table 4 numbers, `clean rerun` for the sealed study and the sweep, `separately implemented local validation` for validate/, `actual local execution` for the post hoc summaries, `locally QA checked` for the site, [public website](https://harsh-conformal-costs.dhruv249983.chatgpt.site) for the hosted copy.

## Limits

- Synthetic costs, one per label block. Costs that vary inside a block and a single badly underpriced block were not tested.
- Table errors are independent re-draws from the same spread; the break-even points describe that error model on the tested grid.
- One released classifier per dataset; the intervals leave out training variance.
- Three of the paper's five datasets; the greedy non-separable methods were not run.
- The authors' Ratio quantile rule gives marginal coverage of 0.89937 on 3,000 calibration scores, just under the 0.9 target.
- The Table 4 replay is consistent within the printed spread, not exact; the authors' table configuration is not in their repository.

## Licenses and credits

Our code: MIT (LICENSE). Upstream code and released outputs: MIT (github.com/cmpatino/utility_driven_prediction; huggingface.co/datasets/cmpatino/utility_driven_prediction, revision fe7136c). Fonts, icons and design tools: THIRD_PARTY_NOTICES.md. Data terms: DATA_AND_LICENSES.md.

This is an independent study, not affiliated with or endorsed by the paper's authors or their institutions.

## Running the scripts from this repository

The scripts import one helper module, prt.integrity (file hashes and run receipts), which is included in vendor/prt/. Run them from the repository root with PYTHONPATH=vendor, for example `PYTHONPATH=vendor python3 -B scripts/<script>.py`. Where a command above sets PYTHONPATH=../../toolkit, use PYTHONPATH=vendor instead.

## Publication copy

Read SOURCE_RELEASE_NOTES.md for omitted execution receipts, workstation-path substitutions and the scope of the saved-result projection checks.
