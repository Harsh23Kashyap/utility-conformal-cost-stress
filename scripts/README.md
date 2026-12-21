# scripts

- `run_sealed.py launch <step> <run_name>`: checks the seal, then runs a registered step (`extension` or `replay-cifar`) in a child process and writes results/runs/<run_name>/ with a receipt. It refuses an existing run name.
- `replay_table4.py`: Table 4 replay configurations used before and after the seal.
- `author_equivalence.py` and `author_main_shim.py`: run the authors' unmodified main.py (wandb and dotenv stubbed) beside the replay on a small configuration.
- `dev_discrimination.py`: discriminating-power check on development seeds outside the evaluation cohort, run before the seal.
- `run_amendment.py launch <run_name>`: checks both seals, then runs the AMENDMENT-1 sweep in a child process and writes results/runs/<run_name>/ with a receipt (about 11 to 13 minutes on an M4 Pro). It refuses an existing run name.
- `posthoc_fix1.py results/runs/extension-1 results/runs/amendment-1 <out.json>`: post hoc, not sealed: paired Ratio-minus-THR coverage differences, Delta as a percent of THR cost, the blocks re-drawn under round(), and the quantile-convention coverage (writes results/posthoc-fix1.json, under a second).
- `posthoc_summary.py <run_dir> <out.json>`: post hoc, not registered: 10,000-resample intervals, lambda picks, the 2% margin and the share of block costs a re-draw changed.

- `fetch_inputs.py`: downloads the nine released input files into the shared cache folder if missing and checks every sha256 (standard library only).

All but `posthoc_summary.py`, `posthoc_fix1.py` and `fetch_inputs.py` are sealed (run_amendment.py in results/freeze-amendment-1.json, the rest in results/freeze.json). Run them with environment/.venv/bin/python.
