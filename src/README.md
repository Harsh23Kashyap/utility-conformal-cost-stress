# src

`udcp/` is the study code. replay.py and stress.py are sealed in results/freeze.json; spread.py is sealed in results/freeze-amendment-1.json.

- `udcp/replay.py`: replay of the separable branch of the authors' loop (seeded draws, loop order and score cache as in their main.py), plus a fresh-score variant that recomputes calibration scores every trial.
- `udcp/stress.py`: the cost-error extension: paired units, assumed and true block costs, the APS, THR, Penalized and Ratio sets, and the bootstrap summary.
- `udcp/spread.py`: the AMENDMENT-1 cost-spread sweep: the four cost spreads, the 11 table-error levels, the uniform-scale arm, the extended Penalized lambda grid and the simultaneous bands.

Do not edit these files; a change breaks the seal (`python3 -m prt check-seal .` from the package folder, toolkit on PYTHONPATH).
