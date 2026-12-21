# validate

A second implementation, written from PROTOCOL.md and the paper without importing src/udcp or scripts/.

- `validate_extension.py <run_dir> <out.json>`: rebuilds units from the released softmax arrays, recomputes every summary value and the hypotheses, and runs 10 planted corruptions that must each be rejected (results/extension-validation.json: 46 of 46 checks, 10 of 10 rejected).
- `validate_replay.py <run_dir> <out.json>`: recomputes every replay summary cell from the iteration files (results/replay-cifar-validation.json: 8 of 8 planted corruptions rejected).
- `validate_amendment.py <run_dir> <out.json>`: second implementation for AMENDMENT-1.md. Rebuilds all 600 units (every spread, table-error level, scale, method and lambda pick) from the released arrays, recomputes every summary.json value with its own resampling stream, checks both seals, and runs 16 planted corruptions (results/amendment-1-validation.json: 77 of 77 checks, 16 of 16 rejected). numpy only; 8 worker processes, about 160 s.
- `compare_rerun.py <out.json> <first>:<rerun> ... [--meta <json>]`: compares every leaf of every output between run pairs, wall-clock fields excluded (results/rerun.json: 51,120 of 51,120 within 1e-12; results/amendment-1-rerun.json: 357,556 of 357,556, byte-identical). `--meta` replaces the record's label, environment and commands. Standard library only.

Each script refuses to overwrite an existing output file.
