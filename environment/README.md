# Environment

Python 3.12 with the versions locked in `uv.lock`. Setup on a fresh machine:

```
cd environment
uv sync --python 3.12 --frozen
```

Inputs (about 25 MB, MIT): download `model_predictions.npy`, `labels.npy` and `metadata.json` for `init_scores_fitzpatrick_clean`, `init_scores_fitzpatrick` and `init_scores_cifar` from
`https://huggingface.co/datasets/cmpatino/utility_driven_prediction/resolve/fe7136c53f44af43b0dc598b809fee35622b9ac0/utility_input_artifacts/<folder>/<file>`
into `../../../cache/datasets/hf-cmpatino-utility_driven_prediction-fe7136c/<folder>/`, then check each file against the sha256 table in `FEASIBILITY.md`.

Upstream code for the equivalence check: `git clone --depth 1 https://github.com/cmpatino/utility_driven_prediction ../../../cache/src/cmpatino__utility_driven_prediction` and confirm `git rev-parse HEAD` prints f584ba664bdf9b965e91bfc363dc0dc40a602be5.

Checks:

```
.venv/bin/python -m pytest -q ../tests
.venv/bin/python ../scripts/author_equivalence.py results/dev/author-equivalence-<new name>
```

The equivalence script writes into a new folder and stops if it exists.
