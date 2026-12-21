# Feasibility

Checked 2026-12-09 on an Apple M4 Pro laptop (14 cores, 48 GB), CPU only, no GPU used.

## Tools

- uv 0.11.31 (Homebrew), CPython 3.12.13 managed by uv.
- Locked environment (`environment/pyproject.toml`, `environment/uv.lock`, sha256 ae08ea1667c3a097c6e60cf2c6e970c7e22b9f15bc9202b53c5f8466b59f2ba0): numpy 1.26.4, pandas 2.2.1, scipy 1.13.1, scikit-learn 1.4.1.post1, tqdm 4.66.3, python-dotenv 1.0.1, pyarrow 16.1.0, pytest 8.3.3, plus their dependencies. The numerical pins follow the authors' requirements.txt so the seed-42 generator streams match theirs.
- The authors' requirements.txt does not install as shipped (a machine-local `pip @ file:///...` line, and unused pins such as gurobipy, jax and ray). It was not used; the environment above covers every import in `src/main.py`, `src/losses.py`, `src/datasets.py`, `src/hierarchies.py` and `src/utils.py` except wandb, which `scripts/author_main_shim.py` replaces with an inert stub (no logging, no network) along with dotenv (no `.env` read).

## Install commands actually used

```
cd environment
uv lock --python 3.12
uv sync --python 3.12 --frozen
```

## Pinned inputs

- Code: https://github.com/cmpatino/utility_driven_prediction at f584ba664bdf9b965e91bfc363dc0dc40a602be5 (MIT), shallow clone in the shared cache at `cache/src/cmpatino__utility_driven_prediction`.
- Released outputs: Hugging Face dataset cmpatino/utility_driven_prediction, revision fe7136c53f44af43b0dc598b809fee35622b9ac0 (MIT), files under `utility_input_artifacts/`, stored in `cache/datasets/hf-cmpatino-utility_driven_prediction-fe7136c/`. Each sha256 below equals the LFS object id the Hugging Face tree API reports.

| File | Bytes | sha256 |
|---|---|---|
| init_scores_fitzpatrick_clean/model_predictions.npy | 904256 | 76afbe76d8b8fa093ce48a4814645865e5ea4f81d4a4a6ebd6506179579091b4 |
| init_scores_fitzpatrick_clean/labels.npy | 37800 | 70b7ca0b65d38250180f0ce8a71315ceaf84bc367a45ebca25c76ce5bce88763 |
| init_scores_fitzpatrick_clean/metadata.json | 37 | 714d1f63b85449e03e1de640f7af63a405913509a50c6df8300b87f1866008aa |
| init_scores_fitzpatrick/model_predictions.npy | 3779912 | e89620feee7e1d4c08a5b3dcae869bc62e2ee657cdb0eb5ba95b3e5f870282d4 |
| init_scores_fitzpatrick/labels.npy | 66440 | 89baefb5bdb76f06e97af74564d29d5711d19ebc2eaf8b54d91891a30f2c0789 |
| init_scores_fitzpatrick/metadata.json | 32 | cd340ad5346ce8efab238d7005490e0d133f73464074b1637d90ab317c104518 |
| init_scores_cifar/model_predictions.npy | 20000128 | ce6ef9d8f890552b9e5b4604bd34af51abb61238d7c8e23af26e727dd88ec443 |
| init_scores_cifar/labels.npy | 400128 | 233cdd4afc94cd00f3ddec6f8640168bf76a6872168cf6c5a9990ac9f144be3b |
| init_scores_cifar/metadata.json | 29 | 19c626ea1499657bdfec820bc20522ccb6b2f84aef42e643451cfc48d1a75183 |

Not downloaded: embeddings.npy (only the non-separable hierarchy uses it), model.pth checkpoints (torch pickles, not needed), and the iNaturalist and ImageNet folders.

## Preflight results

- All six .npy files load with `allow_pickle=False`. Shapes: Fitzpatrick Clean 4,709 x 48 (48 label values; Table 3 says 49 classes), Fitzpatrick 8,289 x 114, CIFAR-100 50,000 x 100; float32 softmax rows sum to 1.0.
- Authors' unmodified main.py runs in this environment through the shim: 97.9 s for the equivalence configuration.
- Unit tests: 12 of 12 pass (`tests/test_udcp.py`), 2.5 s.
- Timings measured on the development slice: Table 4 replay 0.5 to 3.6 s per candidate configuration; one stress unit 0.26 s (Fitzpatrick Clean) and 0.53 s (Fitzpatrick). CIFAR-100 has not been timed; scaling by array size suggests about 3 s per unit, so about 10 minutes for 200 units. That is an estimate, not a measurement.
- Disk: about 25 MB of inputs in the shared cache; the package environment is under 300 MB.
