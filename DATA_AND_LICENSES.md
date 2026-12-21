# Data and licenses

## Inputs

| Item | Source | Revision | License | Used for |
|---|---|---|---|---|
| model_predictions.npy, labels.npy, metadata.json for init_scores_fitzpatrick_clean, init_scores_fitzpatrick, init_scores_cifar | huggingface.co/datasets/cmpatino/utility_driven_prediction | fe7136c53f44af43b0dc598b809fee35622b9ac0 | MIT | Table 4 replay, the sealed study and the cost-spread sweep |
| Upstream code (main.py, losses.py and configs) | github.com/cmpatino/utility_driven_prediction | f584ba664bdf9b965e91bfc363dc0dc40a602be5 | MIT | read for the replay; main.py run unmodified for the equivalence check |
| Paper | arXiv:2410.01767v2 | v2 | CC BY 4.0 | definitions, Table 4, Table 7 |

The input files are about 25 MB in total and are not in this package. environment/README.md gives their URLs and the cache folder, and FEASIBILITY.md lists their sha256 values. They load with numpy `allow_pickle=False`. The released model checkpoints (torch pickles) and embeddings were not downloaded.

The softmax outputs come from EfficientNet-B0 classifiers the authors trained on the Fitzpatrick skin-condition images and on CIFAR-100. No image was downloaded or used here; only the released outputs and labels. Their underlying datasets keep their own terms.

## Costs

All costs are synthetic. In the sealed study each label block gets a cost drawn from {1, 2, 3}, as in the authors' code; the cost-spread sweep (AMENDMENT-1.md) also draws from {1, 3, 9}, {1, 10, 100} and a log-normal exp(N(0, 1)). No real clinical or economic cost is used or implied.

## Outputs

Everything under results/ was produced by this study's code and is released under the MIT license with it. The run receipts (results/runs/*/receipt.json.gz) record the commands and folders of the run machine, so the public release leaves them out.
