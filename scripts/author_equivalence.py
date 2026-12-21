"""Check that src/udcp/replay.py reproduces the authors' main.py per iteration on a small configuration."""
import json
import os
import sys
from pathlib import Path

import pandas as pd

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG.parents[1] / "toolkit"))
from prt import integrity  # noqa: E402
from src.udcp import replay  # noqa: E402

CACHE = PKG.parents[1] / "cache"
DATA = CACHE / "datasets" / "hf-cmpatino-utility_driven_prediction-fe7136c"
UPSTREAM = CACHE / "src" / "cmpatino__utility_driven_prediction" / "src"
CONFIG = {
    "probabilities_ids": ["init_scores_fitzpatrick_clean"],
    "lambdas": [0, 0.01],
    "alphas": [0.1],
    "loss_functions": ["Cumulative", "MarginalMax", "NeymanPearson"],
    "n_trials": 2,
}


def main(out_dir):
    out = PKG / out_dir
    work = out / "work"
    work.mkdir(parents=True, exist_ok=False)
    os.symlink(DATA, work / "utility_input_artifacts")
    os.symlink(UPSTREAM / "hierarchy_artifacts", work / "hierarchy_artifacts")
    (work / "config.json").write_text(json.dumps(CONFIG))
    env = {"PATH": "/usr/bin:/bin", "HOME": str(work), "PYTHONHASHSEED": "0"}
    receipt = integrity.run_with_receipt(
        [sys.executable, str(PKG / "scripts" / "author_main_shim.py"), str(UPSTREAM), "config.json", "--log_parquet"],
        str(out / "author-main.receipt.json.gz"), cwd=str(work), timeout=1800, env=env,
        inputs=[str(UPSTREAM / "main.py"), str(UPSTREAM / "losses.py"), str(UPSTREAM / "datasets.py")])
    if receipt["returncode"] != 0:
        raise SystemExit(f"author main.py failed: {receipt['stderr'][-2000:]}")
    parquet = next((work / "results").glob("*/size_loss.parquet"))
    df = pd.read_parquet(parquet)
    df = df[df.loss_function.isin(["Cumulative", "NeymanPearson"])]
    authors = df.groupby(["loss_function", "lambda", "trial_idx", "fold"]).agg(
        sum_penalties_mean=("sum_penalties", "mean"), empirical_coverage=("empirical_coverage", "first")).reset_index()
    ours = pd.DataFrame(list(replay.replay(DATA, CONFIG["probabilities_ids"], CONFIG["lambdas"], CONFIG["n_trials"],
                                           loss_functions=CONFIG["loss_functions"])))
    merged = authors.merge(ours, on=["loss_function", "lambda", "trial_idx", "fold"], suffixes=("_authors", "_ours"))
    diff_cost = (merged.sum_penalties_mean_authors - merged.sum_penalties_mean_ours).abs().max()
    diff_cov = (merged.empirical_coverage_authors - merged.empirical_coverage_ours).abs().max()
    record = {"config": CONFIG, "rows_authors": len(authors), "rows_ours": len(ours), "rows_matched": len(merged),
              "max_abs_diff_sum_penalties_mean": float(diff_cost), "max_abs_diff_coverage": float(diff_cov),
              "passed": bool(len(merged) == len(authors) == len(ours) and diff_cost < 1e-9 and diff_cov < 1e-9),
              "author_seconds": receipt["seconds"]}
    with integrity.open_new(out / "equivalence.json") as f:
        json.dump(record, f, indent=1)
    merged.to_csv(out / "equivalence-rows.csv", index=False)
    print(json.dumps(record, indent=1))
    return record


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/dev/author-equivalence")
