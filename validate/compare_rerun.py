"""Compare clean reruns with the sealed runs, by the rule in PROTOCOL.md (Rerun tolerance).

python validate/compare_rerun.py <out_json> <first_run_dir>:<rerun_dir> [<first_run_dir>:<rerun_dir> ...] [--meta <json>]
Every *.json and *.jsonl output of the first run is compared with the same file of the rerun: every numeric leaf
must agree to an absolute difference below 1e-12, every other leaf exactly, and the rerun must hold no extra
output file. Wall-clock fields are excluded: run.json, progress.jsonl, receipt.json.gz, and any leaf whose key
is "seconds" (the replay summaries time each candidate).
"""
import hashlib
import json
import sys
from pathlib import Path

TOL = 1e-12
EXCLUDED_FILES = {"run.json", "progress.jsonl", "receipt.json.gz"}
EXCLUDED_KEYS = {"seconds"}


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k in sorted(obj):
            if k in EXCLUDED_KEYS:
                continue
            yield from leaves(obj[k], f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def diff(a, b, where):
    la, lb = dict(leaves(a)), dict(leaves(b))
    out = []
    for path in sorted(set(la) | set(lb)):
        x, y = la.get(path, "<missing>"), lb.get(path, "<missing>")
        num = isinstance(x, (int, float)) and isinstance(y, (int, float)) \
            and not isinstance(x, bool) and not isinstance(y, bool)
        if (num and abs(x - y) >= TOL) or (not num and x != y):
            out.append({"file": where, "path": path, "first": x, "rerun": y})
    return out, len(la)


def load(p):
    if p.suffix == ".jsonl":
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return json.loads(p.read_text())


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def outputs(run_dir):
    return sorted(p.name for p in run_dir.iterdir()
                  if p.suffix in (".json", ".jsonl") and p.name not in EXCLUDED_FILES)


def compare_pair(first, rerun, rel):
    differences, n_leaves, identical = [], 0, {}
    fa, fb = outputs(first), outputs(rerun)
    for name in sorted(set(fa) ^ set(fb)):
        differences.append({"file": name, "path": "", "first": name in fa, "rerun": name in fb})
    for name in sorted(set(fa) & set(fb)):
        d, n = diff(load(first / name), load(rerun / name), f"{rel(rerun)}/{name}")
        differences += d
        n_leaves += n
        identical[name] = sha256(first / name) == sha256(rerun / name)
    run_a = json.loads((first / "run.json").read_text())
    run_b = json.loads((rerun / "run.json").read_text())
    return {
        "first_run": rel(first),
        "rerun": rel(rerun),
        "step": run_b.get("step"),
        "files_compared": sorted(set(fa) & set(fb)),
        "n_leaves_compared": n_leaves,
        "byte_identical": identical,
        "returncodes": {"first": run_a.get("returncode"), "rerun": run_b.get("returncode")},
        "seconds": {"first": run_a.get("seconds"), "rerun": run_b.get("seconds")},
        "matched": not differences and run_b.get("returncode") == 0,
        "n_differences": len(differences),
    }, differences


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    meta = {}
    if "--meta" in argv:  # JSON file whose label, environment and commands replace the first rerun's defaults
        i = argv.index("--meta")
        meta = json.loads(Path(argv[i + 1]).read_text())
        argv = argv[:i] + argv[i + 2:]
    out = Path(argv[0]).resolve()
    if out.exists():
        raise FileExistsError(f"{out} exists; the first rerun record is never edited")
    pkg = Path(__file__).resolve().parents[1]
    rel = lambda p: str(p.relative_to(pkg))
    pairs, differences = [], []
    for arg in argv[1:]:
        first, rerun = (Path(x).resolve() for x in arg.split(":"))
        rec, d = compare_pair(first, rerun, rel)
        pairs.append(rec)
        differences += d
    record = {
        "label": "clean rerun",
        "environment": ("fresh venv environment/.venv-rerun built from environment/uv.lock with "
                        "uv sync --frozen --no-cache (UV_NO_CACHE=1, every wheel downloaded again from PyPI), "
                        "Python 3.12.13, numpy 1.26.4; package __pycache__ folders deleted before launch and the "
                        "parent run with -B; the runner gives the child only PATH, HOME (the new run folder) and "
                        "PYTHONHASHSEED=0; no result file of the first runs is read by the producer"),
        "commands": [
            "cd <package>/environment && UV_NO_CACHE=1 UV_PROJECT_ENVIRONMENT=<package>/environment/.venv-rerun "
            "uv sync --python 3.12 --frozen --no-cache",
            "find <package>/src <package>/scripts <package>/tests <package>/validate -name __pycache__ -prune "
            "-exec rm -rf {} +",
            "cd <toolkit> && python3 -m prt heavy -- <package>/environment/.venv-rerun/bin/python -B "
            "<package>/scripts/run_sealed.py launch extension extension-rerun-1",
            "cd <toolkit> && python3 -m prt heavy -- <package>/environment/.venv-rerun/bin/python -B "
            "<package>/scripts/run_sealed.py launch replay-cifar replay-cifar-rerun-1",
            "<package>/environment/.venv/bin/python validate/compare_rerun.py results/rerun.json "
            "results/runs/extension-1:results/runs/extension-rerun-1 "
            "results/runs/replay-cifar-1:results/runs/replay-cifar-rerun-1",
        ],
        "pairs": pairs,
        "compared": [f"{p['rerun']}/{f} (every leaf)" for p in pairs for f in p["files_compared"]],
        "n_leaves_compared": sum(p["n_leaves_compared"] for p in pairs),
        "excluded_fields": sorted(EXCLUDED_FILES) + ["every leaf with key 'seconds' (wall clock)"],
        "tolerances": {"numeric": f"absolute difference below {TOL:g}", "other": "exact"},
        "matched": all(p["matched"] for p in pairs),
        "differences": differences[:200],
        "n_differences": len(differences),
    }
    record.update({k: meta[k] for k in ("label", "environment", "commands", "note") if k in meta})
    with open(out, "x") as f:
        json.dump(record, f, indent=1)
    print(json.dumps({"matched": record["matched"], "n_leaves_compared": record["n_leaves_compared"],
                      "n_differences": record["n_differences"],
                      "byte_identical": {p["rerun"]: p["byte_identical"] for p in pairs}}, indent=1))
    return 0 if record["matched"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
