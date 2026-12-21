"""Write public/data.json from validated results only. Fails if a validation did not pass or its input hash changed."""
import hashlib
import json
import os

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(os.path.dirname(__file__), "..", "public", "data.json")
RUN = "results/runs/extension-1"
SWEEP = "results/runs/amendment-1"
SPREADS = [("s123", "{1, 2, 3}"), ("s139", "{1, 3, 9}"), ("s1_10_100", "{1, 10, 100}"), ("lognormal", "log-normal")]
TENTHS = [str(t) for t in range(11)]
DATASETS = [("FitzpatrickClean", "Fitzpatrick Clean"), ("Fitzpatrick", "Fitzpatrick"), ("CIFAR100", "CIFAR-100")]
RHOS = ["0.0", "0.25", "0.5", "1.0"]
DIGITS = 6


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def r(x):
    return round(float(x), DIGITS)


def load(rel):
    with open(os.path.join(PKG, rel)) as f:
        return json.load(f)


def check_validations():
    """Every validation passed and every package input it read is unchanged. Inputs under cache/ are the shared
    released softmax arrays, which live outside the package; the projection reads none of them."""
    names = sorted(f for f in os.listdir(os.path.join(PKG, "results")) if f.endswith("-validation.json"))
    assert names, "no validation results"
    checked = []
    for name in names:
        rec = load(os.path.join("results", name))
        assert rec["passed"] is True, f"{name} did not pass"
        for rel, digest in rec["inputs"].items():
            if rel.startswith("cache/"):
                continue
            assert sha256(os.path.join(PKG, rel)) == digest, f"{rel} changed after {name}"
            checked.append(rel)
    return names, checked


def units(ds):
    out = []
    with open(os.path.join(PKG, RUN, f"{ds}-units.jsonl")) as f:
        for line in f:
            u = json.loads(line)
            m = u["methods"]
            out.append({
                "unit": u["unit"],
                "costs": u["true_block_costs"],
                "base": [r(m["base"]["true_cost"]), r(m["base"]["size"]), r(m["base"]["coverage"])],
                "thr": [r(m["thr"]["true_cost"]), r(m["thr"]["size"]), r(m["thr"]["coverage"])],
                "ratio": [[r(m[f"ratio_rho{x}"]["true_cost"]), r(m[f"ratio_rho{x}"]["size"]), r(m[f"ratio_rho{x}"]["coverage"]),
                           m[f"ratio_rho{x}"]["blocks_changed"]] for x in RHOS],
                "penalized": [[r(m[f"penalized_rho{x}"]["true_cost"]), r(m[f"penalized_rho{x}"]["size"]),
                               r(m[f"penalized_rho{x}"]["coverage"]), m[f"penalized_rho{x}"]["lambda"]] for x in RHOS],
            })
    return out


def summary(ds, s, post):
    d, p = s["datasets"][ds], post["datasets"][ds]
    return {
        "n_units": d["n_units"],
        "n_blocks": p["n_blocks"],
        "mean_true_cost": {"base": r(d["mean_true_cost"]["base"]), "thr": r(d["mean_true_cost"]["thr"]),
                           "ratio": [r(d["mean_true_cost"][f"ratio_rho{x}"]) for x in RHOS],
                           "penalized": [r(d["mean_true_cost"][f"penalized_rho{x}"]) for x in RHOS]},
        "share_thr": [r(d["share_thr"]["estimate"]), r(d["share_thr"]["ci95"][0]), r(d["share_thr"]["ci95"][1])],
        "ratio_delta": [[r(d[f"ratio_rho{x}"]["delta_vs_thr"]), r(d[f"ratio_rho{x}"]["delta_vs_thr_ci95"][0]),
                         r(d[f"ratio_rho{x}"]["delta_vs_thr_ci95"][1])] for x in RHOS],
        "ratio_wins": [[d[f"ratio_rho{x}"]["units_method_cheaper_than_thr"], d[f"ratio_rho{x}"]["units_thr_cheaper_than_method"]] for x in RHOS],
        "tie_margin": r(p["equivalence_margin"]),
        "blocks_changed_fraction": [r(p["blocks_changed_fraction"][f"rho{x}"]) for x in RHOS],
    }


def sweep(ds, a):
    """The cost-spread sweep (AMENDMENT-1) for one dataset: per spread, the share THR keeps, the break-even level and,
    at each of the 11 table-error levels, Ratio minus THR with its pointwise interval and simultaneous band."""
    d = a["datasets"][ds]
    arms = []
    for sid, name in SPREADS:
        m = d["arms"][sid]
        levels = []
        for t in TENTHS:
            x = m["levels"][t]["ratio"]
            levels.append({
                "rho": r(m["levels"][t]["rho"]),
                "delta": [r(x["delta_vs_thr"]), r(x["delta_ci95"][0]), r(x["delta_ci95"][1])],
                "band": [r(x["delta_band"][0]), r(x["delta_band"][1])],
                "pct": r(x["delta_pct_of_thr"]),
                "tie": x["inside_tie_margin"],
                "wins": [x["units_ratio_cheaper"], x["units_thr_cheaper"]],
                "cov_diff": [r(x["coverage_diff_vs_thr"]), r(x["coverage_diff_ci95"][0]), r(x["coverage_diff_ci95"][1])],
            })
        arms.append({
            "id": sid, "name": name, "n_units": m["n_units"],
            "mean_base": r(m["mean_base"]), "mean_thr": r(m["mean_thr"]), "mean_ratio_exact": r(m["mean_oracle"]),
            "tie_margin": r(m["tie_margin"]),
            "share_thr": [r(m["share_thr"]["estimate"]), r(m["share_thr"]["ci95"][0]), r(m["share_thr"]["ci95"][1])],
            "break_even": [r(m["break_even_tenths"]), r(m["break_even_ci95"][0]), r(m["break_even_ci95"][1])],
            "crossover_band": m["crossover_band"],
            "levels": levels,
        })
    return {"arms": arms, "minus_s123": {k: {"share_thr": [r(v["share_thr"]["estimate"]), r(v["share_thr"]["ci95"][0]), r(v["share_thr"]["ci95"][1])],
                                               "delta_pct_t10": [r(v["delta_pct_t10"]["estimate"]), r(v["delta_pct_t10"]["ci95"][0]), r(v["delta_pct_t10"]["ci95"][1])]}
                                           for k, v in d["minus_s123"].items()}}


def main():
    names, checked = check_validations()
    s = load(f"{RUN}/summary.json")
    post = load("results/posthoc-summary.json")
    rerun = load("results/rerun.json")
    assert rerun["matched"] is True, "clean rerun did not match"
    a = load(f"{SWEEP}/summary.json")
    assert load("results/amendment-1-rerun.json")["matched"] is True, "the sweep's clean rerun did not match"
    assert load("results/amendment-1-validation.json")["passed"] is True, "the sweep's second implementation did not pass"
    claims = load("claims.json")["claims"]
    data = {
        "schema": 1,
        "package_version": "1.1.0",
        "claims": [{k: c[k] for k in ("id", "text", "label", "display_values")} for c in claims],
        "source": {"run": RUN, "summary_sha256": sha256(os.path.join(PKG, RUN, "summary.json")),
                   "units_sha256": {ds: sha256(os.path.join(PKG, RUN, f"{ds}-units.jsonl")) for ds, _ in DATASETS},
                   "validations": names, "inputs_checked": len(checked), "rerun_matched": True,
                   "sweep_run": SWEEP, "sweep_summary_sha256": sha256(os.path.join(PKG, SWEEP, "summary.json"))},
        "rhos": [float(x) for x in RHOS],
        "alpha": s["alpha"],
        "digits": DIGITS,
        "datasets": [{"id": ds, "name": name, "summary": summary(ds, s, post), "sweep": sweep(ds, a), "units": units(ds)} for ds, name in DATASETS],
    }
    body = json.dumps(data, sort_keys=True)
    data["data_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print("wrote", os.path.relpath(OUT, PKG), "from", len(names), "validations,", len(checked), "package inputs checked")


if __name__ == "__main__":
    main()
