"""Compare every field in dist/data.json back to claims.json and results/. Exit 1 on any difference."""
import hashlib
import json
import os
import sys

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIST = os.path.join(os.path.dirname(__file__), "..", "dist", "data.json")
RUN = os.path.join(PKG, "results", "runs", "extension-1")
RHOS = ["0.0", "0.25", "0.5", "1.0"]
SWEEP = os.path.join(PKG, "results", "runs", "amendment-1")
SPREADS = ["s123", "s139", "s1_10_100", "lognormal"]


def close(a, b, digits):
    return abs(float(a) - float(b)) <= 0.5 * 10 ** -digits + 1e-12


def main():
    data = json.load(open(DIST))
    problems = []
    digest = data.pop("data_sha256", None)
    if hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != digest:
        problems.append("data_sha256 does not match the body")
    claims = {c["id"]: c for c in json.load(open(os.path.join(PKG, "claims.json")))["claims"]}
    if {c["id"] for c in data["claims"]} != set(claims):
        problems.append("claim ids differ from claims.json")
    for c in data["claims"]:
        src = claims.get(c["id"])
        if not src:
            problems.append(f"claim {c['id']} not in claims.json")
        elif any(src[k] != c[k] for k in ("text", "label", "display_values")):
            problems.append(f"claim {c['id']} differs from claims.json")
    dig = data["digits"]
    summ = json.load(open(os.path.join(RUN, "summary.json")))
    post = json.load(open(os.path.join(PKG, "results", "posthoc-summary.json")))
    compared = 0
    for ds in data["datasets"]:
        sid, s, d, p = ds["id"], ds["summary"], summ["datasets"][ds["id"]], post["datasets"][ds["id"]]
        pairs = [(s["mean_true_cost"]["base"], d["mean_true_cost"]["base"]), (s["mean_true_cost"]["thr"], d["mean_true_cost"]["thr"]),
                 (s["share_thr"][0], d["share_thr"]["estimate"]), (s["share_thr"][1], d["share_thr"]["ci95"][0]),
                 (s["share_thr"][2], d["share_thr"]["ci95"][1]), (s["tie_margin"], p["equivalence_margin"])]
        for i, x in enumerate(RHOS):
            rd = d[f"ratio_rho{x}"]
            pairs += [(s["mean_true_cost"]["ratio"][i], d["mean_true_cost"][f"ratio_rho{x}"]),
                      (s["mean_true_cost"]["penalized"][i], d["mean_true_cost"][f"penalized_rho{x}"]),
                      (s["ratio_delta"][i][0], rd["delta_vs_thr"]), (s["ratio_delta"][i][1], rd["delta_vs_thr_ci95"][0]),
                      (s["ratio_delta"][i][2], rd["delta_vs_thr_ci95"][1]),
                      (s["blocks_changed_fraction"][i], p["blocks_changed_fraction"][f"rho{x}"])]
            if s["ratio_wins"][i] != [rd["units_method_cheaper_than_thr"], rd["units_thr_cheaper_than_method"]]:
                problems.append(f"{sid} rho {x}: win counts differ")
        for a, b in pairs:
            compared += 1
            if not close(a, b, dig):
                problems.append(f"{sid}: summary value {a} differs from {b}")
        src_units = [json.loads(line) for line in open(os.path.join(RUN, f"{sid}-units.jsonl"))]
        if len(src_units) != len(ds["units"]) or s["n_units"] != len(src_units):
            problems.append(f"{sid}: unit count differs")
            continue
        for u, src in zip(ds["units"], src_units):
            m = src["methods"]
            if u["unit"] != src["unit"] or u["costs"] != src["true_block_costs"]:
                problems.append(f"{sid} unit {src['unit']}: id or costs differ")
            rows = [(u["base"], m["base"]), (u["thr"], m["thr"])]
            rows += [(u["ratio"][i], m[f"ratio_rho{x}"]) for i, x in enumerate(RHOS)]
            rows += [(u["penalized"][i], m[f"penalized_rho{x}"]) for i, x in enumerate(RHOS)]
            for got, want in rows:
                for j, key in enumerate(("true_cost", "size", "coverage")):
                    compared += 1
                    if not close(got[j], want[key], dig):
                        problems.append(f"{sid} unit {src['unit']}: {key} {got[j]} != {want[key]}")
            for i, x in enumerate(RHOS):
                if u["ratio"][i][3] != m[f"ratio_rho{x}"]["blocks_changed"] or u["penalized"][i][3] != m[f"penalized_rho{x}"]["lambda"]:
                    problems.append(f"{sid} unit {src['unit']} rho {x}: blocks changed or lambda differ")
    sw = json.load(open(os.path.join(SWEEP, "summary.json")))
    if data["source"].get("sweep_summary_sha256") != hashlib.sha256(open(os.path.join(SWEEP, "summary.json"), "rb").read()).hexdigest():
        problems.append("sweep summary sha256 differs")
    for ds in data["datasets"]:
        d = sw["datasets"][ds["id"]]
        arms = ds["sweep"]["arms"]
        if [a["id"] for a in arms] != SPREADS:
            problems.append(f"{ds['id']}: sweep arms differ")
            continue
        for a in arms:
            m = d["arms"][a["id"]]
            pairs = [(a["mean_base"], m["mean_base"]), (a["mean_thr"], m["mean_thr"]), (a["mean_ratio_exact"], m["mean_oracle"]),
                     (a["tie_margin"], m["tie_margin"]), (a["share_thr"][0], m["share_thr"]["estimate"]),
                     (a["share_thr"][1], m["share_thr"]["ci95"][0]), (a["share_thr"][2], m["share_thr"]["ci95"][1]),
                     (a["break_even"][0], m["break_even_tenths"]), (a["break_even"][1], m["break_even_ci95"][0]),
                     (a["break_even"][2], m["break_even_ci95"][1])]
            if a["crossover_band"] != m["crossover_band"] or a["n_units"] != m["n_units"]:
                problems.append(f"{ds['id']} {a['id']}: crossover or unit count differs")
            if len(a["levels"]) != len(m["levels"]):
                problems.append(f"{ds['id']} {a['id']}: level count differs")
            for t, lv in enumerate(a["levels"]):
                x = m["levels"][str(t)]["ratio"]
                pairs += [(lv["rho"], m["levels"][str(t)]["rho"]), (lv["delta"][0], x["delta_vs_thr"]), (lv["delta"][1], x["delta_ci95"][0]),
                          (lv["delta"][2], x["delta_ci95"][1]), (lv["band"][0], x["delta_band"][0]), (lv["band"][1], x["delta_band"][1]),
                          (lv["pct"], x["delta_pct_of_thr"]), (lv["cov_diff"][0], x["coverage_diff_vs_thr"]),
                          (lv["cov_diff"][1], x["coverage_diff_ci95"][0]), (lv["cov_diff"][2], x["coverage_diff_ci95"][1])]
                if lv["tie"] != x["inside_tie_margin"] or lv["wins"] != [x["units_ratio_cheaper"], x["units_thr_cheaper"]]:
                    problems.append(f"{ds['id']} {a['id']} level {t}: tie verdict or win counts differ")
            for got, want in pairs:
                compared += 1
                if not close(got, want, dig):
                    problems.append(f"{ds['id']} {a['id']}: sweep value {got} differs from {want}")
        for k, v in ds["sweep"]["minus_s123"].items():
            w = d["minus_s123"][k]
            for got, want in zip(v["share_thr"] + v["delta_pct_t10"], [w["share_thr"]["estimate"], *w["share_thr"]["ci95"], w["delta_pct_t10"]["estimate"], *w["delta_pct_t10"]["ci95"]]):
                compared += 1
                if not close(got, want, dig):
                    problems.append(f"{ds['id']} minus {k}: {got} differs from {want}")
    for p in problems[:20]:
        print("FAIL", p)
    print(f"projection check {'FAIL' if problems else 'PASS'}: {compared} values compared, {len(problems)} differences")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
