"""Check a unit record downloaded from the inspector.

Usage (from the package folder): python3 website/tools/check_export.py <record.json>

The record must name the data file it came from (data_sha256), carry claim ids that exist, and hold exactly the
values of that unit in the site data. When the sealed unit files are present it is also compared with them.
Exit 0 and a PASS line when every check holds, exit 1 with each failure otherwise.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
PKG = os.path.dirname(SITE)
RHO_KEYS = {0.0: "0.0", 0.25: "0.25", 0.5: "0.5", 1.0: "1.0"}


def site_data():
    for rel in ("dist/data.json", "public/data.json"):
        path = os.path.join(SITE, rel)
        if os.path.exists(path):
            return json.load(open(path)), rel
    sys.exit("FAIL no data.json in website/dist or website/public; run npm run build first")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rec = json.load(open(sys.argv[1]))
    data, where = site_data()
    fails = []
    stored = data.pop("data_sha256")
    if hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != stored:
        fails.append(f"{where} does not match its own data_sha256")
    if rec.get("schema") != 1 or rec.get("kind") != "utility-directed-cp-unit-record":
        fails.append("not a unit record (schema or kind)")
    if rec.get("data_sha256") != stored:
        fails.append("data_sha256 differs from the site data: the record came from another build")
    if rec.get("package_version") != data.get("package_version"):
        fails.append("package_version differs")
    ids = {c["id"] for c in data["claims"]}
    if not rec.get("claim_ids") or not set(rec["claim_ids"]) <= ids:
        fails.append(f"claim ids {rec.get('claim_ids')} are not all in the site's claims")
    ds = next((d for d in data["datasets"] if d["id"] == rec.get("dataset")), None)
    if ds is None:
        fails.append(f"unknown dataset {rec.get('dataset')}")
        return report(fails)
    if rec.get("rho") not in data["rhos"]:
        fails.append(f"unknown error level {rec.get('rho')}")
        return report(fails)
    r = data["rhos"].index(rec["rho"])
    unit = next((u for u in ds["units"] if u["unit"] == rec.get("unit")), None)
    if unit is None:
        fails.append(f"unit {rec.get('unit')} not in {ds['id']}")
        return report(fails)
    m = rec.get("methods", {})
    want = {"base": unit["base"], "thr": unit["thr"], "ratio": unit["ratio"][r], "penalized": unit["penalized"][r]}
    for name, vals in want.items():
        got = m.get(name, {})
        for j, key in enumerate(("true_cost", "size", "coverage")):
            if got.get(key) != vals[j]:
                fails.append(f"{name} {key}: record {got.get(key)} != site data {vals[j]}")
    if m.get("penalized", {}).get("lambda") != unit["penalized"][r][3]:
        fails.append("penalized lambda differs")
    if rec.get("true_block_costs") != unit["costs"]:
        fails.append("true block costs differ")
    if rec.get("blocks_with_different_assumed_cost") != unit["ratio"][r][3]:
        fails.append("count of re-drawn blocks differs")
    if abs(rec.get("ratio_minus_thr", 1e9) - (unit["ratio"][r][0] - unit["thr"][0])) > 1e-6:
        fails.append("ratio_minus_thr is not Ratio cost minus threshold cost")
    if rec.get("source", {}).get("units_sha256") != data["source"]["units_sha256"][ds["id"]]:
        fails.append("unit file hash differs from the site data")
    sealed = os.path.join(PKG, data["source"]["run"], f"{ds['id']}-units.jsonl")
    if os.path.exists(sealed):
        if hashlib.sha256(open(sealed, "rb").read()).hexdigest() != data["source"]["units_sha256"][ds["id"]]:
            fails.append("sealed unit file changed since the site data was built")
        src = next(json.loads(line) for line in open(sealed) if json.loads(line)["unit"] == unit["unit"])
        sm = src["methods"]
        key = RHO_KEYS[rec["rho"]]
        raw = {"base": sm["base"], "thr": sm["thr"], "ratio": sm[f"ratio_rho{key}"], "penalized": sm[f"penalized_rho{key}"]}
        for name, vals in raw.items():
            for k in ("true_cost", "size", "coverage"):
                if abs(m.get(name, {}).get(k, 1e9) - vals[k]) > 5e-7:
                    fails.append(f"{name} {k} differs from the sealed unit file")
        checked = "site data and sealed unit file"
    else:
        checked = "site data (sealed unit files not present)"
    return report(fails, checked)


def report(fails, checked="site data"):
    for f in fails:
        print("FAIL", f)
    if fails:
        sys.exit(1)
    print(f"PASS unit record matches the {checked}")


if __name__ == "__main__":
    main()
