#!/usr/bin/env python3
"""Round-15 PUBLIC-ONLY summary and mechanical selection over anchor pairs (new file).
Merges anchor_design_public_round15_part{0,1,2}.json (planning model Y ~ Bernoulli(public prob_full), all anchor outcomes).
Also computes, from public info only, the exact worst-case type I of the count test on each anchor-dependent drop_s11 frame,
for every anchor outcome pattern (k_prev) and allocation n in {3,4,5,8}, under Q4 and Q5 sizes.
Selection rule (fixed here before any round-15 strategy is implemented or run):
  primary   = anchor pair with the highest unconditional planning joint P(all 18) using Q4 sizes (ties -> smaller units);
  secondary = same with Q5 sizes.
Reads only public/ and the part json files. Does not read labels/ or frozen/."""
import json, sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import importlib.util
spec = importlib.util.spec_from_file_location("A", HERE / "anchor_design_public_round15_fast_v3.py")
import numpy as np
src = (HERE / "anchor_design_public_round15_fast_v3.py").read_text()
# load definitions without running the __main__ block
ns = {"__name__": "anchorlib", "__file__": str(HERE / "anchor_design_public_round15_fast_v3.py")}
exec(compile(src, "v3", "exec"), ns)
from agents.r9_common import pps_exact_test

OUT = HERE / "anchor_selection_public_round15.json"
assert not OUT.exists()
rows = {}
for i in range(3):
    d = json.loads((HERE / f"anchor_design_public_round15_part{i}.json").read_text())
    rows.update(d["results"])
table = []
for k, r in rows.items():
    kind, a2, a4 = k.split("|")
    table.append({"kind": kind, "FD002_anchor": int(a2), "FD004_anchor": int(a4),
                  "planning_joint_P_all18": r["joint_P_all18"],
                  "planning_joint_P_all18_given_anchors0": r["joint_P_all18_given_anchors0"],
                  "FD002_P_all": r["FD002"]["P_all"], "FD004_P_all": r["FD004"]["P_all"]})
sel = {}
for kind in ["Q4", "Q5"]:
    rr = sorted([t for t in table if t["kind"] == kind], key=lambda t: (-t["planning_joint_P_all18"], t["FD002_anchor"], t["FD004_anchor"]))
    v1 = [t for t in rr if t["FD002_anchor"] == 62 and t["FD004_anchor"] == 67][0]
    sel[kind] = {"best": rr[0], "V1_anchors": v1, "ranking": rr}

lost = ns["lost"]; pf = ns["pf"]; CAP = ns["CAP"]; SIZES = ns["SIZES"]
def size(kind, ds, p):
    c, g = SIZES[kind][ds]
    return min(float(p), c) ** g
typeI = {}
for kind in ["Q4", "Q5"]:
    for ds, cands in ns["ANCH_CANDS"].items():
        s11 = lost[(ds, "drop_s11")]
        for a in cands:
            frame = sorted(u for u in s11 if u != a)
            for y_a in ([0, 1] if a in s11 else [None]):
                k_prev = 0 if y_a is None else y_a
                for n in [3, 4, 5, 8]:
                    w = [size(kind, ds, pf[(ds, u)]) for u in frame]
                    # p-value of the count test depends on f only; compute p_by_f and rejection region
                    pv = [pps_exact_test(w, k_prev, CAP[ds], n, f)["p_value"] for f in range(n + 1)]
                    rejf = [f for f in range(n + 1) if pv[f] <= 0.05 + 1e-12]
                    # worst-case type I: max over f in rejection region of p_by_f (the p-value is already the max over H0 configs)
                    mt = max([pv[f] for f in rejf], default=0.0)
                    typeI[f"{kind}|{ds}|anchor={a}|anchor_y={y_a}|n={n}"] = {"M": len(frame), "k_prev": k_prev, "p_by_f": pv,
                        "rejection_f": rejf, "max_typeI": mt, "pass": mt <= 0.05 + 1e-12}
res = {"note": __doc__, "n_rows": len(table), "selection": sel, "typeI_public_exact": typeI,
       "typeI_all_pass": all(v["pass"] for v in typeI.values())}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for kind in ["Q4", "Q5"]:
    b = sel[kind]["best"]; v = sel[kind]["V1_anchors"]
    print(kind, "best", b["FD002_anchor"], b["FD004_anchor"], round(b["planning_joint_P_all18"], 6), "cond", b["planning_joint_P_all18_given_anchors0"],
          "| V1", round(v["planning_joint_P_all18"], 6))
    for t in sel[kind]["ranking"][:5]:
        print("   ", t["FD002_anchor"], t["FD004_anchor"], round(t["planning_joint_P_all18"], 6), round(t["planning_joint_P_all18_given_anchors0"], 6))
print("typeI all pass", res["typeI_all_pass"])
for k, v in typeI.items():
    if "anchor=121" in k or "anchor=67|" in k or "anchor=62|" in k:
        print(k, "rej", v["rejection_f"], "maxI %.5f" % v["max_typeI"])
