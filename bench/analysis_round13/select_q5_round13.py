#!/usr/bin/env python3
"""Round-13 Q5 selection (new file), applying analysis_round13/选择规则_轮13_预设.md mechanically.
Sources: fast C-kernel parts /workspace/turbofan-audit-r13/parts_fast_round13/ (9 of 10 blocks complete at run time);
overlapping blocks from the original parallel run analysis_round13/parts_round13/ are compared for agreement.
FD002 n=6 block may be missing: it only enters split (6,2), whose joint = best_FD002_n6 * best_FD004_n2 <= best_FD004_n2
because a planning correct probability is at most 1. If best_FD004_n2 < joint of another split, (6,2) cannot be selected
and Q5 is determined without that block. Reads only public design outputs."""
import hashlib, json, sys
from pathlib import Path
F = Path("/workspace/turbofan-audit-r13/parts_fast_round13"); P = Path("/workspace/turbofan-audit-bench/analysis_round13/parts_round13")
SPLITS = [(2, 6), (3, 5), (4, 4), (5, 3), (6, 2)]
FAMRANK = {"Q4": 3, "trunc": 2, "logistic": 1}

def best_of(path):
    d = json.loads(path.read_text()); items = list(d.items())
    order = {k: i for i, (k, _) in enumerate(items)}
    k, v = max(items, key=lambda kv: (round(kv[1]["plan_P_correct"], 12), FAMRANK[kv[1]["family"]], -order[kv[0]]))
    # ties at 12 decimals
    ties = [kk for kk, vv in items if round(vv["plan_P_correct"], 12) == round(v["plan_P_correct"], 12)]
    return {"family": v["family"], "params": v["params"], "plan_P_correct": v["plan_P_correct"], "rejection_region_f": v["rejection_region_f"],
            "n_tied_12dp": len(ties), "Q4": [{"plan_P_correct": vv["plan_P_correct"], "params": vv["params"]} for kk, vv in items if vv["family"] == "Q4"][0]}, d

res = {"rule_sha256": hashlib.sha256(Path("/workspace/turbofan-audit-bench/analysis_round13/选择规则_轮13_预设.md").read_bytes()).hexdigest()}
blocks = {}; overlap = {}
for ds in ["FD002", "FD004"]:
    for n in [2, 3, 4, 5, 6]:
        f = F / f"{ds}_n{n}.json"
        if f.exists():
            b, d = best_of(f); blocks[f"{ds}_n{n}"] = b
            b["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
            g = P / f.name
            if g.exists():
                e = json.loads(g.read_text())
                overlap[f"{ds}_n{n}"] = {"same": set(e) == set(d) and all(e[k]["rejection_region_f"] == d[k]["rejection_region_f"] and abs(e[k]["plan_P_correct"] - d[k]["plan_P_correct"]) < 1e-10 for k in d),
                                         "max_abs_diff": max(abs(e[k]["plan_P_correct"] - d[k]["plan_P_correct"]) for k in d), "n_candidates": len(d)}
        else:
            blocks[f"{ds}_n{n}"] = None
res["blocks_fast"] = blocks; res["overlap_fast_vs_parallel"] = overlap
splits = {}
for n2, n4 in SPLITS:
    a, b = blocks[f"FD002_n{n2}"], blocks[f"FD004_n{n4}"]
    row = {"split": [n2, n4], "FD002": a, "FD004": b}
    if a is not None and b is not None:
        row["joint"] = a["plan_P_correct"] * b["plan_P_correct"]
    elif b is not None:
        row["joint_upper_bound"] = b["plan_P_correct"]
    elif a is not None:
        row["joint_upper_bound"] = a["plan_P_correct"]
    splits[f"{n2}-{n4}"] = row
res["splits"] = splits
known = {k: v["joint"] for k, v in splits.items() if "joint" in v}
bk = max(known, key=lambda k: round(known[k], 12))
undecided = [k for k, v in splits.items() if "joint" not in v and v.get("joint_upper_bound", 0) >= known[bk] - 1e-12]
res["best_known_split"] = bk; res["undetermined_splits_that_could_win"] = undecided
if not undecided:
    s = splits[bk]
    q5 = {"split": s["split"], "FD002": {"family": s["FD002"]["family"], "params": s["FD002"]["params"]}, "FD004": {"family": s["FD004"]["family"], "params": s["FD004"]["params"]}}
    res["Q5"] = q5
    res["Q5_equals_Q4"] = q5["split"] == [4, 4] and all(q5[ds]["family"] == "Q4" for ds in ["FD002", "FD004"])
out = Path(sys.argv[1]); assert not out.exists(); out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in res.items() if k != "blocks_fast"}, indent=1, ensure_ascii=False))
for k, v in blocks.items(): print(k, v and (v["family"], v["params"], v["plan_P_correct"], v["rejection_region_f"], v["n_tied_12dp"], v["Q4"]["plan_P_correct"]))
