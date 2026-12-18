#!/usr/bin/env python3
"""Round-13 resume check (new file, read-only on existing files): after preregistration, the fast design run completed
FD002_n6 (09:10) and the parallel run completed 8/10 blocks (FD002_n5, FD002_n6 missing). Compare all blocks available in
both runs candidate by candidate, and report the FD002_n6 best candidate and the (6,2) joint planning value."""
import json
from pathlib import Path
B = Path(__file__).resolve().parents[1]
fast = B.parent / "turbofan-audit-r13/parts_fast_round13"
par = B / "analysis_round13/parts_round13"
out = {"overlap": {}}
for blk in ["FD002_n2", "FD002_n3", "FD002_n4", "FD002_n5", "FD002_n6", "FD004_n2", "FD004_n3", "FD004_n4", "FD004_n5", "FD004_n6"]:
    f = fast / f"{blk}.json"; p = par / f"{blk}.json"
    if not (f.exists() and p.exists()):
        out["overlap"][blk] = {"fast": f.exists(), "parallel": p.exists()}
        continue
    F = json.loads(f.read_text()); P = json.loads(p.read_text())
    keys = [k for k in F if k in P]
    md = 0.0; same_rej = True
    for k in keys:
        md = max(md, abs(F[k]["plan_P_correct"] - P[k]["plan_P_correct"]))
        if F[k]["rejection_region_f"] != P[k]["rejection_region_f"]:
            same_rej = False
    out["overlap"][blk] = {"n_keys_fast": len(F), "n_keys_parallel": len(P), "n_common": len(keys), "max_abs_diff": md, "same_rejection": same_rej}
F6 = json.loads((fast / "FD002_n6.json").read_text())
best = max(F6.items(), key=lambda kv: kv[1]["plan_P_correct"])
out["FD002_n6_best"] = {"key": best[0], **{k: best[1][k] for k in ["plan_P_correct", "rejection_region_f"]}}
f4n2 = json.loads((fast / "FD004_n2.json").read_text())
b2 = max(f4n2.items(), key=lambda kv: kv[1]["plan_P_correct"])
out["FD004_n2_best"] = {"key": b2[0], "plan_P_correct": b2[1]["plan_P_correct"]}
out["split_6_2_joint"] = best[1]["plan_P_correct"] * b2[1]["plan_P_correct"]
out["split_4_4_joint_prereg"] = 0.7122841166935163
o = Path(__file__).with_suffix(".json")
assert not o.exists()
o.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
