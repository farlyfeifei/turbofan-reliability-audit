#!/usr/bin/env python3
"""Round-15 PUBLIC-ONLY anchor search, split into parts for parallelism (new file).
Uses evaluate() from anchor_design_public_round15_fast_v3.py unchanged. Usage: part.py <part_index> <n_parts>.
Writes anchor_design_public_round15_part<part_index>.json (refuses to overwrite)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import anchor_design_public_round15_fast_v3 as A

pi, nparts = int(sys.argv[1]), int(sys.argv[2])
combos = [(a, b) for a in A.ANCH_CANDS["FD002"] for b in A.ANCH_CANDS["FD004"]]
mine = [c for i, c in enumerate(combos) if i % nparts == pi]
outp = HERE / f"anchor_design_public_round15_part{pi}.json"
assert not outp.exists()
res = {"note": __doc__, "part": pi, "n_parts": nparts, "results": {}}
for a2, a4 in mine:
    for kind in ["Q5", "Q4"]:
        r = A.evaluate({"FD002": a2, "FD004": a4}, kind)
        res["results"][f"{kind}|{a2}|{a4}"] = r
        print(kind, a2, a4, "FD002 s11 %.6f all %.6f | FD004 s11 %.6f all %.6f | joint %.6f | joint|anchors0 %s" % (
            r["FD002"]["P_s11"], r["FD002"]["P_all"], r["FD004"]["P_s11"], r["FD004"]["P_all"], r["joint_P_all18"],
            r["joint_P_all18_given_anchors0"]), flush=True)
outp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("wrote", outp)
