#!/usr/bin/env python3
"""Round-8 PUBLIC-ONLY: critical values of exact tests (no labels). For reference in supplement preregistration."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_common_public_round8 import *
out = {}
for ds in ["FD002", "FD004"]:
    s11 = lost[(ds, "drop_s11")]
    A, = [None]
    ids = {s[1] for s in lost if s[0] == ds and s[1] != "drop_s11"}
    Ash = [u for u in s11 if any(u in lost[(ds, sid)] for sid in ids)]
    Bx = [u for u in s11 if u not in Ash]
    a = ANCH[ds]
    for kf, tag in [(0, "anchor0"), (1, "anchor1")]:
        for n in range(2, 7):
            # SRS from all unrevealed lost (anchor removed)
            M = len(s11) - 1
            crit = next((f for f in range(n + 1) if tail_ge(M, cap[ds] - kf, n, f) <= ALPHA), None)
            # exclusive only, anchor removed (anchor is shared)
            ME = len(Bx)
            critE = next((f for f in range(n + 1) if tail_ge(ME, cap[ds] - kf, n, f) <= ALPHA), None)
            out[f"{ds}_{tag}_n{n}"] = {"srs_M": M, "srs_crit_f": crit, "excl_M": ME, "excl_crit_f": critE}
for k, v in out.items():
    print(k, v)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
