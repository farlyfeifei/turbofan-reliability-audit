#!/usr/bin/env python3
"""Debug (new file): independently recompute planning P(drop_s11 correct | both anchors 0) for Q5 scales with the
round-15 fast_v2 building blocks, printing components."""
import sys, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor_design_public_round15_fast_v2 as A

for ds, anchor in [("FD002", 62), ("FD004", 67)]:
    kind = "Q5"
    s11 = A.lost[(ds, "drop_s11")]
    frame = sorted(u for u in s11 if u != anchor)
    probs, bits, rej, maxp = A.test_info(kind, ds, frame, 4, 0)
    M = len(frame)
    keys = [k for k in A.lost if k[0] == ds]
    special = [u for u in sorted({u for k in keys for u in A.lost[k]}) if any(u in A.lost[k] for k in keys if k != (ds, "drop_s11"))]
    excl = [u for u in s11 if u not in special]
    print(ds, "M", M, "special in frame", [u for u in special if u in frame], "rej", rej)
    tot = 0.0
    cnt_dec = {}
    for si in range(len(probs)):
        S = [frame[i] for i in range(M) if bits[si, i]]
        R = [u for u in frame if u not in S]
        Sx = [u for u in S if u in excl]; Rx = [u for u in R if u in excl]
        Ss = [u for u in S if u in special]; Rs = [u for u in R if u in special]
        dS = A.pb_pmf([A.pf[(ds, u)] for u in Sx]); dR = A.pb_pmf([A.pf[(ds, u)] for u in Rx])
        for spat in itertools.product([0, 1], repeat=len(Ss) + len(Rs)):
            ys = dict(zip(Ss + Rs, spat))
            psp = 1.0
            for u in Ss + Rs:
                q = A.pf[(ds, u)]; psp *= q if ys[u] == 1 else 1 - q
            for a, pa in enumerate(dS):
                f = a + sum(ys[u] for u in Ss)
                kk = f; un = len(R)
                if kk > A.CAP[ds]: dd = "o"
                elif kk + un <= A.CAP[ds]: dd = "u"
                else: dd = "o" if rej[f] else "i"
                m = A.CAP[ds] + 1 - f - sum(ys[u] for u in Rs)
                pov = 1.0 if m <= 0 else (0.0 if m > len(dR) - 1 else float(dR[m:].sum()))
                good = pov if dd == "o" else ((1 - pov) if dd == "u" else 0.0)
                tot += probs[si] * psp * pa * good
                cnt_dec[dd] = cnt_dec.get(dd, 0) + probs[si] * psp * pa
    print(ds, "P(s11 correct | anchors0)", tot, cnt_dec)
