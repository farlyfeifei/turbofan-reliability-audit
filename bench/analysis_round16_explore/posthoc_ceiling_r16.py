#!/usr/bin/env python3
"""Round-16 POST-HOC ceiling analysis (reads labels/ ; post-hoc only, not used for preregistration of round-16 designs).
Question: the joint P(18) of any design is <= P(FD002 drop_s11 declared 超限 correctly). Compute, for the FD002 drop_s11
frame under the V1 anchor (M=20, k_prev=0) and the full frame (no anchor, M=21, k_prev=0), the post-hoc power of the
level-0.05 deterministic count test and of the randomized boundary test, for n = 3..7. Also FD004.
Output: posthoc_ceiling_r16.json"""
import json, time, itertools
import numpy as np
from pathlib import Path
from common16 import *

HERE = Path(__file__).resolve().parent
t0 = time.time()
P = public_structure()
Y = labels_posthoc()
lost = P["lost"]
out = {"note": __doc__}
res = {}
for ds, anchor_opts in [("FD002", ["V1", "none"]), ("FD004", ["V1", "none"])]:
    for anc in anchor_opts:
        if anc == "V1":
            a = P["anchors"][ds]
            fr = sorted(u for u in lost[(ds, "drop_s11")] if u != a)
            k_prev = Y[(ds, a)] if a in lost[(ds, "drop_s11")] else 0
        else:
            fr = sorted(lost[(ds, "drop_s11")]); k_prev = 0
        M = len(fr); K0 = P["cap"][ds] - k_prev
        yt = np.array([Y[(ds, u)] for u in fr])
        K = int(yt.sum())
        for n in [3, 4, 5, 6, 7]:
            for g in ([0.0, 0.5, 1.0, 1.35, 2.0] if ds == "FD002" else [0.0, 0.5, 1.0, 2.3]):
                w = [size_trunc(p, g) for p in [P["pf"][(ds, u)] for u in fr]]
                tab = subset_table(w, n)
                ind = tab["ind"]
                best = np.zeros(n + 1); arr = []
                for kk in range(0, K0 + 1):
                    for A in itertools.combinations(range(M), kk):
                        f = ind[:, list(A)].sum(1).round().astype(int) if kk else np.zeros(len(ind), int)
                        arr.append([tab["pv"][f >= x].sum() for x in range(n + 1)])
                arr = np.array(arr); best = arr.max(0)
                fmin = min([f for f in range(n + 1) if best[f] <= ALPHA + 1e-12], default=None)
                ftrue = ind @ yt
                pdet = float(tab["pv"][ftrue >= fmin].sum()) if fmin is not None else 0.0
                phi = 0.0
                if fmin is not None and fmin >= 1:
                    fb = fmin - 1
                    lo, hi = 0.0, 1.0
                    for _ in range(50):
                        mid = (lo + hi) / 2
                        if (arr[:, fmin] + mid * arr[:, fb]).max() <= ALPHA + 1e-15:
                            lo = mid
                        else:
                            hi = mid
                    phi = lo
                    prand = pdet + phi * float(tab["pv"][ftrue == fb].sum())
                else:
                    prand = pdet
                res[f"{ds}|anchor={anc}|n={n}|g={g}"] = {"M": M, "k_prev": k_prev, "K_frame_posthoc": K, "fmin": fmin,
                                                        "phi": phi, "power_det": pdet, "power_rand": prand,
                                                        "max_typeI_det": float(best[fmin]) if fmin is not None else None}
                print(f"{ds} anchor={anc} n={n} g={g} K={K} fmin={fmin} phi={phi:.4f} det={pdet:.4f} rand={prand:.4f}", flush=True)
out["cells"] = res
out["elapsed_sec"] = round(time.time() - t0, 1)
json.dump(out, open(HERE / "posthoc_ceiling_r16.json", "w"), indent=1, ensure_ascii=False)
print("WROTE", out["elapsed_sec"])
