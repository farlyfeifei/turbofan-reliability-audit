#!/usr/bin/env python3
"""Round-17 PUBLIC-ONLY budget ledger: conservative status of all 18 scenarios, which reviews can settle drop_s20,
and the exact Type-I / planning cells for FD002 drop_s11 with n = 3..7 draws (anchor frame M=20 and full frame M=21),
plus the conditional-anchor option. Planning model: Y ~ indep Bern(public prob_full). No labels/frozen read."""
import json, time
import numpy as np
from common17 import *

t0 = time.time()
P = public_structure()
lost, pf, cap = P["lost"], P["pf"], P["cap"]
out = {"note": __doc__, "B": P["B"], "cap": cap}

# initial conservative status
init = {}
for k, L in sorted(lost.items()):
    ds = k[0]
    init[f"{k[0]}/{k[1]}"] = "未超限" if len(L) <= cap[ds] else "证据不足"
out["initial_conservative"] = init
undecided = [k for k, v in init.items() if v == "证据不足"]
out["initially_undecided"] = undecided

# drop_s20 settlement: s20 is 未超限 conservatively iff at least (#reviewed members with Y=0) >= 1 (since |L20|-cap = 1)
s20 = {}
for ds in ["FD002", "FD004"]:
    L20 = lost[(ds, "drop_s20")]
    s20[ds] = {"lost": L20, "n_lost": len(L20), "cap": cap[ds], "zeros_needed_for_conservative_未超限": len(L20) - cap[ds],
               "members_in_drop_s11": [u for u in L20 if u in lost[(ds, "drop_s11")]],
               "members_not_in_drop_s11": [u for u in L20 if u not in lost[(ds, "drop_s11")]],
               "plan_P_Y0": {str(u): 1 - pf[(ds, u)] for u in L20}}
out["drop_s20"] = s20
print(json.dumps(s20, ensure_ascii=False))
print("undecided", undecided)

cells = {}
for frame_name, excl in [("anchor62_frame", [62]), ("full_frame", [])]:
    fr = sorted(u for u in lost[("FD002", "drop_s11")] if u not in excl)
    M = len(fr)
    pfs = np.array([pf[("FD002", u)] for u in fr])
    H = h0_indicators(M, cap["FD002"])
    for n in range(3, 8):
        for (c, g) in [(0.8, 0.0), (0.8, 1.0), (0.8, 1.35), (0.8, 2.0), (0.7, 2.0), (0.8, 3.0)]:
            w = [size_trunc(p, g, c) for p in pfs]
            tab = subset_table(w, n)
            G, E = typeI_curves_count(tab, cap["FD002"], H)
            curve = G.max(0).tolist()
            fmin = min([x for x in range(n + 1) if curve[x] <= ALPHA + 1e-12], default=None)
            phi = phi_for(G, E, fmin)
            # planning power
            pd_, pr_ = 0.0, 0.0
            for j in range(len(tab["pv"])):
                idx = np.where(tab["ind"][j] > 0)[0]
                d = np.zeros(n + 1); d[0] = 1.0
                for i in idx:
                    p = pfs[i]; d[1:] = d[1:] * (1 - p) + d[:-1] * p; d[0] *= (1 - p)
                if fmin is not None:
                    pd_ += tab["pv"][j] * d[fmin:].sum()
                    pr_ += tab["pv"][j] * (d[fmin:].sum() + phi * d[fmin - 1])
            cells[f"{frame_name}|n={n}|c={c}|g={g}"] = {"M": M, "fmin": fmin, "typeI_at_fmin": curve[fmin] if fmin is not None else None,
                                                     "phi": phi, "p_by_f_max": curve, "plan_det": float(pd_), "plan_rand": float(pr_)}
            print(frame_name, n, c, g, "fmin", fmin, "phi", round(phi, 4), "det", round(pd_, 4), "rand", round(pr_, 4), round(time.time() - t0, 1), flush=True)
out["FD002_cells"] = cells
out["elapsed_sec"] = round(time.time() - t0, 1)
json.dump(out, open("public_budget_ledger_r17.json", "w"), indent=1, ensure_ascii=False)
print("WROTE", out["elapsed_sec"])
