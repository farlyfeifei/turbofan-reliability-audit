#!/usr/bin/env python3
"""Round-16 PUBLIC-ONLY planning screen: designs that do NOT spend the two drop_s20 anchor reviews and instead spend
those reviews inside the drop_s11 frames (M=21 / 20, no pre-revealed unit, k_prev=0), relying on sampled drop_s20 members
turning out Y=0 to settle drop_s20 conservatively. Planning model Y ~ Bernoulli(public prob_full), independent.
Conservative settlement rules (public structure):
  FD002 drop_s20 lost = {41,43,62,99,146,158}; settled 未超限 iff at least one reviewed member has Y=0 (cap 5, |L|=6);
     members inside drop_s11 frame: 41,43,62,146,158.
  FD004 drop_s20 lost = {67,111,121,159,224}; settled iff at least one reviewed member has Y=0 (cap 4, |L|=5);
     members inside drop_s11: 67,121,159,224 (111 not in drop_s11).
  Other scenarios are conservatively 未超限 before any review (checked in output).
Also a hybrid: keep one anchor. Output: public_screen_noanchor_r16.json."""
import json, time, itertools
import numpy as np
from pathlib import Path
from common16 import *

HERE = Path(__file__).resolve().parent
t0 = time.time()
P = public_structure()
lost = P["lost"]
init = {}
cfg, ai = public_input()
st = BoundState(ai)
init = {f"{k[0]}/{k[1]}": st.decision(k) for k in sorted(st.lost)}

MEM = {"FD002": [u for u in lost[("FD002", "drop_s20")] if u in lost[("FD002", "drop_s11")]],
       "FD004": [u for u in lost[("FD004", "drop_s20")] if u in lost[("FD004", "drop_s11")]]}
FR = {ds: sorted(lost[(ds, "drop_s11")]) for ds in ["FD002", "FD004"]}
out = {"note": __doc__, "initial_conservative": init, "members_in_s11": MEM,
       "frames_full": {ds: FR[ds] for ds in FR}, "cap": P["cap"]}
print(init)
print(MEM, {ds: len(FR[ds]) for ds in FR})

cells = {}
for ds, gammas in [("FD002", [0.0, 0.5, 1.0, 1.35, 2.0, 2.5]), ("FD004", [0.0, 0.25, 0.5, 1.0, 2.0, 2.3, 3.0])]:
    fr = FR[ds]; M = len(fr); K0 = P["cap"][ds]
    pf = np.array([P["pf"][(ds, u)] for u in fr])
    mem_idx = [fr.index(u) for u in MEM[ds]]
    H = h0_sets(M, K0)
    for n in [4, 5, 6, 7]:
        for g in gammas:
            tab = subset_table([size_trunc(p, g) for p in pf], n)
            F = f_matrix(tab, H)
            pmax = [float(((F >= f) @ tab["pv"]).max()) for f in range(n + 1)]
            fmin = min([f for f in range(n + 1) if pmax[f] <= ALPHA + 1e-12], default=None)
            # randomized boundary
            phi = 0.0; fb = None
            if fmin is not None and fmin >= 1:
                fb = fmin - 1
                base = (F >= fmin) @ tab["pv"]; pe = (F == fb) @ tab["pv"]
                lo, hi = 0.0, 1.0
                for _ in range(50):
                    mid = (lo + hi) / 2
                    if (base + mid * pe).max() <= ALPHA + 1e-15:
                        lo = mid
                    else:
                        hi = mid
                phi = lo
            # planning: per subset, P(reject) and P(reject & drop_s20 settled)
            pr_rej = 0.0; pr_joint = 0.0; pr_settled = 0.0
            for j, c in enumerate(tab["combs"]):
                d = np.zeros(n + 1); d[0] = 1.0
                for i in c:
                    p = pf[i]; d[1:] = d[1:] * (1 - p) + d[:-1] * p; d[0] *= (1 - p)
                rj = d[fmin:].sum() + (phi * d[fb] if fb is not None else 0.0)
                # P(settled) = 1 - prod_{members in S} pf
                q_none = 1.0
                for i in c:
                    if i in mem_idx:
                        q_none *= pf[i]
                ps = 1 - q_none
                # joint: enumerate outcomes of members (few) exactly
                mems = [i for i in c if i in mem_idx]
                joint = 0.0
                for yc in itertools.product([0, 1], repeat=len(mems)):
                    pm = 1.0
                    for yy, i in zip(yc, mems):
                        pm *= pf[i] if yy == 1 else (1 - pf[i])
                    settled = any(yy == 0 for yy in yc)
                    # distribution of failures among non-members
                    others = [i for i in c if i not in mem_idx]
                    dd = np.zeros(len(others) + 1); dd[0] = 1.0
                    for i in others:
                        p = pf[i]; dd[1:] = dd[1:] * (1 - p) + dd[:-1] * p; dd[0] *= (1 - p)
                    fm = sum(yc)
                    # reject prob given member outcomes
                    r = 0.0
                    for fo in range(len(others) + 1):
                        f = fm + fo
                        if f >= fmin:
                            r += dd[fo]
                        elif fb is not None and f == fb:
                            r += phi * dd[fo]
                    if settled:
                        joint += pm * r
                    # also unconditional reject check
                pr_rej += tab["pv"][j] * rj
                pr_settled += tab["pv"][j] * ps
                pr_joint += tab["pv"][j] * joint
            cells[f"{ds}|n={n}|g={g}"] = {"M": M, "K0": K0, "p_by_f_max": pmax, "fmin": fmin, "boundary": fb, "phi": phi,
                                          "plan_P_reject": pr_rej, "plan_P_s20_settled": pr_settled,
                                          "plan_P_reject_and_settled": pr_joint}
            print(f"{ds} n={n} g={g} fmin={fmin} phi={phi:.4f} rej={pr_rej:.4f} settled={pr_settled:.4f} joint={pr_joint:.4f} [{time.time()-t0:.0f}s]", flush=True)
out["cells"] = cells
# combinations with total drop_s11 reviews = 10 (no anchors) and 9 (one anchor kept) -- reported as products; hybrid handled separately
combos = {}
for k2, c2 in cells.items():
    ds2, n2s, g2s = k2.split("|")
    if ds2 != "FD002":
        continue
    n2 = int(n2s.split("=")[1])
    for k4, c4 in cells.items():
        ds4, n4s, g4s = k4.split("|")
        if ds4 != "FD004":
            continue
        n4 = int(n4s.split("=")[1])
        if n2 + n4 == 10:
            combos[f"{k2} || {k4}"] = c2["plan_P_reject_and_settled"] * c4["plan_P_reject_and_settled"]
out["noanchor_fixed_split_joint_planning"] = combos
for k, v in sorted(combos.items(), key=lambda kv: -kv[1])[:10]:
    print("combo", k, round(v, 4))
out["elapsed_sec"] = round(time.time() - t0, 1)
json.dump(out, open(HERE / "public_screen_noanchor_r16.json", "w"), indent=1, ensure_ascii=False)
print("WROTE", out["elapsed_sec"])
