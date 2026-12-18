#!/usr/bin/env python3
"""Round-16 PUBLIC-ONLY planning screen: keep the FD002 anchor (unit 62) but do NOT spend the FD004 anchor up front.
FD004 drop_s20 is settled conservatively if a sampled FD004 drop_s11 unit that is a drop_s20 member turns out Y=0.
Designs (FD004 first, up to n_max draws from the full FD004 drop_s11 frame M=20; S1-like early stops):
  H1: FD004 up to 5 draws; if FD004 drop_s20 still unsettled and budget remains, spend 1 review on the V1 FD004 anchor 67;
      remaining budget to FD002 drop_s11 (V1 frame M=20).
  H0: same but never spend the anchor (only incidental settlement).
Planning model Y ~ Bernoulli(public prob_full), independent; FD002 anchor Y=0.
Memory note: H0 sets enumerated with |A| <= K0 by combinations; F computed subset-wise to bound memory."""
import json, time, itertools
import numpy as np
from pathlib import Path
from common16 import *

HERE = Path(__file__).resolve().parent
t0 = time.time()
P = public_structure()
lost = P["lost"]
out = {"note": __doc__}

fr4 = sorted(lost[("FD004", "drop_s11")])
M4 = len(fr4)
pf4 = np.array([P["pf"][("FD004", u)] for u in fr4])
mem4 = [fr4.index(u) for u in lost[("FD004", "drop_s20")] if u in fr4]
a67 = fr4.index(67)
fr2 = sorted(u for u in lost[("FD002", "drop_s11")] if u != 62)
pf2 = np.array([P["pf"][("FD002", u)] for u in fr2])
print("FD004 full frame", M4, "members", [fr4[i] for i in mem4], "67 idx", a67)


def pvals_by_f(weights, n, K0, k_prev=0):
    """max over H0 sets |A|<=K0-k_prev of P(f>=x) for each x, computed per H0 set to save memory."""
    M = len(weights)
    tab = subset_table(weights, n)
    ind = tab["ind"]
    best = np.zeros(n + 1)
    for kk in range(0, K0 - k_prev + 1):
        for A in itertools.combinations(range(M), kk):
            f = ind[:, list(A)].sum(1).round().astype(int) if kk else np.zeros(len(ind), int)
            for x in range(n + 1):
                pr = tab["pv"][f >= x].sum()
                if pr > best[x]:
                    best[x] = pr
    return best, tab


def rand_phi(weights, n, K0):
    best, tab = pvals_by_f(weights, n, K0)
    fmin = min([f for f in range(n + 1) if best[f] <= ALPHA + 1e-12], default=None)
    phi = 0.0
    if fmin is not None and fmin >= 1:
        fb = fmin - 1
        M = len(weights); ind = tab["ind"]
        base_eq = []
        mx = 0.0
        lo, hi = 0.0, 1.0
        # compute per H0 set P(f>=fmin), P(f==fb)
        arr = []
        for kk in range(0, K0 + 1):
            for A in itertools.combinations(range(M), kk):
                f = ind[:, list(A)].sum(1).round().astype(int) if kk else np.zeros(len(ind), int)
                arr.append((tab["pv"][f >= fmin].sum(), tab["pv"][f == fb].sum()))
        arr = np.array(arr)
        for _ in range(50):
            mid = (lo + hi) / 2
            if (arr[:, 0] + mid * arr[:, 1]).max() <= ALPHA + 1e-15:
                lo = mid
            else:
                hi = mid
        phi = lo
    return best.tolist(), fmin, phi, tab


# FD002 planning powers on V1 frame
fd2 = {}
for n, g in [(3, 1.35), (4, 1.35), (5, 0.5), (6, 0.5)]:
    pw = lib_pow = None
    w = [size_trunc(p, g) for p in pf2]
    best, fmin, phi, tab = rand_phi(w, n, 5)
    vals_det = []; vals_r = []
    for c in tab["combs"]:
        d = np.zeros(n + 1); d[0] = 1.0
        for i in c:
            p = pf2[i]; d[1:] = d[1:] * (1 - p) + d[:-1] * p; d[0] *= (1 - p)
        vals_det.append(d[fmin:].sum() if fmin is not None else 0.0)
        vals_r.append((d[fmin:].sum() if fmin is not None else 0.0) + (phi * d[fmin - 1] if fmin else 0.0))
    fd2[f"n={n}|g={g}"] = {"fmin": fmin, "phi": phi, "p_by_f_max": best, "plan_det": float(tab["pv"] @ np.array(vals_det)),
                           "plan_rand": float(tab["pv"] @ np.array(vals_r))}
    print("FD002", n, g, fd2[f"n={n}|g={g}"], round(time.time() - t0, 1), flush=True)
out["FD002_V1frame"] = fd2

# FD004 full-frame cells
fd4 = {}
for n in [3, 4, 5, 6]:
    for g in [0.0, 0.5, 1.0, 2.3]:
        w = [size_trunc(p, g) for p in pf4]
        best, fmin, phi, tab = rand_phi(w, n, 4)
        fd4[f"n={n}|g={g}"] = {"fmin": fmin, "phi": phi, "p_by_f_max": best}
        print("FD004full", n, g, "fmin", fmin, "phi", round(phi, 4), [round(x, 5) for x in best], round(time.time() - t0, 1), flush=True)
out["FD004_fullframe_cells"] = fd4
out["elapsed_sec"] = round(time.time() - t0, 1)
json.dump(out, open(HERE / "public_screen_oneanchor_r16.json", "w"), indent=1, ensure_ascii=False)
print("WROTE", out["elapsed_sec"])
