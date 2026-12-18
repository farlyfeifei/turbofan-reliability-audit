#!/usr/bin/env python3
"""Round-16 PUBLIC-ONLY screening of fixed-n cells (V1 anchors, k_prev=0): exact worst-case Type I by f,
largest admissible randomized boundary probability, and planning power (Y ~ Bern(prob_full), anchors Y=0).
Reads config/locked.json and public/ only."""
import json, time
import numpy as np
from common16 import *
HERE = Path(__file__).resolve().parent

t0 = time.time()
P = public_structure()
plan_p = {}
cells = {}
for ds, gammas in [("FD002", [0.0, 0.5, 1.0, 1.35, 2.0]), ("FD004", [0.0, 0.25, 0.5, 1.0, 2.3])]:
    a = P["anchors"][ds]
    fr = sorted(u for u in P["lost"][(ds, "drop_s11")] if u != a)
    pf = np.array([P["pf"][(ds, u)] for u in fr])
    M = len(fr); K0 = P["cap"][ds]
    H = h0_sets(M, K0)
    for n in [3, 4, 5, 6]:
        for g in gammas:
            w = [size_trunc(p, g) for p in pf]
            tab = subset_table(w, n)
            F = f_matrix(tab, H)
            pmax = [float(((F >= f) @ tab["pv"]).max()) for f in range(n + 1)]
            # planning power
            Fp = np.rint(tab["ind"] @ pf).astype(int)
            # planning model: P(F >= f | S) = Poisson-binomial tail over sampled units; weight by design prob
            pb = np.zeros((len(Fp), n + 1))
            for j, c in enumerate(tab["combs"]):
                d = np.zeros(n + 1); d[0] = 1.0
                for i in c:
                    p = pf[i]; d[1:] = d[1:] * (1 - p) + d[:-1] * p; d[0] *= (1 - p)
                pb[j] = d
            cum = np.cumsum(pb[:, ::-1], axis=1)[:, ::-1]  # cum[j, f] = P(F >= f | S_j)
            # randomized boundary: reject f>=f*+1 always, f==f* with prob phi
            fstar_det = min([f for f in range(n + 1) if pmax[f] <= ALPHA + 1e-12], default=None)
            rnd = None
            if fstar_det is not None and fstar_det >= 1:
                fb = fstar_det - 1
                pge_b = (F >= fb) @ tab["pv"]
                peq_b = (F == fb) @ tab["pv"]
                # largest phi with max_h [P(f>=fb+1) + phi P(f==fb)] <= alpha
                lo, hi = 0.0, 1.0
                for _ in range(60):
                    mid = (lo + hi) / 2
                    if (pge_b - peq_b + mid * peq_b).max() <= ALPHA + 1e-15:
                        lo = mid
                    else:
                        hi = mid
                phi = lo
                pow_det = float(tab["pv"] @ cum[:, fstar_det])
                pow_rnd = float(tab["pv"] @ (cum[:, fstar_det] + phi * (cum[:, fb] - cum[:, fb + 1])))
                rnd = {"boundary_f": fb, "phi": phi, "plan_power_det": pow_det, "plan_power_rand": pow_rnd,
                       "max_typeI_rand": float((pge_b - peq_b + phi * peq_b).max())}
            cells[f"{ds}|n={n}|g={g}"] = {"M": M, "K0": K0, "p_by_f_max": pmax, "det_reject_fmin": fstar_det,
                                          "plan_power_det": float(tab["pv"] @ cum[:, fstar_det]) if fstar_det is not None else 0.0,
                                          "randomized": rnd}
            r = cells[f"{ds}|n={n}|g={g}"]
            print(f"{ds} n={n} g={g}: fmin={fstar_det} pmax={[round(x,5) for x in pmax]} plan={r['plan_power_det']:.4f} "
                  f"rand={None if rnd is None else (rnd['boundary_f'], round(rnd['phi'],4), round(rnd['plan_power_rand'],4))}", flush=True)
out = {"note": __doc__, "cells": cells, "elapsed_sec": round(time.time() - t0, 1)}
json.dump(out, open("public_screen_cells_r16.json", "w"), indent=1, ensure_ascii=False)
print("WROTE public_screen_cells_r16.json", out["elapsed_sec"])
