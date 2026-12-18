#!/usr/bin/env python3
"""Round-17 PUBLIC-ONLY helpers (reads config/locked.json and public/ only; never labels/ or frozen/)."""
from __future__ import annotations
import itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.r9_common import subset_probabilities  # noqa

ALPHA = 0.05


def public_structure():
    cfg = json.loads((ROOT / "config/locked.json").read_text())
    sc = json.loads((ROOT / cfg["paths"]["public_scenarios"]).read_text())
    lost = {(s["dataset"], s["scenario_id"]): sorted(int(u) for u in s["lost_alarm_units"]) for s in sc}
    df = pd.read_csv(ROOT / cfg["paths"]["public_alarm_diff"])
    pf = {}
    for ds, u, a in zip(df["dataset"], df["unit"], df["prob_full"]):
        pf.setdefault((str(ds), int(u)), float(a))
    import math
    cap = {}
    for ds, N in cfg["N"].items():
        L = cfg["budget_and_limit_HYPOTHESIS"]["L_rate"]
        c = int(math.floor(L * N + 1e-12))
        while (c + 1) / N <= L: c += 1
        while c / N > L: c -= 1
        cap[ds] = c
    return {"lost": lost, "pf": pf, "cap": cap, "B": cfg["budget_and_limit_HYPOTHESIS"]["B_total_reveals"]}


def size_trunc(p, gamma, c):
    return min(float(p), c) ** gamma


def subset_table(weights, n):
    w = [float(x) for x in weights]
    probs = subset_probabilities(w, n)
    masks = list(probs)
    pv = np.array([probs[m] for m in masks])
    M = len(w)
    ind = np.zeros((len(masks), M), dtype=np.int8)
    for j, m in enumerate(masks):
        for i in range(M):
            if (m >> i) & 1:
                ind[j, i] = 1
    return {"masks": masks, "pv": pv, "ind": ind, "M": M, "n": n}


def h0_indicators(M, K0):
    rows = []
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            v = np.zeros(M, dtype=np.int8)
            if kk: v[list(A)] = 1
            rows.append(v)
    return np.array(rows, dtype=np.int8)


def typeI_curves_count(tab, K0, H=None, chunk=400):
    """For count thresholds: returns
       curve_ge[x] = max_A P(f >= x | A);  base[x] = max_A P(f >= x | A) is curve_ge;
       For boundary randomization at f == fb: returns, for each fb, max over A of P(f>=fb+1)+phi*P(f==fb) is handled outside.
    Also returns per-H0 arrays P(f>=x) and P(f==x) stacked: G[a, x] = P(f>=x|A_a), E[a,x] = P(f==x|A_a)."""
    if H is None: H = h0_indicators(tab["M"], K0)
    n = tab["n"]
    indT = tab["ind"].T.astype(np.int16)
    Gs, Es = [], []
    for a in range(0, H.shape[0], chunk):
        F = H[a:a + chunk].astype(np.int16) @ indT
        G = np.stack([(F >= x) @ tab["pv"] for x in range(n + 1)], axis=1)
        E = np.stack([(F == x) @ tab["pv"] for x in range(n + 1)], axis=1)
        Gs.append(G); Es.append(E)
    return np.vstack(Gs), np.vstack(Es)


def phi_for(G, E, fmin):
    if fmin is None or fmin < 1: return 0.0
    base = G[:, fmin]; eq = E[:, fmin - 1]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (base + mid * eq).max() <= ALPHA + 1e-15: lo = mid
        else: hi = mid
    return lo


def rand_boundary(curve, F, pv, fmin):
    if fmin is None or fmin < 1: return 0.0
    fb = fmin - 1
    base = (F >= fmin) @ pv
    eq = (F == fb) @ pv
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (base + mid * eq).max() <= ALPHA + 1e-15: lo = mid
        else: hi = mid
    return lo
