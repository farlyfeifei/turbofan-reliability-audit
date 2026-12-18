#!/usr/bin/env python3
"""Round-16 shared exact-enumeration helpers (new file).

PUBLIC-ONLY mode by default: reads config/locked.json and public/ only.
Labels are loaded only by functions explicitly named *_posthoc (post-hoc audit stage).
Never used by agents at run time.
"""
from __future__ import annotations
import itertools, json, sys, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served

ALPHA = 0.05
C_TRUNC = 0.8


def public_input():
    cfg = load_locked_config(); hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai = {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
          "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
          "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
          "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
          "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
          "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}
    return cfg, ai


def public_structure():
    """Returns lost sets, prob_full, caps, V1 anchors (public)."""
    cfg, ai = public_input()
    st = BoundState(ai)
    df = ai["alarm_diff"]
    pf = {}
    for ds, u, a in zip(df["dataset"], df["unit"], df["prob_full"]):
        pf.setdefault((str(ds), int(u)), float(a))
    anchors = {}
    for ds in ["FD002", "FD004"]:
        s20 = st.lost[(ds, "drop_s20")]
        anchors[ds] = min(s20, key=lambda u: (-n_scenarios_served(st, ds, u), u))
    return {"lost": dict(st.lost), "pf": pf, "cap": dict(st.cap), "anchors": anchors, "N": dict(st.N)}


def labels_posthoc():
    import pandas as pd
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    return {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}


def size_trunc(p, gamma, c=C_TRUNC):
    return min(float(p), c) ** gamma


def subset_table(weights, n):
    """All n-subsets: masks (uint32 array), design prob (float array), indicator matrix (nsub, M)."""
    M = len(weights)
    w = np.asarray(weights, float)
    combs = np.array(list(itertools.combinations(range(M), n)), dtype=np.int64)
    ind = np.zeros((len(combs), M), dtype=np.float32)
    rows = np.repeat(np.arange(len(combs)), n)
    ind[rows, combs.ravel()] = 1.0
    # design probability via DP over masks (dict) then map
    from agents.r9_common import subset_probabilities
    probs = subset_probabilities(list(w), n)
    masks = np.zeros(len(combs), dtype=np.int64)
    for j, c in enumerate(combs):
        m = 0
        for i in c:
            m |= 1 << int(i)
        masks[j] = m
    pv = np.array([probs[int(m)] for m in masks])
    return {"combs": combs, "ind": ind, "masks": masks, "pv": pv, "M": M, "n": n}


def h0_sets(M, K0):
    """All failure sets with |A| <= K0, as uint8 indicator rows (memory-light)."""
    out = []
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            v = np.zeros(M, dtype=np.uint8); v[list(A)] = 1
            out.append(v)
    return np.array(out, dtype=np.uint8)  # (nH0, M)


def f_matrix(tab, H, chunk=1500):
    """f[h, s] = |S_s ∩ A_h| (chunked to bound memory)."""
    indT = tab["ind"].T.astype(np.float32)
    out = np.empty((H.shape[0], indT.shape[1]), dtype=np.int8)
    for a in range(0, H.shape[0], chunk):
        out[a:a + chunk] = np.rint(H[a:a + chunk].astype(np.float32) @ indT).astype(np.int8)
    return out


def max_typeI_count(tab, H, fmin):
    F = f_matrix(tab, H)
    p = (F >= fmin) @ tab["pv"]
    return float(p.max())


def p_by_f_max(tab, H):
    F = f_matrix(tab, H)
    out = []
    for f in range(tab["n"] + 1):
        out.append(float(((F >= f) @ tab["pv"]).max()))
    return out
