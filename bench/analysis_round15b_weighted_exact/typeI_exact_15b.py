#!/usr/bin/env python3
"""Exact max Type I for Round-15B enrich rejection regions (public only)."""
from __future__ import annotations
import itertools, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities
from agents.r15b_common import (
    C, G_MILD_FD004_N5, G_Q4,
    T_STAR_FD002_N4_INV_PIHAT, T_STAR_FD002_N4_INV_W, T_STAR_FD004_N4_INV_W,
    size_trunc,
)

ALPHA = 0.05


def build(weights, n):
    probs = subset_probabilities(list(weights), n)
    masks = list(probs)
    pv = np.array([probs[m] for m in masks], float)
    M = len(weights)
    contains = np.zeros((M, len(masks)), float)
    for j, m in enumerate(masks):
        bits = m; i = 0
        while bits:
            if bits & 1:
                contains[i, j] = 1.0
            bits >>= 1; i += 1
    return pv, contains


def max_ti_count(contains, pv, K0, fmin):
    M = contains.shape[0]
    best = 0.0
    for kk in range(1, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            f = contains[list(A)].sum(0)
            pr = float(pv[f >= fmin].sum())
            if pr > best:
                best = pr
    return best


def max_ti_enrich(contains, pv, scores, K0, t_star):
    M = contains.shape[0]
    best = 0.0
    sc = scores.reshape(-1, 1) * contains
    for kk in range(1, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            A = list(A)
            f = contains[A].sum(0)
            T = sc[A].sum(0)
            rej = (f >= 3) | ((f == 2) & (T >= t_star))
            pr = float(pv[rej].sum())
            if pr > best:
                best = pr
    return best


def main():
    t0 = time.time()
    cfg = load_locked_config(); hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai = {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
          "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
          "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
          "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
          "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
          "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}
    st = BoundState(ai); pf = prob_full_lookup(ai)
    frames = {}
    for ds in ["FD002", "FD004"]:
        s20 = st.lost[(ds, "drop_s20")]
        anchor = min(s20, key=lambda u: (-n_scenarios_served(st, ds, u), u))
        frame = sorted(u for u in st.lost[(ds, "drop_s11")] if u != anchor)
        frames[ds] = {"probs": [pf[(ds, u)] for u in frame], "cap": st.cap[ds], "frame": frame}

    out = {"note": "Exact max TypeI under H0:|K|<=cap; k_prev=0", "alpha": ALPHA, "C": C}
    checks = {}

    # W1/W2 FD002 Q4 n=4 enrich
    w2 = np.array([size_trunc(p, G_Q4["FD002"]) for p in frames["FD002"]["probs"]])
    pv, contains = build(w2, 4)
    pi = contains @ pv
    sc_pi = 1.0 / np.maximum(pi, 1e-15)
    sc_w = 1.0 / np.maximum(w2, 1e-15)
    ti_count = max_ti_count(contains, pv, frames["FD002"]["cap"], 3)
    ti_w1 = max_ti_enrich(contains, pv, sc_pi, frames["FD002"]["cap"], T_STAR_FD002_N4_INV_PIHAT)
    ti_w2 = max_ti_enrich(contains, pv, sc_w, frames["FD002"]["cap"], T_STAR_FD002_N4_INV_W)
    out["FD002_n4_Q4"] = {
        "typeI_count_fge3": ti_count,
        "W1_inv_pihat_t_star": T_STAR_FD002_N4_INV_PIHAT, "W1_typeI": ti_w1,
        "W2_inv_w_t_star": T_STAR_FD002_N4_INV_W, "W2_typeI": ti_w2,
        "seq_note": "Early-stop futility is conservative wrt enrich-R; efficacy f=3 subset of R; TypeI<=fixed-n enrich TypeI.",
    }
    checks["FD002_W1"] = ti_w1 <= ALPHA + 1e-12
    checks["FD002_W2"] = ti_w2 <= ALPHA + 1e-12
    print("FD002", ti_count, ti_w1, ti_w2, flush=True)

    # FD004 mild n5 count
    w4m = np.array([size_trunc(p, G_MILD_FD004_N5) for p in frames["FD004"]["probs"]])
    pv5, c5 = build(w4m, 5)
    ti5 = max_ti_count(c5, pv5, frames["FD004"]["cap"], 3)
    out["FD004_n5_mild"] = {"typeI_count_fge3": ti5, "enrich": False}
    checks["FD004_n5"] = ti5 <= ALPHA + 1e-12
    print("FD004n5", ti5, flush=True)

    # FD004 Q4 n4 enrich inv_w
    w4q = np.array([size_trunc(p, G_Q4["FD004"]) for p in frames["FD004"]["probs"]])
    pv4, c4 = build(w4q, 4)
    sc4 = 1.0 / np.maximum(w4q, 1e-15)
    ti4c = max_ti_count(c4, pv4, frames["FD004"]["cap"], 3)
    ti4e = max_ti_enrich(c4, pv4, sc4, frames["FD004"]["cap"], T_STAR_FD004_N4_INV_W)
    out["FD004_n4_Q4"] = {
        "typeI_count_fge3": ti4c,
        "enrich_inv_w_t_star": T_STAR_FD004_N4_INV_W, "enrich_typeI": ti4e,
    }
    checks["FD004_n4"] = ti4e <= ALPHA + 1e-12
    print("FD004n4", ti4c, ti4e, flush=True)

    # FD004 Q4 n3 count
    pv3, c3 = build(w4q, 3)
    ti3 = max_ti_count(c3, pv3, frames["FD004"]["cap"], 3)
    out["FD004_n3_Q4"] = {"typeI_count_fge3": ti3}
    checks["FD004_n3"] = ti3 <= ALPHA + 1e-12

    # Impossible enrich on n5 proof point
    out["FD004_n5_enrich_impossible"] = {
        "slack": ALPHA - ti5,
        "note": "design_public_15b_focused_n5.json: for gamma in [0,0.5], no t* admits any f=2 pair under exact max TypeI<=0.05",
    }

    out["checks"] = checks
    out["all_pass"] = all(checks.values())
    out["elapsed_sec"] = round(time.time() - t0, 1)
    Path(__file__).with_name("typeI_exact_15b.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print("all_pass", out["all_pass"], out["elapsed_sec"], flush=True)


if __name__ == "__main__":
    main()
