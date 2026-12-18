#!/usr/bin/env python3
"""Exact max Type I error proofs for R14B S1/S2 (no labels needed)."""
from __future__ import annotations
import itertools, json, math, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities
from agents.r14b_common import C, G_MILD_FD004_N5, G_Q4, size_trunc

ALPHA = 0.05

def p_by_f(weights, K0, n):
    probs = subset_probabilities(list(weights), n)
    masks = list(probs.keys())
    pv = np.array([probs[m] for m in masks], float)
    M = len(weights)
    contains = np.zeros((M, len(masks)), float)
    for j, m in enumerate(masks):
        for i in range(M):
            if (m >> i) & 1:
                contains[i, j] = 1.0
    best = np.zeros(n + 1, float)
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            fs = np.zeros(len(masks), np.int8) if kk == 0 else np.rint(contains[list(A)].sum(0)).astype(np.int8)
            for f in range(n + 1):
                pr = float(pv[fs >= f].sum())
                if pr > best[f]:
                    best[f] = pr
    return [float(x) for x in best]


def main():
    t0 = time.time()
    cfg = load_locked_config()
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai = {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
          "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
          "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
          "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
          "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
          "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}
    st = BoundState(ai)
    pf = prob_full_lookup(ai)
    frames = {}
    for ds in ["FD002", "FD004"]:
        s20 = st.lost[(ds, "drop_s20")]
        anchor = min(s20, key=lambda u: (-n_scenarios_served(st, ds, u), u))
        frame = sorted(u for u in st.lost[(ds, "drop_s11")] if u != anchor)
        frames[ds] = {"frame": frame, "cap": st.cap[ds], "probs": [pf[(ds, u)] for u in frame]}

    out = {"note": "Exact max Type I under H0:K<=cap among frame; k_prev=0 (anchor Y=0 conditioning).", "alpha": ALPHA}
    # S1 FD002 Q4 n=3 and n=4 (sequential nested => typeI = fixed n=4)
    w2 = [size_trunc(p, G_Q4["FD002"]) for p in frames["FD002"]["probs"]]
    pv2_4 = p_by_f(w2, frames["FD002"]["cap"], 4)
    pv2_3 = p_by_f(w2, frames["FD002"]["cap"], 3)
    out["S1_FD002_Q4"] = {"n4_p_by_f": pv2_4, "n4_max_typeI_reject_ge3": pv2_4[3],
                          "n3_p_by_f": pv2_3, "n3_max_typeI_reject_eq3": pv2_3[3],
                          "seq_nested_note": "Efficacy/futility early-stop with terminal reject {f>=3 at n=4} has TypeI equal to fixed n=4."}
    # S1 FD004 mild n=5 and Q4 n=4
    w4m = [size_trunc(p, G_MILD_FD004_N5) for p in frames["FD004"]["probs"]]
    w4q = [size_trunc(p, G_Q4["FD004"]) for p in frames["FD004"]["probs"]]
    pv4_5 = p_by_f(w4m, frames["FD004"]["cap"], 5)
    pv4_4 = p_by_f(w4q, frames["FD004"]["cap"], 4)
    pv4_3 = p_by_f(w4q, frames["FD004"]["cap"], 3)
    out["S1_FD004"] = {"mild_n5_p_by_f": pv4_5, "mild_n5_max_typeI_reject_ge3": pv4_5[3],
                       "q4_n4_p_by_f": pv4_4, "q4_n4_max_typeI_reject_ge3": pv4_4[3],
                       "q4_n3_p_by_f": pv4_3, "q4_n3_max_typeI_reject_eq3": pv4_3[3],
                       "uncond_note": "n for FD004 depends on FD002 path only (independent frames); E[TypeI|n]<=0.05 => uncond<=0.05."}
    # S2 Q4 at n=3,4,5 for both
    out["S2_Q4"] = {}
    for ds in ["FD002", "FD004"]:
        w = [size_trunc(p, G_Q4[ds]) for p in frames[ds]["probs"]]
        out["S2_Q4"][ds] = {}
        for n in [3, 4, 5]:
            pv = p_by_f(w, frames[ds]["cap"], n)
            if n == 5:
                # Q4 rejects f>=4 only
                out["S2_Q4"][ds][f"n{n}"] = {"p_by_f": pv, "reject_f": [f for f, p in enumerate(pv) if p <= ALPHA],
                                             "max_typeI": pv[4] if len(pv) > 4 else None}
            else:
                out["S2_Q4"][ds][f"n{n}"] = {"p_by_f": pv, "reject_f": [f for f, p in enumerate(pv) if p <= ALPHA],
                                             "max_typeI": pv[3] if n >= 3 else None}

    def ok(x):
        return x is not None and x <= ALPHA + 1e-12

    checks = {
        "S1_FD002_n4": ok(out["S1_FD002_Q4"]["n4_max_typeI_reject_ge3"]),
        "S1_FD002_n3": ok(out["S1_FD002_Q4"]["n3_max_typeI_reject_eq3"]),
        "S1_FD004_mild_n5": ok(out["S1_FD004"]["mild_n5_max_typeI_reject_ge3"]),
        "S1_FD004_q4_n4": ok(out["S1_FD004"]["q4_n4_max_typeI_reject_ge3"]),
        "S1_FD004_q4_n3": ok(out["S1_FD004"]["q4_n3_max_typeI_reject_eq3"]),
    }
    for ds in ["FD002", "FD004"]:
        for n in [3, 4, 5]:
            checks[f"S2_{ds}_n{n}"] = ok(out["S2_Q4"][ds][f"n{n}"]["max_typeI"])
    out["all_pass"] = all(checks.values())
    out["checks"] = checks
    out["elapsed_sec"] = round(time.time() - t0, 1)
    outp = Path(__file__).with_name("typeI_exact_14b.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({"all_pass": out["all_pass"], "checks": checks, "key": {
        "FD002_n4": out["S1_FD002_Q4"]["n4_max_typeI_reject_ge3"],
        "FD004_mild_n5": out["S1_FD004"]["mild_n5_max_typeI_reject_ge3"],
        "FD004_q4_n4": out["S1_FD004"]["q4_n4_max_typeI_reject_ge3"],
    }}, indent=2))
    print("WROTE", outp, out["elapsed_sec"])

if __name__ == "__main__":
    main()
