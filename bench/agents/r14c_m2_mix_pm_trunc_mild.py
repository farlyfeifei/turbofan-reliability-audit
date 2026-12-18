#!/usr/bin/env python3
"""Round 14C / r14c_m2_mix_pm_trunc_mild (preregistered in analysis_round14c_theory_ceiling/预登记_14c.md).
Guaranteed statistical decision. Public features only + reveal() returns.
mix = (1-a)*prob_full + a*prob_missing; w = min(mix, c_ds) ** gamma.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r9_common import pps_exact_test, seq_pps_draw

A_MIX = 0.05
C = {"FD002": 0.55, "FD004": 0.7}
GAMMA = {"FD002": 3.15, "FD004": 3.15}


def _lookups(agent_input: dict):
    pf, pm = {}, {}
    df = agent_input["alarm_diff"]
    for ds, u, a, b in zip(df["dataset"], df["unit"], df["prob_full"], df["prob_missing"]):
        key = (str(ds), int(u))
        pf[key] = float(a)
        pm[key] = float(b)
    return pf, pm


def size(ds: str, p_full: float, p_miss: float) -> float:
    mix = (1.0 - A_MIX) * p_full + A_MIX * p_miss
    return min(mix, C[ds]) ** GAMMA[ds]


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    pf, pm = _lookups(agent_input)
    trace = []
    anchors = anchor_phase(st, session, trace)
    r = st.B - len(st.order)
    targets = [s for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")]
               if s in st.lost and st.decision(s) == "证据不足" and st.unreviewed_candidates([s])]
    alloc = {}
    if len(targets) == 2:
        alloc[targets[0]] = math.ceil(r / 2)
        alloc[targets[1]] = r - math.ceil(r / 2)
    elif len(targets) == 1:
        alloc[targets[0]] = r
    samples = {}
    for s in targets:
        ds = s[0]
        pre = [u for u in st.lost[s] if (ds, u) in st.known]
        cands = [u for u in st.lost[s] if (ds, u) not in st.known]
        w = {u: size(ds, pf[(ds, u)], pm[(ds, u)]) for u in cands}
        take = seq_pps_draw(f"{seed}|r14c|m2|{ds}|drop_s11", cands, w, max(0, alloc.get(s, 0)))
        drawn = []
        for u in take:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawn.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"mix_pm_a{A_MIX}_c{C[ds]}_g{GAMMA[ds]}:{ds}/drop_s11", "y": st.known[(ds, u)]})
        samples[s] = {"pre_revealed": pre, "frame": cands, "sample": drawn}
    out = st.build_output(
        "r14c_m2_mix_pm_trunc_mild",
        "R14C M2 (guaranteed): V1 anchors; remaining budget split; sequential PPS with size min(0.95*prob_full+0.05*prob_missing, c)^3.15 (FD002 c=0.55, FD004 c=0.7); exact design-based test alpha=0.05 may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。", "预登记 analysis_round14c_theory_ceiling/预登记_14c.md"],
        {"selection_trace": trace, "anchors": anchors, "allocation": {f"{a}/{b}": q for (a, b), q in alloc.items()}},
    )
    for sc in out["scenarios"]:
        key = (sc["dataset"], sc["scenario_id"])
        if key not in samples:
            continue
        ds = key[0]
        info = samples[key]
        cons = sc["decision"]
        k_prev = sum(st.known[(ds, u)] for u in info["pre_revealed"])
        samp = info["sample"]
        f = int(sum(st.known[(ds, u)] for u in samp))
        frame = sorted(info["frame"])
        t = pps_exact_test([size(ds, pf[(ds, u)], pm[(ds, u)]) for u in frame], k_prev, st.cap[ds], len(samp), f)
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({
            "r14c_tag": "m2", "r14c_a_mix": A_MIX, "r14c_c": C[ds], "r14c_gamma": GAMMA[ds],
            "r14c_pre_revealed": info["pre_revealed"], "r14c_k_prev": k_prev,
            "r14c_frame": frame, "r14c_M": len(frame), "r14c_sample": samp,
            "r14c_n": len(samp), "r14c_f": f, "r14c_p_value": t["p_value"], "r14c_alpha": 0.05, "cap": st.cap[ds],
        })
        if cons == "证据不足" and samp and t["reject"]:
            sc["decision"] = "超限"
    return out
