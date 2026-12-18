#!/usr/bin/env python3
"""Round 14A / A2 (preregistered in analysis_round14a_budget_strat/预登记_14a.md).
Exclusive-stratum sequential PPS: FD002 c=0.9 gamma=2.0; FD004 c=0.8 gamma=1.0.
Valid exact PPS test on exclusive subpopulation (lower bound for K). Public + reveal only.
"""
from __future__ import annotations
import math
from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r7_common import strata_of
from agents.r9_common import prob_full_lookup, pps_exact_test, seq_pps_draw

PARAMS = {"FD002": (0.9, 2.0), "FD004": (0.8, 1.0)}


def size(p: float, ds: str) -> float:
    c, g = PARAMS[ds]
    return min(p, c) ** g


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    pf = prob_full_lookup(agent_input)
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
        _A, B = strata_of(st, ds)
        cands = [u for u in B if (ds, u) not in st.known]
        w = {u: size(pf[(ds, u)], ds) for u in cands}
        take = seq_pps_draw(f"{seed}|r14a|a2|{ds}|drop_s11", cands, w, max(0, alloc.get(s, 0)))
        drawn = []
        for u in take:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawn.append(u)
            c, g = PARAMS[ds]
            trace.append({"dataset": ds, "unit": u, "rule": f"a2_excl_pps_c{c}_g{g}:{ds}/drop_s11", "y": st.known[(ds, u)]})
        samples[s] = {"pre_revealed": pre, "frame": cands, "sample": drawn}
    out = st.build_output(
        "r14a_a2_excl_pps44",
        "R14A A2 (guaranteed): V1 anchors; (4,4); sequential PPS on exclusive drop_s11 stratum; exact PPS test on exclusive subpopulation alpha=0.05",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。", "预登记 analysis_round14a_budget_strat/预登记_14a.md"],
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
        t = pps_exact_test([size(pf[(ds, u)], ds) for u in frame], k_prev, st.cap[ds], len(samp), f)
        c, g = PARAMS[ds]
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({"r14a_pre_revealed": info["pre_revealed"], "r14a_k_prev": k_prev,
                                  "r14a_excl_frame": frame, "r14a_M_excl": len(frame), "r14a_sample": samp,
                                  "r14a_n": len(samp), "r14a_f": f, "r14a_c": c, "r14a_gamma": g,
                                  "r14a_p_value": t["p_value"], "r14a_alpha": 0.05, "cap": st.cap[ds]})
        if cons == "证据不足" and samp and t["reject"]:
            sc["decision"] = "超限"
    return out
