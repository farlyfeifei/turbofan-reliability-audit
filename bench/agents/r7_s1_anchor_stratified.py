#!/usr/bin/env python3
"""Round 7 / S1 (preregistered in analysis_round7/预登记_轮7.md, section 3.1).

1. Anchor phase identical to round-5 V1.
2. Remaining budget split between conservative-undecided drop_s11 scenarios (FD002 gets ceil(r/2)).
3. For each target with q >= 2 reviews: stratified sample n_A = 1 from stratum A (drop_s11 engines shared
   with other scenarios, excluding already revealed), n_B = q - 1 from stratum B (exclusive engines).
4. Decision: conservative bounds + conservative exact stratified test (alpha = 0.05) that may only turn
   证据不足 into 超限.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r7_common import shuffled, strata_of, stratified_exact_test


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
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
    designs = {}
    for s in targets:
        ds = s[0]
        q = max(0, alloc.get(s, 0))
        A, B = strata_of(st, ds)
        fixed = [u for u in st.lost[s] if (ds, u) in st.known]
        A_rem = [u for u in A if (ds, u) not in st.known]
        B_rem = [u for u in B if (ds, u) not in st.known]
        if q >= 2 and A_rem:
            nA, nB = 1, q - 1
        else:
            nA, nB = 0, q
        sampA = shuffled(f"{seed}|r7|{ds}|{s[1]}|A", A_rem)[:min(nA, len(A_rem))]
        sampB = shuffled(f"{seed}|r7|{ds}|{s[1]}|B", B_rem)[:min(nB, len(B_rem))]
        drawnA, drawnB = [], []
        for u in sampA:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawnA.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"stratA:{ds}/{s[1]}", "y": st.known[(ds, u)]})
        for u in sampB:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawnB.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"stratB:{ds}/{s[1]}", "y": st.known[(ds, u)]})
        designs[s] = {"fixed": fixed, "A_rem": A_rem, "B_rem": B_rem, "sampA": drawnA, "sampB": drawnB}
    out = st.build_output(
        "r7_s1_anchor_stratified",
        "R7 S1: V1 public anchors, then stratified random sampling of drop_s11 (1 from shared stratum, rest from exclusive stratum); conservative exact stratified test (alpha=0.05) may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。", "预登记 analysis_round7/预登记_轮7.md"],
        {"selection_trace": trace, "anchors": anchors, "allocation": {f"{a}/{b}": q for (a, b), q in alloc.items()}},
    )
    for sc in out["scenarios"]:
        key = (sc["dataset"], sc["scenario_id"])
        if key not in designs:
            continue
        d = designs[key]
        ds = key[0]
        cons = sc["decision"]
        k_fix = sum(st.known[(ds, u)] for u in d["fixed"])
        fA = sum(st.known[(ds, u)] for u in d["sampA"])
        fB = sum(st.known[(ds, u)] for u in d["sampB"])
        strata = [(len(d["A_rem"]), len(d["sampA"])), (len(d["B_rem"]), len(d["sampB"]))]
        t = stratified_exact_test(strata, [fA, fB], st.cap[ds], k_fix)
        diag = {"r7_fixed_revealed": d["fixed"], "r7_k_fix": k_fix, "r7_M_A": len(d["A_rem"]), "r7_M_B": len(d["B_rem"]),
                "r7_sample_A": d["sampA"], "r7_sample_B": d["sampB"], "r7_f_A": int(fA), "r7_f_B": int(fB),
                "r7_T_obs": t["T_obs"], "r7_p_value": t["p_value"], "r7_worst_composition": t["worst_composition"],
                "cap": st.cap[ds], "conservative_decision": cons}
        sc["conservative_decision"] = cons
        sc["diagnostics"].update(diag)
        if cons == "证据不足" and (d["sampA"] or d["sampB"]) and t["reject"]:
            sc["decision"] = "超限"
    return out
