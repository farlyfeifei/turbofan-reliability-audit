#!/usr/bin/env python3
"""Round 7 / S2 (preregistered in analysis_round7/预登记_轮7.md, section 3.2).

No deterministic anchor. Each dataset gets 5 reviews on its drop_s11: n_A = 1 from stratum A (shared with
other scenarios; may settle drop_s20 conservatively if 0), n_B = 4 from stratum B (exclusive).
drop_s11 decision: conservative bounds + conservative exact stratified test (alpha=0.05), only 证据不足 -> 超限.
All other scenarios: conservative bounds only.
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r7_common import shuffled, strata_of, stratified_exact_test


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    trace = []
    designs = {}
    for ds in ["FD002", "FD004"]:
        s = (ds, "drop_s11")
        if s not in st.lost or st.decision(s) != "证据不足":
            continue
        A, B = strata_of(st, ds)
        fixed = [u for u in st.lost[s] if (ds, u) in st.known]
        A_rem = [u for u in A if (ds, u) not in st.known]
        B_rem = [u for u in B if (ds, u) not in st.known]
        sampA = shuffled(f"{seed}|r7|{ds}|drop_s11|A", A_rem)[:min(1, len(A_rem))]
        sampB = shuffled(f"{seed}|r7|{ds}|drop_s11|B", B_rem)[:min(4, len(B_rem))]
        drawnA, drawnB = [], []
        for u in sampA:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawnA.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"stratA:{ds}/drop_s11", "y": st.known[(ds, u)]})
        for u in sampB:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawnB.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"stratB:{ds}/drop_s11", "y": st.known[(ds, u)]})
        designs[s] = {"fixed": fixed, "A_rem": A_rem, "B_rem": B_rem, "sampA": drawnA, "sampB": drawnB}
    out = st.build_output(
        "r7_s2_stratified_anchor_in_sample",
        "R7 S2: no deterministic anchor; per dataset stratified sample of drop_s11 (1 from shared stratum, 4 from exclusive stratum); conservative exact stratified test (alpha=0.05); other scenarios conservative",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。", "预登记 analysis_round7/预登记_轮7.md"],
        {"selection_trace": trace},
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
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({"r7_fixed_revealed": d["fixed"], "r7_k_fix": k_fix, "r7_M_A": len(d["A_rem"]),
                                  "r7_M_B": len(d["B_rem"]), "r7_sample_A": d["sampA"], "r7_sample_B": d["sampB"],
                                  "r7_f_A": int(fA), "r7_f_B": int(fB), "r7_T_obs": t["T_obs"], "r7_p_value": t["p_value"],
                                  "r7_worst_composition": t["worst_composition"], "cap": st.cap[ds],
                                  "conservative_decision": cons})
        if cons == "证据不足" and (d["sampA"] or d["sampB"]) and t["reject"]:
            sc["decision"] = "超限"
    return out
