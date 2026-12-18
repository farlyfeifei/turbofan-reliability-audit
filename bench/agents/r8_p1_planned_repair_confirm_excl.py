#!/usr/bin/env python3
"""Round 8 / P1 (preregistered in analysis_round8/预登记_轮8.md, section 3). Guaranteed decisions only.

Selected mechanically by public planning success among the preregistered family.
1. V1 anchors: FD002 62, FD004 67.
2. drop_s20 repair (FD002 then FD004): if drop_s20 still conservative-undecided, review up to m=3 unreviewed
   drop_s20 lost engines in public prob_full ascending order (tie: smaller unit); stop once drop_s20 decided.
3. FD004/drop_s11 targeted conservative confirmation: public prob_full descending (tie: smaller unit), at most
   c_max=5; stop when decided or when proof is impossible within the remaining confirmation cap.
4. Remaining budget split between conservative-undecided drop_s11 (FD002 ceil(r/2)); SRS without replacement from
   the unrevealed EXCLUSIVE stratum; valid conservative hypergeometric test (alpha=0.05) may only turn
   证据不足 into 超限.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r3_common import prob_lookup
from agents.r5_common import anchor_phase
from agents.r8_common import exclusive_stratum, exclusive_test, shuffled

M_REPAIR = 3
C_MAX = 5


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf, _ = prob_lookup(agent_input)
    seed = int(agent_input["random_seed"])
    trace = []
    anchors = anchor_phase(st, session, trace)

    repairs = {}
    for ds in ["FD002", "FD004"]:
        s20 = (ds, "drop_s20")
        used = 0
        while used < M_REPAIR and len(st.order) < st.B and s20 in st.lost and st.decision(s20) == "证据不足":
            cands = [u for u in st.lost[s20] if (ds, u) not in st.known]
            if not cands:
                break
            u = min(cands, key=lambda u: (pf.get((ds, u), 0.5), u))
            if not st.review(session, ds, u):
                break
            used += 1
            trace.append({"dataset": ds, "unit": u, "rule": f"repair_drop_s20:{ds}", "y": st.known[(ds, u)]})
        repairs[ds] = used

    ds = "FD004"
    s11 = (ds, "drop_s11")
    conf = []
    for step in range(C_MAX):
        if len(st.order) >= st.B or st.decision(s11) != "证据不足":
            break
        k, _ = st.counts(s11)
        if k + (C_MAX - step) <= st.cap[ds]:
            break  # proof impossible within remaining confirmation cap
        cands = [u for u in st.lost[s11] if (ds, u) not in st.known]
        if not cands:
            break
        u = min(cands, key=lambda u: (-pf.get((ds, u), 0.5), u))
        if not st.review(session, ds, u):
            break
        conf.append(u)
        trace.append({"dataset": ds, "unit": u, "rule": "confirm:FD004/drop_s11", "y": st.known[(ds, u)]})

    r = st.B - len(st.order)
    targets = [s for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")]
               if s in st.lost and st.decision(s) == "证据不足"]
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
        cands = [u for u in exclusive_stratum(st, ds) if (ds, u) not in st.known]
        take = shuffled(f"{seed}|r8|excl|{ds}|drop_s11", cands)[: max(0, alloc.get(s, 0))]
        drawn = []
        for u in take:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawn.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"excl_srs:{ds}/drop_s11", "y": st.known[(ds, u)]})
        samples[s] = {"pre_revealed": pre, "exclusive_candidates": cands, "sample": drawn}

    out = st.build_output(
        "r8_p1_planned_repair_confirm_excl",
        "R8 P1 (guaranteed): V1 anchors; adaptive drop_s20 repair (m=3, prob_full ascending); FD004/drop_s11 targeted conservative confirmation (c_max=5, prob_full descending); remaining budget split between undecided drop_s11; SRS from exclusive stratum + valid conservative hypergeometric test (alpha=0.05)",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。", "预登记 analysis_round8/预登记_轮8.md"],
        {"selection_trace": trace, "anchors": anchors, "repair_used": repairs, "confirmation_FD004": conf,
         "allocation": {f"{a}/{b}": q for (a, b), q in alloc.items()}},
    )
    for sc in out["scenarios"]:
        key = (sc["dataset"], sc["scenario_id"])
        if key not in samples:
            continue
        ds = key[0]
        info = samples[key]
        cons = sc["decision"]
        k_known = sum(st.known[(ds, u)] for u in info["pre_revealed"])
        samp = info["sample"]
        f = int(sum(st.known[(ds, u)] for u in samp))
        t = exclusive_test(len(info["exclusive_candidates"]), k_known, st.cap[ds], len(samp), f)
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({"r8_pre_revealed": info["pre_revealed"], "r8_k_known": k_known,
                                  "r8_M_exclusive_unrevealed": len(info["exclusive_candidates"]),
                                  "r8_sample": samp, "r8_n": len(samp), "r8_f": f,
                                  "r8_p_value": t["p_value"], "r8_alpha": 0.05, "cap": st.cap[ds]})
        if cons == "证据不足" and t["reject"]:
            sc["decision"] = "超限"
    return out
