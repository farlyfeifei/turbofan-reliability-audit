#!/usr/bin/env python3
"""Round 8 / S3 (round-7 preregistered backup, re-registered in analysis_round8/预登记_轮8_补充1.md). Guaranteed.

1. Anchor phase identical to round-5 V1.
2. Remaining budget split between conservative-undecided drop_s11 (FD002 gets ceil(r/2)).
3. Each target samples only from its unrevealed EXCLUSIVE stratum (SRS without replacement).
4. Valid conservative test: K >= k_fix + K_B => H0: K <= cap implies K_B <= cap - k_fix; hypergeometric tail.
   May only turn 证据不足 into 超限.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r8_common import exclusive_stratum, exclusive_test, shuffled


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    trace = []
    anchors = anchor_phase(st, session, trace)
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
        take = shuffled(f"{seed}|r8|s3|{ds}|drop_s11", cands)[: max(0, alloc.get(s, 0))]
        drawn = []
        for u in take:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawn.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"s3_excl_srs:{ds}/drop_s11", "y": st.known[(ds, u)]})
        samples[s] = {"pre_revealed": pre, "exclusive_candidates": cands, "sample": drawn}
    out = st.build_output(
        "r8_s3_exclusive_only_srs",
        "R8 S3 (guaranteed; round-7 backup): V1 anchors; remaining budget split between undecided drop_s11; SRS from exclusive stratum only; valid conservative hypergeometric test (alpha=0.05)",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。", "预登记 analysis_round8/预登记_轮8_补充1.md"],
        {"selection_trace": trace, "anchors": anchors, "allocation": {f"{a}/{b}": q for (a, b), q in alloc.items()}},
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
