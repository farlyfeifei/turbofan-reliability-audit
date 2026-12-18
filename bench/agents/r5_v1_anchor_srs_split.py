#!/usr/bin/env python3
"""Round 5 / V1 (preregistered in analysis_round5/预登记_轮5.md, section 4 V1).

1. Anchor phase: for FD002 then FD004, if drop_s20 is conservative-undecided, review once the
   unreviewed lost-alarm engine of drop_s20 belonging to most scenarios (tie: smallest unit).
2. Random sampling phase: remaining budget r split between conservative-undecided drop_s11
   scenarios: FD002 gets ceil(r/2), FD004 the rest (one target: all of r). Each target draws an SRS
   without replacement from its currently unrevealed lost-alarm engines (seeded public shuffle).
3. Decision: conservative bounds; additionally an exact one-sided hypergeometric test (alpha=0.05)
   may turn 证据不足 into 超限. Never turns anything into 未超限 beyond conservative bounds.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase, apply_stat, srs_order, statistical_decisions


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
    samples = {}
    for s in targets:
        ds = s[0]
        pre = [u for u in st.lost[s] if (ds, u) in st.known]
        cands = [u for u in st.lost[s] if (ds, u) not in st.known]
        order = srs_order(seed, ds, s[1], cands)
        take = order[: max(0, alloc.get(s, 0))]
        drawn = []
        for u in take:
            if len(st.order) >= st.B:
                break
            if not st.review(session, ds, u):
                break
            drawn.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"srs:{ds}/{s[1]}", "y": st.known[(ds, u)]})
        samples[s] = {"pre_revealed": pre, "sample": drawn}
    out = st.build_output(
        "r5_v1_anchor_srs_split",
        "R5 V1: public anchor reviews for drop_s20, then SRS without replacement split between undecided drop_s11 scenarios; exact hypergeometric test (alpha=0.05) may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。"],
        {"selection_trace": trace, "anchors": anchors, "allocation": {f"{a}/{b}": q for (a, b), q in alloc.items()}},
    )
    return apply_stat(out, statistical_decisions(st, samples))
