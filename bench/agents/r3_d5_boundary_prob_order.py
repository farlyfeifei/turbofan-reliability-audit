#!/usr/bin/env python3
"""Round 3 / D5.1: within the lost-alarm engines of undecided scenarios, review first the
engine whose PUBLIC full-sensor probability prob_full is closest to the alarm threshold
(boundary samples), after the unchanged shared_hard_priority shared phase.
Tie -> (dataset, unit). Decisions: conservative bounds only, from reveal() return values.
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r3_common import prob_lookup, shared_phase


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf, _ = prob_lookup(agent_input)
    thr = float(agent_input["threshold"])
    trace = []
    shared_phase(st, session, trace)
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        cands = st.unreviewed_candidates(und)
        if not cands:
            break
        best = min(cands, key=lambda c: (abs(pf.get(c, 1.0) - thr), c))
        if not st.review(session, best[0], best[1]):
            break
        trace.append({"dataset": best[0], "unit": best[1], "rule": "boundary_prob",
                      "prob_full": pf.get(best), "y": st.known[best]})
    return st.build_output(
        "r3_d5_boundary_prob_order",
        "D5.1: shared phase, then review lost-alarm engines with prob_full closest to threshold 0.35; conservative decisions",
        ["结局只来自 reveal 返回值。", "保守上下界判定，不猜测。"],
        {"selection_trace": trace},
    )
