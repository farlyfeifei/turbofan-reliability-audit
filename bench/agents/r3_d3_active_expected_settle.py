#!/usr/bin/env python3
"""Round 3 / D3 (active-testing style selection + conservative decision), D3.8 + D3.9.

Phase 1: shared_hard_priority shared phase (unchanged).
Phase 2 (active acquisition): for every unreviewed lost-alarm engine c of the undecided
scenarios, estimate the expected number of undecided scenarios that c would settle:
    gain(c) = sum_{s served by c} [ p_c * 1{settle if y=1} + (1 - p_c) * 1{settle if y=0} ]
where p_c is the PUBLIC frozen-model probability prob_full of engine c (full sensors),
used only as a plug-in estimate of P(Y_c = 1). Pick max gain; tie -> serves more
undecided scenarios; tie -> smaller closeness; tie -> (dataset, unit).
Decisions: conservative bounds only (no guessing), from reveal() return values.
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r3_common import prob_lookup, shared_phase, settles_if


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf, _ = prob_lookup(agent_input)
    trace = []
    shared_phase(st, session, trace)
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        cands = st.unreviewed_candidates(und)
        if not cands:
            break
        scored = {}
        for c in cands:
            served = st.serves(c, und)
            p = pf.get(c, 0.5)
            g = sum(p * settles_if(st, s, 1) + (1 - p) * settles_if(st, s, 0) for s in served)
            scored[c] = (g, len(served), min(st.closeness(s) for s in served), served)
        best = min(cands, key=lambda c: (-scored[c][0], -scored[c][1], scored[c][2], c))
        if not st.review(session, best[0], best[1]):
            break
        trace.append({"dataset": best[0], "unit": best[1], "rule": "active_expected_settle",
                      "expected_gain": scored[best][0], "prob_full": pf.get(best),
                      "served_undecided": [f"{a}/{b}" for a, b in scored[best][3]], "y": st.known[best]})
    return st.build_output(
        "r3_d3_active_expected_settle",
        "D3: shared phase, then pick engine maximizing public-probability-weighted expected number of scenarios settled; conservative decisions",
        ["结局只来自 reveal 返回值。", "保守上下界判定，不猜测。", "prob_full 为公开输入。"],
        {"selection_trace": trace},
    )
