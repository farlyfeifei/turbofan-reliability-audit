#!/usr/bin/env python3
"""Non-random shared-hard-case priority.

Adaptive, deterministic, at most B reviews:
  1. Undecided scenarios = those whose conservative bounds still straddle L_rate.
  2. Candidate engines = unreviewed lost-alarm engines of undecided scenarios.
  3. If some candidate serves >= 2 undecided scenarios (shared), pick the one serving
     most undecided scenarios; tie -> the one touching the undecided scenario with the
     smallest closeness (fewest favourable reveals to settle); tie -> (dataset, unit).
  4. If no shared candidate: pick the undecided scenario with smallest closeness
     (most likely that one review changes its bounds into a decision); tie -> fewer
     unknowns, then (dataset, scenario). Review its smallest unreviewed lost unit.
Decisions use conservative bounds only (never guess), from reveal() return values.
"""
from __future__ import annotations

from agents.audit_common import BoundState


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    trace = []
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        cands = st.unreviewed_candidates(und)
        if not cands:
            break
        served = {c: st.serves(c, und) for c in cands}
        shared = [c for c in cands if len(served[c]) >= 2]
        if shared:
            best = min(shared, key=lambda c: (-len(served[c]), min(st.closeness(s) for s in served[c]), c))
            rule = "shared"
        else:
            target = min(und, key=lambda s: (st.closeness(s), st.counts(s)[1], s))
            pool = [c for c in cands if target in served[c]]
            if not pool:
                break
            best = min(pool)
            rule = f"closest_scenario:{target[0]}/{target[1]}"
        if not st.review(session, best[0], best[1]):
            break
        trace.append({"dataset": best[0], "unit": best[1], "rule": rule,
                      "served_undecided": [f"{a}/{b}" for a, b in served[best]],
                      "y": st.known[best]})
    return st.build_output(
        "shared_hard_priority",
        "non-random: prefer engines shared by multiple undecided scenarios; otherwise the undecided scenario closest to a bound decision",
        ["结局只来自 reveal 返回值。", "保守上下界判定，不猜测。"],
        {"selection_trace": trace},
    )
