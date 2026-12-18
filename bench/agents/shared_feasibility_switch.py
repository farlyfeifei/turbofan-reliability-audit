#!/usr/bin/env python3
"""V2: shared_hard_priority + feasibility-aware target switch.

Phase 1 (shared): identical to shared_hard_priority.
Phase 2: among undecided scenarios, keep only those that can still be settled
with the remaining budget in their easier direction:
  feasible_pos = need_pos <= remaining          (prove 超限)
Target the feasible undecided scenario with the smallest min(need_pos, need_neg)
among scenarios whose positive direction is feasible (i.e. provable 超限);
if none, fall back to shared_hard_priority's closest rule.
Within target, review highest public prob_full unreviewed lost engine.
Decisions use conservative bounds only, from reveal() return values.
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.shared_highprob_fd002_focus import prob_full_lookup


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf = prob_full_lookup(agent_input)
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
            remaining = st.B - len(st.order)
            feasible_pos = [s for s in und if st.need_pos(s) <= remaining]
            if feasible_pos:
                target = min(feasible_pos, key=lambda s: (st.need_pos(s), s))
            else:
                target = min(und, key=lambda s: (st.closeness(s), st.counts(s)[1], s))
            pool = [c for c in cands if target in served[c]]
            if not pool:
                break
            best = min(pool, key=lambda c: (-pf.get(c, 0.0), c))
            rule = f"feasible_pos_highprob:{target[0]}/{target[1]}"
        if not st.review(session, best[0], best[1]):
            break
        trace.append({"dataset": best[0], "unit": best[1], "rule": rule,
                      "prob_full": pf.get(best), "y": st.known[best]})
    return st.build_output(
        "shared_feasibility_switch",
        "shared_hard_priority phase 1; then target the undecided scenario whose 超限 proof is still feasible within remaining budget (fewest positives needed), highest public prob_full first",
        ["结局只来自 reveal 返回值。", "保守上下界判定，不猜测。"],
        {"selection_trace": trace},
    )
