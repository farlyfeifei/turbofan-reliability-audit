#!/usr/bin/env python3
"""V3: shared_hard_priority, but in phase 2 prefer engines exclusive to one
undecided scenario (not shared with an already-decided scenario is irrelevant)
and order by public prob_full; target = undecided scenario with the largest
number of exclusive unreviewed lost engines if it is a 超限-seeking scenario
(need_pos <= need_neg), else closest rule.

Concretely: phase 1 identical to shared_hard_priority. Phase 2: target the
undecided scenario with smallest need_pos (fewest positives to prove 超限) among
those with need_pos <= need_neg; review its unreviewed lost engine with highest
public prob_full. If no such scenario, closest rule. Conservative bounds only.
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
            over_seeking = [s for s in und if st.need_pos(s) <= st.need_neg(s)]
            if over_seeking:
                target = min(over_seeking, key=lambda s: (st.need_pos(s), s))
            else:
                target = min(und, key=lambda s: (st.closeness(s), st.counts(s)[1], s))
            pool = [c for c in cands if target in served[c]]
            if not pool:
                break
            best = min(pool, key=lambda c: (-pf.get(c, 0.0), c))
            rule = f"over_seeking_highprob:{target[0]}/{target[1]}"
        if not st.review(session, best[0], best[1]):
            break
        trace.append({"dataset": best[0], "unit": best[1], "rule": rule,
                      "prob_full": pf.get(best), "y": st.known[best]})
    return st.build_output(
        "shared_exclusive_s11_highprob",
        "shared_hard_priority phase 1; then target the 超限-seeking undecided scenario needing fewest positives, highest public prob_full first",
        ["结局只来自 reveal 返回值。", "保守上下界判定，不猜测。"],
        {"selection_trace": trace},
    )
