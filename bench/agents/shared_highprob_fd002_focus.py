#!/usr/bin/env python3
"""V1: shared_hard_priority + public-probability ordering + FD002/drop_s11 focus.

Phase 1 (shared): identical to shared_hard_priority: while an unreviewed engine's
lost-alarm belongs to >= 2 undecided scenarios, review the one serving most
undecided scenarios (same tie-breaks).
Phase 2 (focus): if FD002/drop_s11 is undecided, target it (the scenario left
undecided by shared_hard_priority); otherwise fall back to shared_hard_priority's closest rule.
Within the target, review the unreviewed lost engine with the highest public
prob_full (frozen model probability with all sensors), ties -> smallest unit.
Decisions use conservative bounds only, from reveal() return values.
"""
from __future__ import annotations

from agents.audit_common import BoundState


def prob_full_lookup(agent_input: dict) -> dict:
    df = agent_input["alarm_diff"]
    out = {}
    for ds, u, p in zip(df["dataset"], df["unit"], df["prob_full"]):
        out.setdefault((str(ds), int(u)), float(p))
    return out


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf = prob_full_lookup(agent_input)
    trace = []
    focus = ("FD002", "drop_s11")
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
            if focus in und:
                target = focus
            else:
                target = min(und, key=lambda s: (st.closeness(s), st.counts(s)[1], s))
            pool = [c for c in cands if target in served[c]]
            if not pool:
                break
            best = min(pool, key=lambda c: (-pf.get(c, 0.0), c))
            rule = f"focus_highprob:{target[0]}/{target[1]}"
        if not st.review(session, best[0], best[1]):
            break
        trace.append({"dataset": best[0], "unit": best[1], "rule": rule,
                      "prob_full": pf.get(best), "y": st.known[best]})
    return st.build_output(
        "shared_highprob_fd002_focus",
        "shared_hard_priority phase 1; then focus undecided FD002/drop_s11, reviewing its highest public prob_full engine",
        ["结局只来自 reveal 返回值。", "保守上下界判定，不猜测。"],
        {"selection_trace": trace},
    )
