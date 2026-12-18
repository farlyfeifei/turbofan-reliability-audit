#!/usr/bin/env python3
"""Round 3 / D7 variant: make the anytime hypergeometric test observable by sampling
along its pre-fixed public order.

Phase 1: shared_hard_priority shared phase (unchanged).
Phase 2: while budget remains and some scenario is conservative-undecided, pick the
undecided scenario whose observed prefix (engines of Lost_s in ascending unit id, revealed)
is shortest; tie -> (dataset, scenario). Review the first unrevealed engine in that
scenario's ascending-unit-id order. This extends the prefix that the D7 test uses.
Decision: identical rule as r3_d7_anytime_hypergeom (alpha = 0.05, threshold 20,
average e-value over prefix lengths). Only 证据不足 -> 超限 is possible beyond conservative
bounds; 未超限 still requires conservative proof.
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r3_common import override_decisions, shared_phase
from agents.r3_d7_anytime_hypergeom import ALPHA, e_average


def prefix_len(st, skey):
    ds = skey[0]
    n = 0
    for u in sorted(st.lost[skey]):
        if (ds, u) in st.known:
            n += 1
        else:
            break
    return n


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    trace = []
    shared_phase(st, session, trace)
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        und = sorted(und, key=lambda s: (prefix_len(st, s), s))
        target = None
        for s in und:
            ds = s[0]
            nxt = [u for u in sorted(st.lost[s]) if (ds, u) not in st.known]
            if nxt:
                target = (s, nxt[0])
                break
        if target is None:
            break
        s, u = target
        if not st.review(session, s[0], u):
            break
        trace.append({"dataset": s[0], "unit": u, "rule": f"prefix_order:{s[0]}/{s[1]}", "y": st.known[(s[0], u)]})
    out = st.build_output(
        "r3_d7_prefix_sampling_hypergeom",
        "D7: shared phase, then extend the ascending-unit-id prefix of undecided scenarios; anytime averaged hypergeometric e-value (alpha=0.05) may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "只允许 证据不足->超限 的统计判定；未超限仍需保守上界证明。"],
        {"selection_trace": trace},
    )
    new = {}
    for skey, lost in st.lost.items():
        if st.decision(skey) != "证据不足":
            continue
        ds = skey[0]
        prefix = []
        for u in sorted(lost):
            if (ds, u) in st.known:
                prefix.append(st.known[(ds, u)])
            else:
                break
        e_avg, _ = e_average(len(lost), st.cap[ds], prefix)
        diag = {"d7_prefix_len": len(prefix), "d7_prefix_failures": int(sum(prefix)),
                "d7_e_average": e_avg, "d7_threshold": 1 / ALPHA}
        new[skey] = ("超限" if e_avg >= 1 / ALPHA else "证据不足", diag)
    return override_decisions(out, new)
