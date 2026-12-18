#!/usr/bin/env python3
"""Round 5 / V2 (preregistered in analysis_round5/预登记_轮5.md, section 4 V2).

1. Conservative phase: full schedule of r3_d10_lookahead_confirm (shared phase + lookahead split),
   outcomes only from reveal() return values.
2. Random sampling phase: if budget remains and FD002/drop_s11 is conservative-undecided, use all
   remaining budget to draw an SRS without replacement from its currently unrevealed lost engines.
3. Decision: conservative bounds; exact one-sided hypergeometric test (alpha=0.05) may turn
   证据不足 into 超限 for the sampled scenario. 未超限 only by conservative upper bound.
"""
from __future__ import annotations

from itertools import product

from agents.audit_common import BoundState
from agents.r3_common import prob_lookup, shared_phase
from agents.r3_d10_lookahead_confirm import best_split
from agents.r5_common import apply_stat, srs_order, statistical_decisions


def d10_schedule(st: BoundState, session, pf, trace: list) -> None:
    """Identical control flow to agents.r3_d10_lookahead_confirm.run (schedule only)."""
    shared_phase(st, session, trace)
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        r = st.B - len(st.order)
        alloc, val = best_split(st, pf, und, r)
        und_sorted = sorted(und)
        chosen_s = None
        order = sorted(zip(und_sorted, alloc), key=lambda t: (-t[1], st.closeness(t[0]), t[0]))
        for s, q in order:
            if q > 0 and st.unreviewed_candidates([s]):
                chosen_s = s
                break
        if chosen_s is None:
            break
        pool = st.unreviewed_candidates([chosen_s])
        npos, nneg = st.need_pos(chosen_s), st.need_neg(chosen_s)
        if npos <= nneg:
            best = min(pool, key=lambda c: (-pf.get(c, 0.5), c))
        else:
            best = min(pool, key=lambda c: (pf.get(c, 0.5), c))
        if not st.review(session, best[0], best[1]):
            break
        trace.append({"dataset": best[0], "unit": best[1], "rule": f"lookahead:{chosen_s[0]}/{chosen_s[1]}",
                      "y": st.known[best]})


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    pf, _ = prob_lookup(agent_input)
    trace = []
    d10_schedule(st, session, pf, trace)
    samples = {}
    s = ("FD002", "drop_s11")
    if len(st.order) < st.B and st.decision(s) == "证据不足":
        ds = s[0]
        pre = [u for u in st.lost[s] if (ds, u) in st.known]
        cands = [u for u in st.lost[s] if (ds, u) not in st.known]
        order = srs_order(seed, ds, s[1], cands)
        drawn = []
        for u in order:
            if len(st.order) >= st.B:
                break
            if not st.review(session, ds, u):
                break
            drawn.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": "srs:FD002/drop_s11", "y": st.known[(ds, u)]})
        samples[s] = {"pre_revealed": pre, "sample": drawn}
    out = st.build_output(
        "r5_v2_conservative_then_srs",
        "R5 V2: r3_d10 conservative schedule; remaining budget spent on an SRS from unrevealed lost engines of FD002/drop_s11; exact hypergeometric test (alpha=0.05) may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。"],
        {"selection_trace": trace},
    )
    return apply_stat(out, statistical_decisions(st, samples))
