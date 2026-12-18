#!/usr/bin/env python3
"""Round 3 / D10.1: explicit objective = maximize expected number of correct definite
decisions under conservative decisions (dangerous misjudge 0 by construction).

Multi-step lookahead over the remaining budget. The "confirm 超限" route of a scenario s
needs need_pos(s) more confirmed Y=1 among its unknown lost engines. Its success
probability is approximated by the Poisson-binomial probability that at least need_pos(s)
of the engines assigned to it return 1, with P(Y_c=1) := public prob_full(c)
(plug-in; public input). The "confirm 未超限" route needs need_neg(s) Y=0 outcomes.
A scenario's value = P(confirmed 超限) + P(confirmed 未超限) (at most one route is counted
via the better one when both are feasible within its own budget share).

Search: enumerate how the remaining budget r is split between the (at most few) undecided
scenarios; for each split, each scenario gets its top-q unreviewed engines by prob_full
for the 超限 route (or its lowest-prob engines for the 未超限 route); value = sum of
scenario values; choose the split with maximal value; review the next engine of the
scenario that received budget. Re-plan after every reveal (outcomes from reveal()).
Tie-break: prefer splits giving budget to scenarios with smaller closeness, then scenario key.
Decisions: conservative bounds only.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product

from agents.audit_common import BoundState
from agents.r3_common import prob_lookup, shared_phase


def pois_binom_at_least(ps, m):
    if m <= 0:
        return 1.0
    dist = [1.0]
    for p in ps:
        nd = [0.0] * (len(dist) + 1)
        for j, v in enumerate(dist):
            nd[j] += v * (1 - p)
            nd[j + 1] += v * p
        dist = nd
    return sum(dist[m:]) if m < len(dist) else 0.0


def scenario_value(st, pf, s, q):
    ds = s[0]
    k, u = st.counts(s)
    unknown = [c for c in st.unreviewed_candidates([s])]
    if q <= 0 or not unknown:
        return 0.0
    q = min(q, len(unknown))
    npos = st.need_pos(s)
    nneg = st.need_neg(s)
    v_pos = 0.0
    if npos <= q:
        top = sorted(unknown, key=lambda c: (-pf.get(c, 0.5), c))[:q]
        v_pos = pois_binom_at_least([pf.get(c, 0.5) for c in top], npos)
    v_neg = 0.0
    if nneg <= q:
        low = sorted(unknown, key=lambda c: (pf.get(c, 0.5), c))[:q]
        v_neg = pois_binom_at_least([1 - pf.get(c, 0.5) for c in low], nneg)
    return max(v_pos, v_neg)


def best_split(st, pf, und, r):
    und = sorted(und)
    best = None
    for alloc in product(range(r + 1), repeat=len(und)):
        if sum(alloc) > r:
            continue
        val = sum(scenario_value(st, pf, s, q) for s, q in zip(und, alloc))
        key = (-round(val, 12), sum(alloc), tuple(-q for q in alloc))
        if best is None or key < best[0]:
            best = (key, alloc, val)
    return best[1], best[2]


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf, _ = prob_lookup(agent_input)
    trace = []
    shared_phase(st, session, trace)
    plan_log = []
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        r = st.B - len(st.order)
        alloc, val = best_split(st, pf, und, r)
        und_sorted = sorted(und)
        plan_log.append({"remaining": r, "alloc": {f"{a}/{b}": q for (a, b), q in zip(und_sorted, alloc)}, "value": val})
        chosen_s = None
        # scenario with allocated budget; prefer larger allocation, then smaller closeness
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
            best = min(pool, key=lambda c: (-pf.get(c, 0.5), c))  # confirm 超限: high prob first
        else:
            best = min(pool, key=lambda c: (pf.get(c, 0.5), c))   # confirm 未超限: low prob first
        if not st.review(session, best[0], best[1]):
            break
        trace.append({"dataset": best[0], "unit": best[1], "rule": f"lookahead:{chosen_s[0]}/{chosen_s[1]}",
                      "prob_full": pf.get(best), "y": st.known[best]})
    return st.build_output(
        "r3_d10_lookahead_confirm",
        "D10: shared phase, then multi-step budget-split lookahead maximizing expected confirmed scenarios (public prob_full plug-in); conservative decisions",
        ["结局只来自 reveal 返回值。", "保守上下界判定，不猜测。"],
        {"selection_trace": trace, "plan_log": plan_log},
    )
