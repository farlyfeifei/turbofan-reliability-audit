#!/usr/bin/env python3
"""Round 4 order-sensitivity variant of agents.r3_d9_ppi_more_labels.

Identical schedule (shared phase, then round-robin over undecided scenarios with fewest
revealed lost-alarm engines) and identical PPI decision rule (n >= 3, one-sided 95% lower
bound > cap -> 超限). ONLY change: within the target scenario, pick by: public-probability spread order: unrevealed lost engine whose prob_full is farthest from the prob_full of already revealed lost engines of the scenario (first pick: median prob_full).
Only uses public agent_input and reveal() return values.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r3_common import override_decisions, prob_lookup, shared_phase
from agents.r3_d9_ppi_residual import MIN_N, Z
from agents.r3_d9_ppi_more_labels import n_revealed

NAME = "r4_d9_order_spread"


def _spread(st, skey, pool, pf):
    ds = skey[0]
    rev = [pf.get((ds, u), 0.5) for u in st.lost[skey] if (ds, u) in st.known]
    if not rev:
        vals = sorted((pf.get(c, 0.5), c) for c in pool)
        return vals[(len(vals) - 1) // 2][1]
    return min(pool, key=lambda c: (-min(abs(pf.get(c, 0.5) - r) for r in rev), c))


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf, _ = prob_lookup(agent_input)
    trace = []
    shared_phase(st, session, trace)
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        target = None
        for s in sorted(und, key=lambda s: (n_revealed(st, s), s)):
            pool = st.unreviewed_candidates([s])
            if pool:
                target = _spread(st, s, pool, pf)
                break
        if target is None:
            break
        if not st.review(session, target[0], target[1]):
            break
        trace.append({"dataset": target[0], "unit": target[1], "rule": NAME, "y": st.known[target]})
    out = st.build_output(
        NAME,
        "Round 4 order check: r3_d9_ppi_more_labels schedule with alternative public within-scenario order; same PPI rule",
        ["结局只来自 reveal 返回值。", "只允许 证据不足->超限；未超限仍需保守上界证明。"],
        {"selection_trace": trace},
    )
    new = {}
    for skey, lost in st.lost.items():
        if st.decision(skey) != "证据不足":
            continue
        ds = skey[0]
        M = len(lost)
        S = [u for u in lost if (ds, u) in st.known]
        n = len(S)
        k, u = st.counts(skey)
        diag = {"d9_n_revealed_lost": n}
        if n >= MIN_N and n < M:
            res = [st.known[(ds, uu)] - pf.get((ds, uu), 0.5) for uu in S]
            mean_res = sum(res) / n
            var = sum((r - mean_res) ** 2 for r in res) / (n - 1)
            k_hat = sum(pf.get((ds, uu), 0.5) for uu in lost) + M * mean_res
            se = (M / math.sqrt(n)) * math.sqrt(var) * math.sqrt(max(0.0, 1 - n / M))
            k_lo = max(float(k), k_hat - Z * se)
            diag.update({"d9_K_hat": k_hat, "d9_se": se, "d9_K_lower95": k_lo, "cap": st.cap[ds]})
            new[skey] = ("超限" if k_lo > st.cap[ds] else "证据不足", diag)
        else:
            new[skey] = ("证据不足", diag)
    return override_decisions(out, new)
