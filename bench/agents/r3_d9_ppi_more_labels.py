#!/usr/bin/env python3
"""Round 3 / D9 variant: give the PPI residual correction enough revealed outcomes.

Phase 1: shared_hard_priority shared phase (unchanged).
Phase 2: while budget remains and some scenario is conservative-undecided, pick the
undecided scenario with the fewest revealed lost-alarm engines (tie -> (dataset, scenario)),
and review its smallest-unit-id unrevealed lost engine (public order, not probability order,
to limit selection on the predictor).
Decision: identical PPI rule as r3_d9_ppi_residual (n >= 3, one-sided 95% lower bound of
residual-corrected estimate > cap -> 超限). Only 证据不足 -> 超限 beyond conservative bounds.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r3_common import override_decisions, prob_lookup, shared_phase
from agents.r3_d9_ppi_residual import MIN_N, Z


def n_revealed(st, skey):
    ds = skey[0]
    return sum(1 for u in st.lost[skey] if (ds, u) in st.known)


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
                target = min(pool)
                break
        if target is None:
            break
        if not st.review(session, target[0], target[1]):
            break
        trace.append({"dataset": target[0], "unit": target[1], "rule": "ppi_more_labels_unit_order", "y": st.known[target]})
    out = st.build_output(
        "r3_d9_ppi_more_labels",
        "D9: shared phase, then add revealed outcomes to the undecided scenario with fewest revealed lost engines (unit-id order); PPI residual lower bound may turn 证据不足 into 超限",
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
