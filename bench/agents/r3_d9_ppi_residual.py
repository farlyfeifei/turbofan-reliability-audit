#!/usr/bin/env python3
"""Round 3 / D9.1 + D9.4: prediction-powered (PPI-style) estimate of the new-FN count,
fused with conservative counting bounds; may only turn 证据不足 into 超限.

Review schedule: identical to shared_hard_priority (both phases).

For scenario s with lost-alarm set Lost_s (M engines), predictor f_i = PUBLIC prob_full(i)
(frozen model probability with all sensors; public input). For the revealed subset S of Lost_s:
    K_hat = sum_{i in Lost_s} f_i + (M / n) * sum_{i in S} (Y_i - f_i),     n = |S|
(PPI / difference estimator: model prediction on all lost engines + residual correction
from revealed outcomes). With the conservative bounds k <= K <= k + u:
    K_lo = max(k, K_hat - z * se),  se = (M / sqrt(n)) * sd_S(Y - f) * sqrt(1 - n/M)
(normal approximation, one-sided z = 1.6449 for 95%; finite-population factor).
Pre-set: need n >= 3 revealed lost engines of the scenario; otherwise no PPI decision.
Decision for a conservative 证据不足 scenario:
    if n >= 3 and K_lo > cap  -> 超限   (model-assisted statistical evidence; basis: public
                                        prob_full + revealed outcomes only)
    else                      -> 证据不足
Never outputs 未超限 without conservative proof, so it cannot create a dangerous misjudge;
it can create 误报超限.
Caveats: S is adaptively selected (not a random sample), so the normal interval is not
guaranteed to cover; prob_full is the audited model's own probability and may be
miscalibrated. Disclosed as assumptions.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r3_common import override_decisions, prob_lookup, run_shared_priority_schedule

Z = 1.6448536269514722
MIN_N = 3


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf, _ = prob_lookup(agent_input)
    trace = []
    run_shared_priority_schedule(st, session, trace)
    out = st.build_output(
        "r3_d9_ppi_residual",
        "D9: shared_hard_priority schedule; conservative decisions, plus PPI-style residual-corrected estimate with one-sided 95% lower bound that may turn 证据不足 into 超限",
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
