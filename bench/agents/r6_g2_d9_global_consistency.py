#!/usr/bin/env python3
"""Round 6 / G2 (preregistered in analysis_round6/预登记_轮6.md, section 4).

Schedule: identical to r3_d9_ppi_more_labels.
Decision: D9 PPI rule, but model-assisted 超限 is allowed only if the GLOBAL consistency check
(all engines revealed in the run; Poisson-binomial lower tail vs public prob_full; beta=0.05,
n_min=3) says 未发现不一致. Model-assisted hint only; not a guaranteed decision.
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r3_common import override_decisions, prob_lookup
from agents.r6_common import d9_more_labels_schedule, gated_decisions


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf, _ = prob_lookup(agent_input)
    trace = []
    d9_more_labels_schedule(st, session, trace)
    out = st.build_output(
        "r6_g2_d9_global_consistency",
        "R6 G2: D9 more-labels schedule; PPI model-assisted 超限 only if global consistency check over all revealed engines (Poisson-binomial lower tail, beta=0.05, n_min=3) is 未发现不一致",
        ["结局只来自 reveal 返回值。", "模型辅助提示，不是有保证的判定。", "只允许 证据不足->超限；未超限仍需保守上界证明。"],
        {"selection_trace": trace},
    )
    return override_decisions(out, gated_decisions(st, out, pf, "global"))
