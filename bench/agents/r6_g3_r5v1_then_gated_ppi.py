#!/usr/bin/env python3
"""Round 6 / G3 (preregistered alternative in analysis_round6/预登记_轮6.md, section 4).

1. Run the round-5 V1 schedule and decisions exactly (anchor phase, SRS split at locked seed,
   conservative bounds + exact hypergeometric test).
2. For scenarios still 证据不足 afterwards: model-assisted 超限 only if the D9 PPI rule proposes
   超限 AND the scenario-level consistency check says 未发现不一致.
Guaranteed decisions from V1 are unchanged. The added decisions are model-assisted hints.
"""
from __future__ import annotations

from agents.r3_common import override_decisions, prob_lookup
from agents.r5_v1_anchor_srs_split import run as run_v1
from agents.audit_common import BoundState
from agents.r6_common import gated_decisions


class _Replay:
    """Wraps the session and records reveal return values, so the decision layer sees exactly
    what V1 saw without reading session internals."""

    def __init__(self, session):
        self._s = session
        self.seen = {}

    @property
    def reveals_remaining(self):
        return getattr(self._s, "reveals_remaining", 1)

    def reveal(self, ds, unit):
        y = self._s.reveal(ds, unit)
        self.seen[(str(ds), int(unit))] = int(y)
        return y


def run(agent_input: dict, session) -> dict:
    rp = _Replay(session)
    out = run_v1(agent_input, rp)
    st = BoundState(agent_input)
    for k, y in rp.seen.items():
        st.known[k] = y
    pf, _ = prob_lookup(agent_input)
    out["agent_name"] = "r6_g3_r5v1_then_gated_ppi"
    out["method"] = ("R6 G3: round-5 V1 (locked seed) schedule and guaranteed decisions; remaining 证据不足 -> "
                     "model-assisted 超限 only if PPI proposes 超限 and scenario-level consistency check is 未发现不一致")
    out["notes"] = list(out.get("notes", [])) + ["追加的模型辅助判定属于模型辅助提示，不是有保证的判定。"]
    return override_decisions(out, gated_decisions(st, out, pf, "scene"))
