#!/usr/bin/env python3
"""Conservative control: NO reviews at all.

Decide only from public lost-alarm counts:
  upper = n_lost / N, lower = 0.
  upper <= L_rate -> 未超限 (even if every lost-alarm engine failed, still not over)
  otherwise      -> 证据不足 (cannot prove 超限 without any outcome)
Never outputs a guess, so it cannot produce a dangerous misjudge by construction.
"""
from __future__ import annotations

from agents.audit_common import BoundState


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    return st.build_output(
        "conservative_no_review",
        "no reveals; decisions from public lost-alarm upper/lower bounds only",
        ["完全不调用 reveal。", "只在公开失告警数已保证不超过 L_rate 时判未超限。"],
    )
