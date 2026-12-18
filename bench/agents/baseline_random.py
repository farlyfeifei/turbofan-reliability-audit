#!/usr/bin/env python3
"""Simple baseline: random sample among lost-alarm candidates; conservative decisions.

Conservative rule (avoids claiming 未超限 unless proven):
- Let Lost_s = engines that lost alarm under scenario s.
- After reveals, let k = number of revealed Lost_s engines with Y=1 (confirmed new FN).
- Let u = number of unrevealed Lost_s engines.
- Upper bound on new FN count = k + u; lower bound = k.
- R_upper = (k+u)/N, R_lower = k/N.
- If R_lower > L_rate -> 超限 (already proven).
- Elif R_upper <= L_rate -> 未超限 (even worst case within Lost_s cannot exceed).
- Else -> 证据不足.

Note: This bound only considers Lost_s (the only engines that can contribute to new FN).
It does not claim to be optimal. It is a reproducible baseline, not a proposed method win.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

from bench.protocol import BudgetExceededError, RevealSession


def run(agent_input: dict, session: RevealSession) -> dict:
    seed = int(agent_input["random_seed"])
    L = float(agent_input["L_rate"])
    B = int(agent_input["B_total_reveals"])
    rng = random.Random(seed)

    # Candidate pool: unique (dataset, unit) that lost alarm in at least one scenario
    candidates: List[Tuple[str, int]] = []
    seen = set()
    lost_by_scenario: Dict[Tuple[str, str], List[int]] = {}
    N_map = agent_input["N"]

    for sc in agent_input["scenarios"]:
        key = (sc["dataset"], sc["scenario_id"])
        lost = [int(u) for u in sc["lost_alarm_units"]]
        lost_by_scenario[key] = lost
        for u in lost:
            ku = (sc["dataset"], u)
            if ku not in seen:
                seen.add(ku)
                candidates.append(ku)

    rng.shuffle(candidates)
    # Take up to B new reveals
    chosen: List[Tuple[str, int]] = []
    for ds, u in candidates:
        if session.reveals_used >= B:
            break
        try:
            session.reveal(ds, u)
            chosen.append((ds, u))
        except BudgetExceededError:
            break

    # Map revealed outcomes
    revealed = {k: session._revealed[k] for k in session._revealed}

    scenario_outputs = []
    for sc in agent_input["scenarios"]:
        ds = sc["dataset"]
        sid = sc["scenario_id"]
        N = int(N_map[ds])
        lost = lost_by_scenario[(ds, sid)]
        k = 0
        u_unknown = 0
        reviewed_here = []
        for unit in lost:
            key = (ds, unit)
            if key in revealed:
                reviewed_here.append(unit)
                if revealed[key] == 1:
                    k += 1
            else:
                u_unknown += 1
        R_lower = k / N
        R_upper = (k + u_unknown) / N
        if R_lower > L:
            decision = "超限"
        elif R_upper <= L:
            decision = "未超限"
        else:
            decision = "证据不足"
        scenario_outputs.append(
            {
                "dataset": ds,
                "scenario_id": sid,
                "decision": decision,
                "review_units": reviewed_here,
                "diagnostics": {
                    "n_lost": len(lost),
                    "confirmed_new_FN": k,
                    "unrevealed_lost": u_unknown,
                    "R_lower": R_lower,
                    "R_upper": R_upper,
                },
            }
        )

    return {
        "agent_name": "baseline_random",
        "method": "random sample among lost-alarm units; conservative hypergeometric-style bounds on Lost_s only",
        "scenarios": scenario_outputs,
        "review_units_global": [{"dataset": ds, "unit": u} for ds, u in chosen],
        "notes": [
            "基线，不声称优于任何其他方向。",
            "未超限仅在 Lost_s 最坏情况仍不超过 L_rate 时给出。",
        ],
    }
