#!/usr/bin/env python3
"""Round-3 helpers (new file). Only uses agent_input (public) and reveal() return values.

Reuses agents.audit_common.BoundState (conservative bounds, budget-safe reveal wrapper).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from agents.audit_common import BoundState

Key = Tuple[str, int]
SKey = Tuple[str, str]


def prob_lookup(agent_input: dict) -> Tuple[Dict[Key, float], Dict[Tuple[str, str, int], float]]:
    """Public frozen-model probabilities from agent_input['alarm_diff']."""
    df = agent_input["alarm_diff"]
    pf: Dict[Key, float] = {}
    pm: Dict[Tuple[str, str, int], float] = {}
    for ds, u, sid, a, b in zip(df["dataset"], df["unit"], df["scenario_id"], df["prob_full"], df["prob_missing"]):
        pf.setdefault((str(ds), int(u)), float(a))
        pm[(str(ds), str(sid), int(u))] = float(b)
    return pf, pm


def shared_phase(st: BoundState, session, trace: list) -> None:
    """Identical to shared_hard_priority phase 1: while a candidate serves >= 2 undecided
    scenarios, review the one serving most (same tie-breaks)."""
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            return
        cands = st.unreviewed_candidates(und)
        if not cands:
            return
        served = {c: st.serves(c, und) for c in cands}
        shared = [c for c in cands if len(served[c]) >= 2]
        if not shared:
            return
        best = min(shared, key=lambda c: (-len(served[c]), min(st.closeness(s) for s in served[c]), c))
        if not st.review(session, best[0], best[1]):
            return
        trace.append({"dataset": best[0], "unit": best[1], "rule": "shared",
                      "served_undecided": [f"{a}/{b}" for a, b in served[best]], "y": st.known[best]})


def run_shared_priority_schedule(st: BoundState, session, trace: list) -> None:
    """Full shared_hard_priority schedule (both phases), for strategies that only change the decision rule."""
    shared_phase(st, session, trace)
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        cands = st.unreviewed_candidates(und)
        if not cands:
            break
        served = {c: st.serves(c, und) for c in cands}
        target = min(und, key=lambda s: (st.closeness(s), st.counts(s)[1], s))
        pool = [c for c in cands if target in served[c]]
        if not pool:
            break
        best = min(pool)
        if not st.review(session, best[0], best[1]):
            break
        trace.append({"dataset": best[0], "unit": best[1], "rule": f"closest_scenario:{target[0]}/{target[1]}",
                      "served_undecided": [f"{a}/{b}" for a, b in served[best]], "y": st.known[best]})


def settles_if(st: BoundState, skey: SKey, y: int) -> bool:
    """Would scenario skey become decided (by conservative bounds) if one more of its
    unknown lost-alarm engines were revealed with outcome y?"""
    ds = skey[0]
    k, u = st.counts(skey)
    if u <= 0:
        return False
    if y == 1:
        k2, u2 = k + 1, u - 1
    else:
        k2, u2 = k, u - 1
    return k2 > st.cap[ds] or k2 + u2 <= st.cap[ds]


def override_decisions(out: dict, new_decisions: Dict[SKey, Tuple[str, dict]]) -> dict:
    for sc in out["scenarios"]:
        key = (sc["dataset"], sc["scenario_id"])
        if key in new_decisions:
            dec, diag = new_decisions[key]
            sc["conservative_decision"] = sc["decision"]
            sc["decision"] = dec
            sc["diagnostics"].update(diag)
    return out
