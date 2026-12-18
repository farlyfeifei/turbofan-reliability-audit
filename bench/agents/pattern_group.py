#!/usr/bin/env python3
"""Alarm-change pattern grouping.

Each engine gets a pattern = the set of scenarios in which it lost its alarm
(from the public alarm table). Engines with the same pattern form a group; one
review of a group member updates the bounds of every scenario in that pattern.
Selection (deterministic, adaptive):
  - groups are ranked by how many currently undecided scenarios their pattern covers
    (desc), then by dataset, then pattern.
  - round-robin: each pass takes the next unreviewed engine (smallest unit id) from
    each group that still covers an undecided scenario, in rank order, until B is used
    or nothing is undecided. So groups covering several undecided scenarios are served
    first in every pass, and passes continue through single-scenario groups.
Decisions use conservative bounds only, from reveal() return values.
"""
from __future__ import annotations

from agents.audit_common import BoundState


def patterns(st: BoundState):
    groups = {}
    units = set()
    for s, lost in st.lost.items():
        for u in lost:
            units.add((s[0], u))
    for ds, u in sorted(units):
        pat = tuple(sorted(s[1] for s, lost in st.lost.items() if s[0] == ds and u in lost))
        groups.setdefault((ds, pat), []).append(u)
    return groups


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    groups = patterns(st)
    trace = []
    stop = False
    while not stop and len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        und_set = set(und)
        ranked = []
        for (ds, pat), members in groups.items():
            cov = sum(1 for sid in pat if (ds, sid) in und_set)
            left = [u for u in members if (ds, u) not in st.known]
            if cov > 0 and left:
                ranked.append((-cov, ds, pat))
        if not ranked:
            break
        ranked.sort()
        progressed = False
        for _, ds, pat in ranked:
            if len(st.order) >= st.B or not st.undecided():
                stop = True
                break
            und_set = set(st.undecided())
            if not any((ds, sid) in und_set for sid in pat):
                continue
            left = [u for u in groups[(ds, pat)] if (ds, u) not in st.known]
            if not left:
                continue
            u = min(left)
            if not st.review(session, ds, u):
                stop = True
                break
            progressed = True
            trace.append({"dataset": ds, "unit": u, "pattern": list(pat), "y": st.known[(ds, u)]})
        if not progressed:
            break
    out = st.build_output(
        "pattern_group",
        "group engines by lost-alarm scenario pattern; round-robin reviews over groups ranked by undecided-scenario coverage",
        ["结局只来自 reveal 返回值。", "保守上下界判定，不猜测。"],
        {"selection_trace": trace},
    )
    out["pattern_groups"] = [
        {"dataset": ds, "pattern": list(pat), "units": members} for (ds, pat), members in sorted(groups.items())
    ]
    return out
