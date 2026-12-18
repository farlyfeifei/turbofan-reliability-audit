#!/usr/bin/env python3
"""Round 5 / V3 (preregistered in analysis_round5/预登记_轮5.md, section 4 V3 fallback).

Anchor phase and SRS orders as V1. Random samples are revealed one engine at a time along the
pre-shuffled order. A scenario may stop early: at prefix length m of its random sample, if the exact
hypergeometric p-value <= alpha / 2^m (alpha = 0.05), it is declared 超限 (anytime-valid by union
bound over m). Budget saved by early stopping is transferred to the other still-undecided target.
Order of service: targets alternate, one engine at a time, FD002 first; a target whose planned share
is used up and has not rejected stops receiving engines unless the other target has finished.
未超限 only by conservative upper bound.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r5_common import ALPHA, anchor_phase, apply_stat, exact_test, srs_order, statistical_decisions


def anytime_reject(st, s, pre, sample) -> bool:
    ds = s[0]
    M_rem = len(st.lost[s]) - len(pre)
    k_prev = sum(st.known[(ds, u)] for u in pre)
    for m in range(1, len(sample) + 1):
        fm = int(sum(st.known[(ds, u)] for u in sample[:m]))
        if exact_test(M_rem, k_prev, st.cap[ds], m, fm, alpha=ALPHA / (2 ** m))["reject"]:
            return True
    return False


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    trace = []
    anchors = anchor_phase(st, session, trace)
    r = st.B - len(st.order)
    targets = [s for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")]
               if s in st.lost and st.decision(s) == "证据不足" and st.unreviewed_candidates([s])]
    planned = {}
    if len(targets) == 2:
        planned[targets[0]] = math.ceil(r / 2)
        planned[targets[1]] = r - math.ceil(r / 2)
    elif len(targets) == 1:
        planned[targets[0]] = r
    info = {}
    for s in targets:
        ds = s[0]
        pre = [u for u in st.lost[s] if (ds, u) in st.known]
        cands = [u for u in st.lost[s] if (ds, u) not in st.known]
        info[s] = {"pre_revealed": pre, "order": srs_order(seed, ds, s[1], cands), "sample": [],
                   "rejected": False, "closed": False}
    idx = 0
    while len(st.order) < st.B and targets:
        active = [s for s in targets if not info[s]["rejected"] and not info[s]["closed"]
                  and len(info[s]["sample"]) < len(info[s]["order"])]
        if not active:
            break
        # prefer active targets that have not yet used their planned share
        within = [s for s in active if len(info[s]["sample"]) < planned.get(s, 0)]
        pool = within if within else active
        s = pool[idx % len(pool)]
        idx += 1
        ds = s[0]
        u = info[s]["order"][len(info[s]["sample"])]
        if not st.review(session, ds, u):
            break
        info[s]["sample"].append(u)
        trace.append({"dataset": ds, "unit": u, "rule": f"anytime_srs:{ds}/{s[1]}", "y": st.known[(ds, u)]})
        if anytime_reject(st, s, info[s]["pre_revealed"], info[s]["sample"]):
            info[s]["rejected"] = True
            trace.append({"dataset": ds, "rule": f"anytime_stop:{ds}/{s[1]}"})
    samples = {s: {"pre_revealed": info[s]["pre_revealed"], "sample": info[s]["sample"], "anytime": True}
               for s in targets}
    out = st.build_output(
        "r5_v3_anytime_srs",
        "R5 V3: anchor reviews, SRS revealed sequentially, anytime-valid exact hypergeometric rule (p_m <= 0.05/2^m) with budget transfer on early stop",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。"],
        {"selection_trace": trace, "anchors": anchors, "planned": {f"{a}/{b}": q for (a, b), q in planned.items()}},
    )
    return apply_stat(out, statistical_decisions(st, samples))
