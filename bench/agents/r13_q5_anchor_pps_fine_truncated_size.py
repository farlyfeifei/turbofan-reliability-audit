#!/usr/bin/env python3
"""Round 13 / Q5 (preregistered in analysis_round13/预登记_轮13.md, section 3; selected by
analysis_round13/选择规则_轮13_预设.md). Same as round-12 Q4 except the truncated PPS size measure:
w = min(prob_full, c) ** gamma, FD002 c 0.6 gamma 3.15, FD004 c 0.75 gamma 3.15; split stays (4, 4).
Random-source round tag r13. Guaranteed statistical decision.

1. Anchor phase identical to round-5 V1.
2. Remaining budget split between conservative-undecided drop_s11 (FD002 gets ceil(r/2)).
3. Each target draws its share by sequential PPS without replacement from its unrevealed lost-alarm engines
   (same frame as V1), size w = min(prob_full, c_ds) ** gamma_ds.
4. Decision: conservative bounds + exact design-based PPS test (alpha = 0.05) with the same size measure, which may
   only turn 证据不足 into 超限.
Only uses agent_input (public) and values returned by session.reveal().
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r9_common import prob_full_lookup, pps_exact_test, seq_pps_draw

C = {"FD002": 0.6, "FD004": 0.75}
GAMMA = {"FD002": 3.15, "FD004": 3.15}


def size(p: float, ds: str) -> float:
    return min(p, C[ds]) ** GAMMA[ds]


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    pf = prob_full_lookup(agent_input)
    trace = []
    anchors = anchor_phase(st, session, trace)
    r = st.B - len(st.order)
    targets = [s for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")]
               if s in st.lost and st.decision(s) == "证据不足" and st.unreviewed_candidates([s])]
    alloc = {}
    if len(targets) == 2:
        alloc[targets[0]] = math.ceil(r / 2)
        alloc[targets[1]] = r - math.ceil(r / 2)
    elif len(targets) == 1:
        alloc[targets[0]] = r
    samples = {}
    for s in targets:
        ds = s[0]
        pre = [u for u in st.lost[s] if (ds, u) in st.known]
        cands = [u for u in st.lost[s] if (ds, u) not in st.known]
        w = {u: size(pf[(ds, u)], ds) for u in cands}
        take = seq_pps_draw(f"{seed}|r13|pps|{ds}|drop_s11", cands, w, max(0, alloc.get(s, 0)))
        drawn = []
        for u in take:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawn.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"pps_trunc_c{C[ds]}_gamma{GAMMA[ds]}:{ds}/drop_s11", "y": st.known[(ds, u)]})
        samples[s] = {"pre_revealed": pre, "frame": cands, "sample": drawn}
    out = st.build_output(
        "r13_q5_anchor_pps_fine_truncated_size",
        "R13 Q5 (guaranteed): V1 anchors; remaining budget split between undecided drop_s11; sequential PPS without replacement (size = min(prob_full, c)^gamma, FD002 c 0.6 gamma 3.15, FD004 c 0.75 gamma 3.15) on the V1 frame; exact design-based test (alpha=0.05) may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。", "预登记 analysis_round13/预登记_轮13.md"],
        {"selection_trace": trace, "anchors": anchors, "allocation": {f"{a}/{b}": q for (a, b), q in alloc.items()}},
    )
    for sc in out["scenarios"]:
        key = (sc["dataset"], sc["scenario_id"])
        if key not in samples:
            continue
        ds = key[0]
        info = samples[key]
        cons = sc["decision"]
        k_prev = sum(st.known[(ds, u)] for u in info["pre_revealed"])
        samp = info["sample"]
        f = int(sum(st.known[(ds, u)] for u in samp))
        frame = sorted(info["frame"])
        t = pps_exact_test([size(pf[(ds, u)], ds) for u in frame], k_prev, st.cap[ds], len(samp), f)
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({"r13_pre_revealed": info["pre_revealed"], "r13_k_prev": k_prev,
                                  "r13_frame": frame, "r13_M": len(frame), "r13_sample": samp,
                                  "r13_n": len(samp), "r13_f": f, "r13_c": C[ds], "r13_gamma": GAMMA[ds],
                                  "r13_p_value": t["p_value"], "r13_alpha": 0.05, "cap": st.cap[ds]})
        if cons == "证据不足" and samp and t["reject"]:
            sc["decision"] = "超限"
    return out
