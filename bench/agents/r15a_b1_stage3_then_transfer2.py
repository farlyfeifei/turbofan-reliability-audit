#!/usr/bin/env python3
"""Round 15A / B1 (preregistered in analysis_round15a_twosided_seq/预登记_15a.md).

Two-stage bidirectional: each undecided drop_s11 gets 3 draws first; remaining 2 allocated
by stage-1 hit counts (f2,f4) per prereg rules. FD002 uses Q4 weights (n=5 => reject f>=4).
FD004 uses mild gamma=0.50 from the start (public TypeI ok at n=3,4,5 with f>=3).

Only uses agent_input (public) and values returned by session.reveal().
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r9_common import prob_full_lookup, seq_pps_draw
from agents.r15a_common import C, G_MILD_FD004, G_Q4, reject_count_pps, size_trunc


def _alloc(f2: int, f4: int) -> tuple[int, int]:
    """Prereg allocation of remaining 2 draws given stage-1 hit counts."""
    if f2 == 3 and f4 == 3:
        return 0, 0
    if f2 == 3 and f4 == 2:
        return 0, 2
    if f4 == 3 and f2 == 2:
        return 2, 0
    if f2 == 2 and f4 == 2:
        return 1, 1
    if f2 == 3 and f4 <= 1:
        return 0, 2
    if f4 == 3 and f2 <= 1:
        return 2, 0
    if f2 <= 1 and f4 == 2:
        return 0, 2
    if f4 <= 1 and f2 == 2:
        return 2, 0
    if f2 <= 1 and f4 <= 1:
        return 1, 1
    # fallback: prefer FD004 mild n=5
    return 0, 2


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    pf = prob_full_lookup(agent_input)
    trace = []
    anchors = anchor_phase(st, session, trace)

    scenes = [s for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")]
              if s in st.lost and st.decision(s) == "证据不足" and st.unreviewed_candidates([s])]

    plans = {}
    for s in scenes:
        ds = s[0]
        pre = [u for u in st.lost[s] if (ds, u) in st.known]
        frame = [u for u in st.lost[s] if (ds, u) not in st.known]
        if ds == "FD004":
            gamma = G_MILD_FD004
        else:
            gamma = G_Q4["FD002"]
        w = {u: size_trunc(pf[(ds, u)], gamma) for u in frame}
        queue = seq_pps_draw(f"{seed}|r15a|b1|pps|{ds}|drop_s11", frame, w, min(5, len(frame)))
        plans[s] = {"pre": pre, "frame": frame, "gamma": gamma, "queue": queue, "cursor": 0, "drawn": []}

    def draw_from(s, k):
        ds = s[0]
        info = plans[s]
        got = []
        while len(got) < k and info["cursor"] < len(info["queue"]) and len(st.order) < st.B:
            u = info["queue"][info["cursor"]]
            info["cursor"] += 1
            if (ds, u) in st.known:
                continue
            if not st.review(session, ds, u):
                break
            info["drawn"].append(u)
            got.append(u)
            y = st.known[(ds, u)]
            trace.append({"dataset": ds, "unit": u, "rule": f"b1_pps:{ds}/drop_s11", "y": y,
                          "stage_n": len(info["drawn"])})
        return got

    # Stage 1: up to 3 each (FD002 then FD004)
    for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")]:
        if s not in plans:
            continue
        if st.decision(s) != "证据不足":
            continue
        need = 3 - len(plans[s]["drawn"])
        if need > 0:
            draw_from(s, need)

    f2 = f4 = 0
    if ("FD002", "drop_s11") in plans:
        f2 = int(sum(st.known[("FD002", u)] for u in plans[("FD002", "drop_s11")]["drawn"]))
    if ("FD004", "drop_s11") in plans:
        f4 = int(sum(st.known[("FD004", u)] for u in plans[("FD004", "drop_s11")]["drawn"]))
    a2, a4 = _alloc(f2, f4)

    if ("FD002", "drop_s11") in plans and a2 > 0 and st.decision(("FD002", "drop_s11")) == "证据不足":
        draw_from(("FD002", "drop_s11"), a2)
    if ("FD004", "drop_s11") in plans and a4 > 0 and st.decision(("FD004", "drop_s11")) == "证据不足":
        draw_from(("FD004", "drop_s11"), a4)

    samples = {s: {"pre_revealed": plans[s]["pre"], "frame": plans[s]["frame"], "sample": plans[s]["drawn"],
                   "gamma": plans[s]["gamma"]} for s in plans}

    out = st.build_output(
        "r15a_b1_stage3_then_transfer2",
        "R15A B1 (guaranteed): V1 anchors; stage1 each drop_s11 gets 3 PPS "
        "(FD002 Q4, FD004 mild γ=0.50); stage2 allocate remaining 2 by (f2,f4) prereg rules; "
        "exact count test at final n (FD002 n=5 => f>=4; FD004 f>=3) may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。",
         "预登记 analysis_round15a_twosided_seq/预登记_15a.md"],
        {"selection_trace": trace, "anchors": anchors, "stage1_f": {"FD002": f2, "FD004": f4},
         "alloc_extra": {"FD002": a2, "FD004": a4},
         "allocation": {f"{a}/{b}": len(plans[s]["drawn"]) for s, (a, b) in ((s, s) for s in plans)}},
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
        gamma = info["gamma"]
        wlist = [size_trunc(pf[(ds, u)], gamma) for u in frame]
        n = len(samp)
        t = reject_count_pps(wlist, k_prev, st.cap[ds], n, f) if n > 0 else {"p_value": 1.0, "reject": False}
        # Prereg floors: FD002 n>=5 requires f>=4; else f>=3 for n>=3
        if ds == "FD002" and n >= 5:
            fmin = 4
        elif n >= 3:
            fmin = 3
        else:
            fmin = 99
        reject = bool(t.get("reject")) and f >= fmin
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({
            "r15a_pre_revealed": info["pre_revealed"], "r15a_k_prev": k_prev,
            "r15a_frame": frame, "r15a_M": len(frame), "r15a_sample": samp,
            "r15a_n": n, "r15a_f": f, "r15a_c": C, "r15a_gamma": gamma,
            "r15a_fmin": fmin, "r15a_p_value": t["p_value"], "r15a_alpha": 0.05, "cap": st.cap[ds],
        })
        if cons == "证据不足" and reject:
            sc["decision"] = "超限"
    return out
