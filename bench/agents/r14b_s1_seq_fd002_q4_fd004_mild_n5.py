#!/usr/bin/env python3
"""Round 14B / S1 (preregistered in analysis_round14b_adaptive_exact/预登记_14b.md).

Sequential budget transfer: FD002 first with Q4-PPS n_max=4 and nested early-stop;
FD004 gets leftover; if n>=5 uses mild trunc-PPS gamma=0.50 with count exact test (f>=3),
else Q4 gamma=2.30 at n=4.

Only uses agent_input (public) and values returned by session.reveal().
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r9_common import prob_full_lookup, seq_pps_draw
from agents.r14b_common import (
    C, G_MILD_FD004_N5, G_Q4, reject_count_pps, size_q4, size_trunc,
)


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    pf = prob_full_lookup(agent_input)
    trace = []
    anchors = anchor_phase(st, session, trace)

    targets = [s for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")]
               if s in st.lost and st.decision(s) == "证据不足" and st.unreviewed_candidates([s])]
    # Fixed order: FD002 then FD004 among remaining targets
    order = [s for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")] if s in targets]

    samples = {}
    meta = {"phase": [], "allocation": {}}

    for s in order:
        ds = s[0]
        rem_budget = st.B - len(st.order)
        if rem_budget <= 0:
            break
        if st.decision(s) != "证据不足":
            continue
        pre = [u for u in st.lost[s] if (ds, u) in st.known]
        cands = [u for u in st.lost[s] if (ds, u) not in st.known]
        if not cands:
            continue

        if ds == "FD002":
            n_max = min(4, rem_budget, len(cands))
            w = {u: size_q4(pf[(ds, u)], ds) for u in cands}
            take = seq_pps_draw(f"{seed}|r14b|s1|pps|FD002|drop_s11", cands, w, n_max)
            drawn = []
            f = 0
            stop_reason = "full"
            for m, u in enumerate(take, start=1):
                if len(st.order) >= st.B or not st.review(session, ds, u):
                    stop_reason = "budget"
                    break
                y = st.known[(ds, u)]
                drawn.append(u)
                f += int(y)
                trace.append({"dataset": ds, "unit": u, "rule": f"s1_q4_pps:{ds}/drop_s11", "y": y, "m": m, "f": f})
                if m == 2 and f == 0:
                    stop_reason = "futility_m2"
                    break
                if m == 3 and f == 3:
                    stop_reason = "efficacy_m3"
                    break
                if m == 3 and f <= 1:
                    stop_reason = "futility_m3"
                    break
            samples[s] = {
                "pre_revealed": pre, "frame": cands, "sample": drawn,
                "gamma": G_Q4[ds], "mode": "q4_seq", "stop_reason": stop_reason,
                "weights_kind": "q4",
            }
            meta["phase"].append({"dataset": ds, "n": len(drawn), "stop": stop_reason})
            meta["allocation"][f"{ds}/drop_s11"] = len(drawn)
        else:
            # FD004: use all remaining budget; choose mild vs Q4 by planned n
            n_plan = min(rem_budget, len(cands))
            if n_plan >= 5:
                gamma = G_MILD_FD004_N5
                n_take = min(5, n_plan)  # use 5 for mild test; leave unused if rem>5
                seed_str = f"{seed}|r14b|s1|pps_mild|FD004|drop_s11"
                mode = "mild_n5"
            elif n_plan == 4:
                gamma = G_Q4["FD004"]
                n_take = 4
                seed_str = f"{seed}|r14b|s1|pps_q4|FD004|drop_s11"
                mode = "q4_n4"
            elif n_plan == 3:
                gamma = G_Q4["FD004"]
                n_take = 3
                seed_str = f"{seed}|r14b|s1|pps_q4|FD004|drop_s11"
                mode = "q4_n3"
            else:
                gamma = G_Q4["FD004"]
                n_take = n_plan
                seed_str = f"{seed}|r14b|s1|pps_q4|FD004|drop_s11"
                mode = f"q4_n{n_plan}"
            w = {u: size_trunc(pf[(ds, u)], gamma) for u in cands}
            take = seq_pps_draw(seed_str, cands, w, n_take)
            drawn = []
            for u in take:
                if len(st.order) >= st.B or not st.review(session, ds, u):
                    break
                y = st.known[(ds, u)]
                drawn.append(u)
                trace.append({"dataset": ds, "unit": u, "rule": f"s1_{mode}:{ds}/drop_s11", "y": y})
            samples[s] = {
                "pre_revealed": pre, "frame": cands, "sample": drawn,
                "gamma": gamma, "mode": mode, "weights_kind": mode,
            }
            meta["phase"].append({"dataset": ds, "n": len(drawn), "mode": mode, "gamma": gamma})
            meta["allocation"][f"{ds}/drop_s11"] = len(drawn)

    out = st.build_output(
        "r14b_s1_seq_fd002_q4_fd004_mild_n5",
        "R14B S1 (guaranteed): V1 anchors; FD002 first Q4-PPS n_max=4 with nested early-stop; "
        "FD004 gets leftover — if n>=5 mild trunc-PPS gamma=0.50 exact count test (f>=3), else Q4 at n=4; "
        "exact design-based test may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。",
         "预登记 analysis_round14b_adaptive_exact/预登记_14b.md"],
        {"selection_trace": trace, "anchors": anchors, **meta},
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
        t = reject_count_pps(wlist, k_prev, st.cap[ds], n, f) if n > 0 else {"p_value": 1.0, "reject": False, "n_H0_sets": 0}
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({
            "r14b_pre_revealed": info["pre_revealed"], "r14b_k_prev": k_prev,
            "r14b_frame": frame, "r14b_M": len(frame), "r14b_sample": samp,
            "r14b_n": n, "r14b_f": f, "r14b_c": C, "r14b_gamma": gamma,
            "r14b_mode": info["mode"], "r14b_p_value": t["p_value"], "r14b_alpha": 0.05,
            "cap": st.cap[ds],
        })
        if cons == "证据不足" and t.get("reject"):
            sc["decision"] = "超限"
    return out
