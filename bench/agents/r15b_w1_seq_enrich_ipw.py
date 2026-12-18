#!/usr/bin/env python3
"""Round 15B / W1 (preregistered in analysis_round15b_weighted_exact/预登记_15b.md).

14B-S1 sequential budget transfer + weighted enrich exact tests:
- FD002: Q4-PPS n_max=4; R={f>=3} U {f==2 & T_inv_pihat>=t*}
- FD004 n>=5: mild gamma=0.50; R={f>=3} only
- FD004 n==4: Q4; R={f>=3} U {f==2 & T_inv_w>=t*}
- FD004 n==3: R={f==3}

Only uses agent_input (public) and values returned by session.reveal().
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r9_common import prob_full_lookup, seq_pps_draw
from agents.r14b_common import reject_count_pps
from agents.r15b_common import (
    C, G_MILD_FD004_N5, G_Q4,
    T_STAR_FD002_N4_INV_PIHAT, T_STAR_FD004_N4_INV_W,
    decide_enrich, first_order_inclusion, scores_inv_pihat, scores_inv_w, size_trunc,
)


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    pf = prob_full_lookup(agent_input)
    trace = []
    anchors = anchor_phase(st, session, trace)

    targets = [s for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")]
               if s in st.lost and st.decision(s) == "证据不足" and st.unreviewed_candidates([s])]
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
            w = {u: size_trunc(pf[(ds, u)], G_Q4[ds]) for u in cands}
            take = seq_pps_draw(f"{seed}|r15b|w1|pps|FD002|drop_s11", cands, w, n_max)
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
                trace.append({"dataset": ds, "unit": u, "rule": "w1_q4_enrich_pihat:FD002/drop_s11", "y": y, "m": m, "f": f})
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
                "gamma": G_Q4[ds], "mode": "q4_seq_enrich_inv_pihat", "stop_reason": stop_reason,
                "score_kind": "inv_pihat", "t_star": T_STAR_FD002_N4_INV_PIHAT,
            }
            meta["phase"].append({"dataset": ds, "n": len(drawn), "stop": stop_reason})
            meta["allocation"][f"{ds}/drop_s11"] = len(drawn)
        else:
            n_plan = min(rem_budget, len(cands))
            if n_plan >= 5:
                gamma = G_MILD_FD004_N5
                n_take = min(5, n_plan)
                seed_str = f"{seed}|r15b|w1|pps_mild|FD004|drop_s11"
                mode = "mild_n5_count"
                score_kind = None
                t_star = None
            elif n_plan == 4:
                gamma = G_Q4["FD004"]
                n_take = 4
                seed_str = f"{seed}|r15b|w1|pps_q4|FD004|drop_s11"
                mode = "q4_n4_enrich_inv_w"
                score_kind = "inv_w"
                t_star = T_STAR_FD004_N4_INV_W
            elif n_plan == 3:
                gamma = G_Q4["FD004"]
                n_take = 3
                seed_str = f"{seed}|r15b|w1|pps_q4|FD004|drop_s11"
                mode = "q4_n3_count"
                score_kind = None
                t_star = None
            else:
                gamma = G_Q4["FD004"]
                n_take = n_plan
                seed_str = f"{seed}|r15b|w1|pps_q4|FD004|drop_s11"
                mode = f"q4_n{n_plan}"
                score_kind = None
                t_star = None
            w = {u: size_trunc(pf[(ds, u)], gamma) for u in cands}
            take = seq_pps_draw(seed_str, cands, w, n_take)
            drawn = []
            for u in take:
                if len(st.order) >= st.B or not st.review(session, ds, u):
                    break
                y = st.known[(ds, u)]
                drawn.append(u)
                trace.append({"dataset": ds, "unit": u, "rule": f"w1_{mode}:FD004/drop_s11", "y": y})
            samples[s] = {
                "pre_revealed": pre, "frame": cands, "sample": drawn,
                "gamma": gamma, "mode": mode, "score_kind": score_kind, "t_star": t_star,
            }
            meta["phase"].append({"dataset": ds, "n": len(drawn), "mode": mode, "gamma": gamma})
            meta["allocation"][f"{ds}/drop_s11"] = len(drawn)

    out = st.build_output(
        "r15b_w1_seq_enrich_ipw",
        "R15B W1 (guaranteed): 14B-S1 sequential transfer + weighted enrich exact tests "
        "(FD002 inv_pihat f=2 enrich; FD004 n4 inv_w f=2 enrich; FD004 n5 count-only)",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。",
         "预登记 analysis_round15b_weighted_exact/预登记_15b.md"],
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
        # Map sample failures into frame index for T
        idx = {u: i for i, u in enumerate(frame)}
        fail_idx = [idx[u] for u in samp if st.known[(ds, u)] == 1 and u in idx]
        score_kind = info.get("score_kind")
        t_star = info.get("t_star")
        if score_kind == "inv_pihat" and n > 0:
            sc_list = scores_inv_pihat(wlist, n)
            T = float(sum(sc_list[i] for i in fail_idx))
            reject = decide_enrich(f, T, t_star)
            p_ref = reject_count_pps(wlist, k_prev, st.cap[ds], n, max(f, 3) if f >= 3 else 99)
            # diagnostics: also store count p for f
            p_count = reject_count_pps(wlist, k_prev, st.cap[ds], n, f) if f > 0 else {"p_value": 1.0, "reject": False}
        elif score_kind == "inv_w" and n > 0:
            sc_list = scores_inv_w(wlist)
            T = float(sum(sc_list[i] for i in fail_idx))
            reject = decide_enrich(f, T, t_star)
            p_count = reject_count_pps(wlist, k_prev, st.cap[ds], n, f) if f > 0 else {"p_value": 1.0, "reject": False}
        else:
            T = 0.0
            p_count = reject_count_pps(wlist, k_prev, st.cap[ds], n, f) if n > 0 else {"p_value": 1.0, "reject": False}
            reject = bool(p_count.get("reject"))

        sc["conservative_decision"] = cons
        sc["diagnostics"].update({
            "r15b_pre_revealed": info["pre_revealed"], "r15b_k_prev": k_prev,
            "r15b_frame": frame, "r15b_M": len(frame), "r15b_sample": samp,
            "r15b_n": n, "r15b_f": f, "r15b_T": T, "r15b_t_star": t_star,
            "r15b_c": C, "r15b_gamma": gamma, "r15b_mode": info["mode"],
            "r15b_score_kind": score_kind, "r15b_stat_reject": reject,
            "r15b_count_p_value": p_count.get("p_value"), "r15b_alpha": 0.05,
            "cap": st.cap[ds],
        })
        if cons == "证据不足" and reject:
            sc["decision"] = "超限"
    return out
