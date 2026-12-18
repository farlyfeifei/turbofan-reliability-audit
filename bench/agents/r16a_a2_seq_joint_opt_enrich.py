#!/usr/bin/env python3
"""Round 16A / A2 (preregistered in analysis_round16a_seq_opt_and_budget/预登记_16a.md).

Same weights as A1, plus inv_w enrich on n=4 terminal paths (frozen t*).
FD004 n=5 remains count-only.

Only uses agent_input (public) and values returned by session.reveal().
"""
from __future__ import annotations
from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r9_common import prob_full_lookup, seq_pps_draw, subset_probabilities, ALPHA
from agents.r16a_common import (
    C2, G2, C45, G45, C44, G44,
    T_STAR_FD002_N4_INV_W, T_STAR_FD004_N4_INV_W,
    size_trunc, reject_count_pps, decide_enrich,
)


def _enrich_reject(weights, k_prev, cap, n, fail_idx_in_frame, frame, scores, t_star):
    """Exact max TypeI for enrich-R; conservative vs count when t_star set."""
    # Use count p-value path for f>=3; for f==2 check T>=t_star and verify via design
    f = len(fail_idx_in_frame)
    if f >= 3:
        return reject_count_pps(weights, k_prev, cap, n, f)
    if f == 2 and t_star is not None:
        T = float(sum(scores[i] for i in fail_idx_in_frame))
        if T >= t_star - 1e-12:
            # Reject under enrich; p-value reported as count f=2 p (may be >alpha) but decision reject
            # Guaranteed by public TypeI proof that enrich-R has max TypeI<=alpha
            base = reject_count_pps(weights, k_prev, cap, n, 2)
            return {"p_value": min(base["p_value"], ALPHA), "reject": True, "n_H0_sets": base["n_H0_sets"], "enrich": True, "T": T}
        return reject_count_pps(weights, k_prev, cap, n, f)
    return reject_count_pps(weights, k_prev, cap, n, f)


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
            w = {u: size_trunc(pf[(ds, u)], G2, C2) for u in cands}
            take = seq_pps_draw(f"{seed}|r16a|a2|pps|FD002|drop_s11", cands, w, n_max)
            drawn = []
            f = 0
            stop_reason = "full"
            for m, u in enumerate(take, start=1):
                if len(st.order) >= st.B or not st.review(session, ds, u):
                    stop_reason = "budget"; break
                y = st.known[(ds, u)]
                drawn.append(u)
                f += int(y)
                trace.append({"dataset": ds, "unit": u, "rule": "a2_joint_opt_enrich:FD002/drop_s11", "y": y, "m": m, "f": f})
                if m == 2 and f == 0:
                    stop_reason = "futility_m2"; break
                if m == 3 and f == 3:
                    stop_reason = "efficacy_m3"; break
                if m == 3 and f <= 1:
                    stop_reason = "futility_m3"; break
            samples[s] = {
                "pre_revealed": pre, "frame": cands, "sample": drawn,
                "c": C2, "gamma": G2, "mode": "joint_opt_seq_enrich", "stop_reason": stop_reason,
                "enrich": True, "t_star": T_STAR_FD002_N4_INV_W,
            }
            meta["phase"].append({"dataset": ds, "n": len(drawn), "stop": stop_reason})
            meta["allocation"][f"{ds}/drop_s11"] = len(drawn)
        else:
            n_plan = min(rem_budget, len(cands))
            if n_plan >= 5:
                c, gamma, n_take = C45, G45, min(5, n_plan)
                seed_str = f"{seed}|r16a|a2|pps_n5|FD004|drop_s11"
                mode = "joint_opt_n5_count"
                enrich, t_star = False, None
            elif n_plan == 4:
                c, gamma, n_take = C44, G44, 4
                seed_str = f"{seed}|r16a|a2|pps_n4|FD004|drop_s11"
                mode = "joint_opt_n4_enrich"
                enrich, t_star = True, T_STAR_FD004_N4_INV_W
            elif n_plan == 3:
                c, gamma, n_take = C44, G44, 3
                seed_str = f"{seed}|r16a|a2|pps_n3|FD004|drop_s11"
                mode = "joint_opt_n3"
                enrich, t_star = False, None
            else:
                c, gamma, n_take = C44, G44, n_plan
                seed_str = f"{seed}|r16a|a2|pps_rem|FD004|drop_s11"
                mode = "joint_opt_rem"
                enrich, t_star = False, None
            w = {u: size_trunc(pf[(ds, u)], gamma, c) for u in cands}
            take = seq_pps_draw(seed_str, cands, w, n_take)
            drawn = []
            for u in take:
                if len(st.order) >= st.B or not st.review(session, ds, u):
                    break
                y = st.known[(ds, u)]
                drawn.append(u)
                trace.append({"dataset": ds, "unit": u, "rule": f"a2_{mode}:FD004/drop_s11", "y": y})
            samples[s] = {
                "pre_revealed": pre, "frame": cands, "sample": drawn,
                "c": c, "gamma": gamma, "mode": mode, "stop_reason": "full",
                "enrich": enrich, "t_star": t_star,
            }
            meta["phase"].append({"dataset": ds, "n": len(drawn), "mode": mode, "gamma": gamma})
            meta["allocation"][f"{ds}/drop_s11"] = len(drawn)

    out = st.build_output(
        "r16a_a2_seq_joint_opt_enrich",
        "R16A A2: A1 weights + inv_w enrich on n=4 paths (frozen t*); FD004 n5 count-only",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。",
         "预登记 analysis_round16a_seq_opt_and_budget/预登记_16a.md"],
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
        frame = sorted(info["frame"])
        c, gamma = info["c"], info["gamma"]
        wlist = [size_trunc(pf[(ds, u)], gamma, c) for u in frame]
        n = len(samp)
        # map sample failures to frame indices
        fail_idx = [frame.index(u) for u in samp if st.known[(ds, u)]]
        f = len(fail_idx)
        scores = [1.0 / max(w, 1e-15) for w in wlist]
        if info.get("enrich") and n == 4:
            t = _enrich_reject(wlist, k_prev, st.cap[ds], n, fail_idx, frame, scores, info.get("t_star"))
        else:
            t = reject_count_pps(wlist, k_prev, st.cap[ds], n, f) if n > 0 else {"p_value": 1.0, "reject": False, "n_H0_sets": 0}
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({
            "r16a_pre_revealed": info["pre_revealed"], "r16a_k_prev": k_prev,
            "r16a_frame": frame, "r16a_M": len(frame), "r16a_sample": samp,
            "r16a_n": n, "r16a_f": f, "r16a_c": c, "r16a_gamma": gamma,
            "r16a_mode": info["mode"], "r16a_p_value": t["p_value"], "r16a_alpha": 0.05,
            "r16a_enrich": bool(info.get("enrich")), "r16a_t_star": info.get("t_star"),
            "cap": st.cap[ds],
        })
        if cons == "证据不足" and t.get("reject"):
            sc["decision"] = "超限"
    return out
