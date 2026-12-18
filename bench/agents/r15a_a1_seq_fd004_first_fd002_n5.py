#!/usr/bin/env python3
"""Round 15A / A1 (preregistered in analysis_round15a_twosided_seq/预登记_15a.md).

Reverse sequential: FD004 first Q4-PPS n_max=4 nested early-stop; leftover to FD002.
FD002 n>=5 uses Q4 weights with reject f>=4 (public: even SRS cannot control f>=3 at n=5);
n=4 uses Q4 f>=3; n=3 uses f==3.

Only uses agent_input (public) and values returned by session.reveal().
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r9_common import prob_full_lookup, seq_pps_draw
from agents.r15a_common import C, G_Q4, reject_count_pps, size_q4, size_trunc


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    pf = prob_full_lookup(agent_input)
    trace = []
    anchors = anchor_phase(st, session, trace)

    targets = [s for s in [("FD004", "drop_s11"), ("FD002", "drop_s11")]
               if s in st.lost and st.decision(s) == "证据不足" and st.unreviewed_candidates([s])]
    order = [s for s in [("FD004", "drop_s11"), ("FD002", "drop_s11")] if s in targets]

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

        if ds == "FD004":
            n_max = min(4, rem_budget, len(cands))
            w = {u: size_q4(pf[(ds, u)], ds) for u in cands}
            take = seq_pps_draw(f"{seed}|r15a|a1|pps|FD004|drop_s11", cands, w, n_max)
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
                trace.append({"dataset": ds, "unit": u, "rule": f"a1_q4_pps:{ds}/drop_s11", "y": y, "m": m, "f": f})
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
                "fmin": 3,
            }
            meta["phase"].append({"dataset": ds, "n": len(drawn), "stop": stop_reason})
            meta["allocation"][f"{ds}/drop_s11"] = len(drawn)
        else:
            n_plan = min(rem_budget, len(cands))
            if n_plan >= 6:
                gamma = G_Q4["FD002"]
                n_take = 6
                seed_str = f"{seed}|r15a|a1|pps_n5|FD002|drop_s11"
                mode = "q4_n6_f4"
                fmin = 4
            elif n_plan >= 5:
                gamma = G_Q4["FD002"]
                n_take = 5
                seed_str = f"{seed}|r15a|a1|pps_n5|FD002|drop_s11"
                mode = "q4_n5_f4"
                fmin = 4
            elif n_plan == 4:
                gamma = G_Q4["FD002"]
                n_take = 4
                seed_str = f"{seed}|r15a|a1|pps_q4|FD002|drop_s11"
                mode = "q4_n4_f3"
                fmin = 3
            elif n_plan == 3:
                gamma = G_Q4["FD002"]
                n_take = 3
                seed_str = f"{seed}|r15a|a1|pps_q4|FD002|drop_s11"
                mode = "q4_n3_f3"
                fmin = 3
            else:
                gamma = G_Q4["FD002"]
                n_take = n_plan
                seed_str = f"{seed}|r15a|a1|pps_q4|FD002|drop_s11"
                mode = f"q4_n{n_plan}"
                fmin = 99  # cannot reject
            w = {u: size_trunc(pf[(ds, u)], gamma) for u in cands}
            take = seq_pps_draw(seed_str, cands, w, n_take)
            drawn = []
            for u in take:
                if len(st.order) >= st.B or not st.review(session, ds, u):
                    break
                y = st.known[(ds, u)]
                drawn.append(u)
                trace.append({"dataset": ds, "unit": u, "rule": f"a1_{mode}:{ds}/drop_s11", "y": y})
            samples[s] = {
                "pre_revealed": pre, "frame": cands, "sample": drawn,
                "gamma": gamma, "mode": mode, "fmin": fmin,
            }
            meta["phase"].append({"dataset": ds, "n": len(drawn), "mode": mode, "gamma": gamma})
            meta["allocation"][f"{ds}/drop_s11"] = len(drawn)

    out = st.build_output(
        "r15a_a1_seq_fd004_first_fd002_n5",
        "R15A A1 (guaranteed): V1 anchors; FD004 first Q4-PPS n_max=4 nested early-stop; "
        "FD002 gets leftover — n>=5 Q4 reject f>=4 (f>=3 impossible under alpha), else Q4 n=4 f>=3; "
        "exact design-based test may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。",
         "预登记 analysis_round15a_twosided_seq/预登记_15a.md"],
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
        t = reject_count_pps(wlist, k_prev, st.cap[ds], n, f) if n > 0 else {"p_value": 1.0, "reject": False}
        # Enforce preregistered fmin floor (pps_exact_test uses p<=alpha on count; for n5 f=3 may spuriously look at p)
        # Our guarantee uses fixed reject regions: reject only if f >= fmin AND exact p<=alpha
        fmin = info.get("fmin", 3)
        reject = bool(t.get("reject")) and f >= fmin
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({
            "r15a_pre_revealed": info["pre_revealed"], "r15a_k_prev": k_prev,
            "r15a_frame": frame, "r15a_M": len(frame), "r15a_sample": samp,
            "r15a_n": n, "r15a_f": f, "r15a_c": C, "r15a_gamma": gamma,
            "r15a_mode": info["mode"], "r15a_fmin": fmin,
            "r15a_p_value": t["p_value"], "r15a_alpha": 0.05, "cap": st.cap[ds],
        })
        if cons == "证据不足" and reject:
            sc["decision"] = "超限"
    return out
