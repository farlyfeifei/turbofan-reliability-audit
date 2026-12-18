#!/usr/bin/env python3
"""Round 14B / S2 (preregistered in analysis_round14b_adaptive_exact/预登记_14b.md).

Two-stage: each undecided drop_s11 gets 3 Q4-PPS draws first; remaining budget transferred
to still-undecided scenes continuing the same without-replacement PPS sequence; exact test
at each scene's final n with Q4 size (n=5 rejects only f>=4 under Q4).

Only uses agent_input (public) and values returned by session.reveal().
"""
from __future__ import annotations

from agents.audit_common import BoundState
from agents.r5_common import anchor_phase
from agents.r9_common import prob_full_lookup, seq_pps_draw
from agents.r14b_common import C, G_Q4, reject_count_pps, size_q4


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    seed = int(agent_input["random_seed"])
    pf = prob_full_lookup(agent_input)
    trace = []
    anchors = anchor_phase(st, session, trace)

    order = [s for s in [("FD002", "drop_s11"), ("FD004", "drop_s11")]
             if s in st.lost and st.decision(s) == "证据不足" and st.unreviewed_candidates([s])]

    # Prepare full PPS orders (long) per target; consume across stages
    plans = {}
    for s in order:
        ds = s[0]
        pre = [u for u in st.lost[s] if (ds, u) in st.known]
        cands = [u for u in st.lost[s] if (ds, u) not in st.known]
        w = {u: size_q4(pf[(ds, u)], ds) for u in cands}
        full = seq_pps_draw(f"{seed}|r14b|s2|pps|{ds}|drop_s11", cands, w, len(cands))
        plans[s] = {"pre": pre, "frame": cands, "queue": full, "drawn": [], "cursor": 0, "gamma": G_Q4[ds]}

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
            trace.append({"dataset": ds, "unit": u, "rule": f"s2_q4_pps:{ds}/drop_s11", "y": st.known[(ds, u)],
                          "stage_n": len(info["drawn"])})
        return got

    # Stage 1: up to 3 each
    for s in order:
        if st.decision(s) != "证据不足":
            continue
        need = 3 - len(plans[s]["drawn"])
        if need > 0:
            draw_from(s, need)

    # Stage 2: transfer remaining to still-undecided in order FD002 then FD004, one scene at a time until budget ends
    # Give all remaining to first undecided, then next — actually continue round-robin one-at-a-time for fairness
    # Prereg: 按仍证据不足的顺序（先 FD002 后 FD004）继续追加 — dump remaining into each in order
    for s in order:
        if len(st.order) >= st.B:
            break
        # After stage1 statistical possibility: we only know conservative so far; statistical applied at end.
        # Continue drawing while budget remains for this scene (fill up to useful max 5 under Q4)
        while len(st.order) < st.B and len(plans[s]["drawn"]) < 5 and plans[s]["cursor"] < len(plans[s]["queue"]):
            # Only continue if still conservatively undecided OR could use stat test (always undecided until we have rejects via stats at end)
            # Prereg: 仍证据不足 — use conservative decision
            if st.decision(s) != "证据不足":
                break
            got = draw_from(s, 1)
            if not got:
                break

    samples = {s: {"pre_revealed": plans[s]["pre"], "frame": plans[s]["frame"], "sample": plans[s]["drawn"],
                   "gamma": plans[s]["gamma"]} for s in plans}

    out = st.build_output(
        "r14b_s2_twostage_equal_then_transfer",
        "R14B S2 (guaranteed): V1 anchors; stage1 each drop_s11 gets up to 3 Q4-PPS; "
        "stage2 remaining budget continues same PPS sequence on still-undecided (FD002 then FD004); "
        "exact design-based count test at final n (Q4 size) may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "统计判定只允许 证据不足->超限；未超限仍需保守上界证明。",
         "预登记 analysis_round14b_adaptive_exact/预登记_14b.md"],
        {"selection_trace": trace, "anchors": anchors,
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
        wlist = [size_q4(pf[(ds, u)], ds) for u in frame]
        n = len(samp)
        t = reject_count_pps(wlist, k_prev, st.cap[ds], n, f) if n > 0 else {"p_value": 1.0, "reject": False}
        sc["conservative_decision"] = cons
        sc["diagnostics"].update({
            "r14b_pre_revealed": info["pre_revealed"], "r14b_k_prev": k_prev,
            "r14b_frame": frame, "r14b_M": len(frame), "r14b_sample": samp,
            "r14b_n": n, "r14b_f": f, "r14b_c": C, "r14b_gamma": info["gamma"],
            "r14b_p_value": t["p_value"], "r14b_alpha": 0.05, "cap": st.cap[ds],
        })
        if cons == "证据不足" and t.get("reject"):
            sc["decision"] = "超限"
    return out
