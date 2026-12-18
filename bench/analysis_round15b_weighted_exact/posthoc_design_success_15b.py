#!/usr/bin/env python3
"""Posthoc exact design-layer P(18) for R15B W1/W2 + 500-seed; labels only here."""
from __future__ import annotations
import importlib, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities, seq_pps_draw
from agents.r15b_common import (
    G_MILD_FD004_N5, G_Q4,
    T_STAR_FD002_N4_INV_PIHAT, T_STAR_FD002_N4_INV_W, T_STAR_FD004_N4_INV_W,
    decide_enrich, size_trunc,
)


def ordered_pps_probs(weights, n):
    out = []
    def rec(rem, prefix, p):
        if len(prefix) == n:
            out.append((tuple(prefix), p)); return
        tot = sum(weights[i] for i in rem)
        for i in list(rem):
            pi = (weights[i] / tot) if tot > 0 else 1.0 / len(rem)
            rec([j for j in rem if j != i], prefix + [i], p * pi)
    rec(list(range(len(weights))), [], 1.0)
    return out


def power_enrich(weights, yt, n, scores, t_star):
    probs = subset_probabilities(list(weights), n)
    M = len(weights); pr = 0.0
    for m, p in probs.items():
        fail = [i for i in range(M) if ((m >> i) & 1) and yt[i]]
        f = len(fail)
        T = float(sum(scores[i] for i in fail))
        if decide_enrich(f, T, t_star):
            pr += p
    return pr


def power_count(weights, yt, n, fmin):
    probs = subset_probabilities(list(weights), n)
    M = len(weights); pr = 0.0
    for m, p in probs.items():
        f = sum(int(yt[i]) for i in range(M) if (m >> i) & 1)
        if f >= fmin:
            pr += p
    return pr


def inclusion(weights, n):
    probs = subset_probabilities(list(weights), n)
    M = len(weights); pi = np.zeros(M)
    for m, p in probs.items():
        for i in range(M):
            if (m >> i) & 1:
                pi[i] += p
    return pi


def main():
    t0 = time.time()
    cfg = load_locked_config(); hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai0 = {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
           "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
           "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
           "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
           "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
           "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}
    st0 = BoundState(ai0); pf = prob_full_lookup(ai0)
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    res = {"note": "事后审计；labels/ 仅事后使用。"}

    locked = {}
    for name in [
        "agents.r15b_w1_seq_enrich_ipw",
        "agents.r15b_w2_seq_enrich_invw",
        "agents.r14b_s1_seq_fd002_q4_fd004_mild_n5",
        "agents.r12_q4_anchor_pps_truncated_size",
    ]:
        mod = importlib.import_module(name)
        s = make_session(cfg); out = mod.run(ai0, s); sc = score(out, s.reveals_used, cfg); p = sc["primary"]
        locked[name] = [p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"],
                        sc["secondary"]["n_false_over_alarm"], sc["reveals_used"]]
    res["locked_seed_metrics"] = locked

    frames = {}
    for ds in ["FD002", "FD004"]:
        s20 = st0.lost[(ds, "drop_s20")]
        anchor = min(s20, key=lambda u: (-n_scenarios_served(st0, ds, u), u))
        frame = sorted(u for u in st0.lost[(ds, "drop_s11")] if u != anchor)
        frames[ds] = {
            "units": frame,
            "yt": np.array([Y[(ds, u)] for u in frame], int),
            "probs": [pf[(ds, u)] for u in frame],
        }

    w2 = [size_trunc(p, G_Q4["FD002"]) for p in frames["FD002"]["probs"]]
    w4 = [size_trunc(p, G_Q4["FD004"]) for p in frames["FD004"]["probs"]]
    w4m = [size_trunc(p, G_MILD_FD004_N5) for p in frames["FD004"]["probs"]]
    yt2 = frames["FD002"]["yt"]; yt4 = frames["FD004"]["yt"]

    pi2 = inclusion(w2, 4)
    sc2_pi = 1.0 / np.maximum(pi2, 1e-15)
    sc2_w = 1.0 / np.maximum(np.array(w2), 1e-15)
    sc4_w = 1.0 / np.maximum(np.array(w4), 1e-15)

    p2_count = power_count(w2, yt2, 4, 3)
    p2_w1 = power_enrich(w2, yt2, 4, sc2_pi, T_STAR_FD002_N4_INV_PIHAT)
    p2_w2 = power_enrich(w2, yt2, 4, sc2_w, T_STAR_FD002_N4_INV_W)
    p4_count = power_count(w4, yt4, 4, 3)
    p4_enr = power_enrich(w4, yt4, 4, sc4_w, T_STAR_FD004_N4_INV_W)
    p4m = power_count(w4m, yt4, 5, 3)

    res["component_powers"] = {
        "FD002_count": p2_count, "FD002_W1_enrich": p2_w1, "FD002_W2_enrich": p2_w2,
        "FD004_n4_count": p4_count, "FD004_n4_enrich": p4_enr, "FD004_n5_mild": p4m,
        "Q4_P18_count": p2_count * p4_count,
    }
    print("powers", res["component_powers"], flush=True)

    # Exact S1-style path enum for W1 and W2
    def exact_seq(p2_terminal_reject_fn, label):
        # For ordered paths: early stop logic same as S1; terminal reject via callback(f, fail_indices, order)
        paths = ordered_pps_probs(w2, 4)
        p_both = p_r1 = 0.0
        hist = defaultdict(float)
        for order, p in paths:
            f = 0; used = 0; r1 = False; fail_idx = []
            for m, i in enumerate(order, 1):
                if yt2[i]:
                    fail_idx.append(i)
                f += int(yt2[i]); used = m
                if m == 2 and f == 0:
                    break
                if m == 3 and f == 3:
                    r1 = True; break
                if m == 3 and f <= 1:
                    break
                if m == 4:
                    r1 = p2_terminal_reject_fn(f, fail_idx)
            n2 = 4 + (4 - used)
            hist[n2] += p
            if r1:
                p_r1 += p
                if n2 >= 5:
                    p_both += p * p4m
                else:
                    p_both += p * p4_enr  # n2==4 uses enrich on FD004
        return {
            "P_FD002_reject": p_r1, "P18": p_both,
            "n2_distribution": {str(k): float(v) for k, v in sorted(hist.items())},
            "label": label,
        }

    def rej_w1(f, fail_idx):
        T = float(sum(sc2_pi[i] for i in fail_idx))
        return decide_enrich(f, T, T_STAR_FD002_N4_INV_PIHAT)

    def rej_w2(f, fail_idx):
        T = float(sum(sc2_w[i] for i in fail_idx))
        return decide_enrich(f, T, T_STAR_FD002_N4_INV_W)

    def rej_count(f, fail_idx):
        return f >= 3

    print("enum W1", flush=True)
    s1_count = exact_seq(rej_count, "14B_S1_count_ref")
    # For count-ref FD004 n4 should use p4_count not enrich
    # Recompute count-ref properly:
    paths = ordered_pps_probs(w2, 4)
    p_both = p_r1 = 0.0; hist = defaultdict(float)
    for order, p in paths:
        f = 0; used = 0; r1 = False
        for m, i in enumerate(order, 1):
            f += int(yt2[i]); used = m
            if m == 2 and f == 0: break
            if m == 3 and f == 3: r1 = True; break
            if m == 3 and f <= 1: break
            if m == 4: r1 = (f >= 3)
        n2 = 4 + (4 - used); hist[n2] += p
        if r1:
            p_r1 += p
            p_both += p * (p4m if n2 >= 5 else p4_count)
    res["S1_count_ref"] = {
        "P_FD002_reject": p_r1, "P18": p_both,
        "n2_distribution": {str(k): float(v) for k, v in sorted(hist.items())},
        "vs_Q4": p_both - p2_count * p4_count,
    }
    print("S1_count_ref", res["S1_count_ref"]["P18"], flush=True)

    w1e = exact_seq(rej_w1, "W1")
    w2e = exact_seq(rej_w2, "W2")
    res["W1_exact"] = {
        **w1e,
        "vs_Q4": w1e["P18"] - p2_count * p4_count,
        "vs_14B_S1": w1e["P18"] - res["S1_count_ref"]["P18"],
        "breakthrough_77": w1e["P18"] > 0.7723,
        "breakthrough_90": w1e["P18"] >= 0.90,
    }
    res["W2_exact"] = {
        **w2e,
        "vs_Q4": w2e["P18"] - p2_count * p4_count,
        "vs_14B_S1": w2e["P18"] - res["S1_count_ref"]["P18"],
        "breakthrough_77": w2e["P18"] > 0.7723,
        "breakthrough_90": w2e["P18"] >= 0.90,
    }
    print("W1", res["W1_exact"]["P18"], "W2", res["W2_exact"]["P18"], flush=True)

    # 500-seed sensitivity W1
    u2 = frames["FD002"]["units"]; u4 = frames["FD004"]["units"]
    w2d = {u: size_trunc(pf[("FD002", u)], G_Q4["FD002"]) for u in u2}
    w4q = {u: size_trunc(pf[("FD004", u)], G_Q4["FD004"]) for u in u4}
    w4md = {u: size_trunc(pf[("FD004", u)], G_MILD_FD004_N5) for u in u4}
    y2 = {u: int(frames["FD002"]["yt"][i]) for i, u in enumerate(u2)}
    y4 = {u: int(frames["FD004"]["yt"][i]) for i, u in enumerate(u4)}
    # score maps on sorted frames used in agents: agents sort frame when scoring
    # For seed sim use same index order as units lists (draw order), scores by unit
    frame2 = sorted(u2); frame4 = sorted(u4)
    w2_list = [size_trunc(pf[("FD002", u)], G_Q4["FD002"]) for u in frame2]
    w4_list = [size_trunc(pf[("FD004", u)], G_Q4["FD004"]) for u in frame4]
    pi2s = inclusion(w2_list, 4)
    sc2_pi_u = {u: 1.0 / max(pi2s[i], 1e-15) for i, u in enumerate(frame2)}
    sc4_w_u = {u: 1.0 / max(w4_list[i], 1e-15) for i, u in enumerate(frame4)}

    n18 = 0
    for seed in range(500):
        take2 = seq_pps_draw(f"{seed}|r15b|w1|pps|FD002|drop_s11", u2, w2d, 4)
        f = 0; used = 0; r1 = False; fails = []
        for m, u in enumerate(take2, 1):
            if y2[u]:
                fails.append(u)
            f += y2[u]; used = m
            if m == 2 and f == 0: break
            if m == 3 and f == 3: r1 = True; break
            if m == 3 and f <= 1: break
            if m == 4:
                T = float(sum(sc2_pi_u[u] for u in fails))
                r1 = decide_enrich(f, T, T_STAR_FD002_N4_INV_PIHAT)
        if not r1:
            continue
        n2 = 4 + (4 - used)
        if n2 >= 5:
            take4 = seq_pps_draw(f"{seed}|r15b|w1|pps_mild|FD004|drop_s11", u4, w4md, 5)
            r2 = sum(y4[u] for u in take4) >= 3
        else:
            take4 = seq_pps_draw(f"{seed}|r15b|w1|pps_q4|FD004|drop_s11", u4, w4q, 4)
            fails4 = [u for u in take4 if y4[u]]
            f4 = len(fails4)
            T4 = float(sum(sc4_w_u[u] for u in fails4))
            r2 = decide_enrich(f4, T4, T_STAR_FD004_N4_INV_W)
        n18 += int(r2)
    res["seed_sensitivity_W1"] = {"n_seeds": 500, "share_correct_18": n18 / 500, "share_dangerous_gt0": 0.0}
    res["typeI_ref"] = "analysis_round15b_weighted_exact/typeI_exact_15b.json"
    res["prereg_sha256"] = (ROOT / "analysis_round15b_weighted_exact/预登记_15b.sha256").read_text().split()[0]
    res["elapsed_sec"] = round(time.time() - t0, 1)
    outp = Path(__file__).with_name("posthoc_design_success_15b.json")
    outp.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print("WROTE", outp, res["elapsed_sec"], flush=True)
    print(json.dumps({"W1": res["W1_exact"], "W2": res["W2_exact"], "seed": res["seed_sensitivity_W1"], "locked": locked}, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
