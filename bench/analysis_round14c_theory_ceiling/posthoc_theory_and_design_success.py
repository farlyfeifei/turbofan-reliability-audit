#!/usr/bin/env python3
"""14C posthoc design success + theory ceiling (labels OK; not for selection)."""
from __future__ import annotations
import json, time
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
import sys, os
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from agents.audit_common import BoundState
from agents.r9_common import subset_probabilities, pps_exact_test
from agents.r5_common import exact_test
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score
import pandas as pd, importlib

ALPHA = 0.05
Q4_G = {"FD002": 1.35, "FD004": 2.30}

def agent_input(cfg, seed=None):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"] if seed is None else seed,
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}

def hyper_ge(M, K, n, f):
    if f > min(n, K) or n-f > M-K or f < 0:
        return 0.0
    return comb(K, f) * comb(M-K, n-f) / comb(M, n)

def hyper_tail(M, K, n, fstar):
    return sum(hyper_ge(M, K, n, x) for x in range(fstar, min(n, K) + 1))

def main():
    t0 = time.time()
    cfg = load_locked_config(); ai = agent_input(cfg)
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon)
         for r in pd.read_csv(ROOT/"labels/heldout_outcomes.csv").itertuples()}
    pf, pm = {}, {}
    for r in ai["alarm_diff"].itertuples():
        pf[(str(r.dataset), int(r.unit))] = float(r.prob_full)
        pm[(str(r.dataset), int(r.unit))] = float(r.prob_missing)

    mods = {
        "M1": "agents.r14c_m1_mix_pm_trunc",
        "M2": "agents.r14c_m2_mix_pm_trunc_mild",
        "Q4": "agents.r12_q4_anchor_pps_truncated_size",
    }
    locked = {}
    for k, m in mods.items():
        session = make_session(cfg)
        out = importlib.import_module(m).run(agent_input(cfg), session)
        locked[k] = score(out, session.reveals_used, cfg)["primary"]
    # frames from M1
    out = importlib.import_module(mods["M1"]).run(agent_input(cfg), make_session(cfg))
    frames = {}
    for sc in out["scenarios"]:
        if sc["scenario_id"] != "drop_s11":
            continue
        ds = sc["dataset"]; d = sc["diagnostics"]
        frames[ds] = {"frame": list(d["r14c_frame"]), "n": int(d["r14c_n"]), "k_prev": int(d["r14c_k_prev"]),
                      "cap": int(d["cap"]), "M": int(d["r14c_M"]),
                      "K": sum(Y[(ds, u)] for u in d["r14c_frame"])}

    def w_for(kind, ds, frame):
        if kind == "Q4":
            return [min(pf[(ds,u)], 0.8)**Q4_G[ds] for u in frame]
        a = 0.1 if kind == "M1" else 0.05
        c = 0.55 if ds == "FD002" else 0.7
        return [min((1-a)*pf[(ds,u)] + a*pm[(ds,u)], c)**3.15 for u in frame]

    exact = {}
    for kind in ["M1", "M2", "Q4"]:
        per = {}
        for ds, info in frames.items():
            frame, n, k_prev, cap = info["frame"], info["n"], info["k_prev"], info["cap"]
            w = w_for(kind, ds, frame)
            rej = [f for f in range(n+1) if pps_exact_test(w, k_prev, cap, n, f)["reject"]]
            probs = subset_probabilities(w, n)
            fail = {u for u in frame if Y[(ds,u)]==1}
            pr = 0.0
            for mask, p in probs.items():
                f = sum(1 for i,u in enumerate(frame) if ((mask>>i)&1) and u in fail)
                if f in rej:
                    pr += p
            per[ds] = {"rej": rej, "P_reject": pr, "K": info["K"], "M": info["M"], "n": n}
        exact[kind] = {"per": per, "P18": per["FD002"]["P_reject"] * per["FD004"]["P_reject"]}
        print(kind, exact[kind]["P18"], {d: per[d]["P_reject"] for d in per}, flush=True)

    theory = {"label": "事后审计理论上界（真实结局），不用于选策略"}
    for ds, info in frames.items():
        M,K,n,c = info["M"], info["K"], info["n"], info["cap"]
        srs_rej = [f for f in range(n+1) if exact_test(M, 0, c, n, f)["reject"]]
        srs_power = sum(hyper_ge(M,K,n,f) for f in srs_rej)
        f2 = hyper_tail(M, c, n, 2); f3 = hyper_tail(M, c, n, 3)
        # oracle uniform on failure n-subsets
        oracle_size = hyper_tail(K, min(c,K), n, 3) if K >= n else None
        theory[ds] = {"M":M,"K":K,"n":n,"cap":c,"srs_rej":srs_rej,"srs_power":srs_power,
                      "H0_avg_tail_fstar2":f2,"fstar2_impossible_all_designs": f2>ALPHA,
                      "H0_avg_tail_fstar3":f3,
                      "oracle_all_failure_subsets_size_at_f3": oracle_size,
                      "oracle_all_failure_subsets_illegal": oracle_size is not None and oracle_size > ALPHA}
    # SRS curves vs n
    curves = {}
    for ds, info in frames.items():
        M,K,c = info["M"], info["K"], info["cap"]
        curves[ds] = {}
        for n in range(0,9):
            if n==0: curves[ds][n]=0.0; continue
            rej=[f for f in range(n+1) if exact_test(M,0,c,n,f)["reject"]]
            curves[ds][n]=sum(hyper_ge(M,K,n,f) for f in rej)
    best=(0.0,None)
    for n2 in range(9):
        n4=8-n2; val=curves["FD002"][n2]*curves["FD004"][n4]
        if val>best[0]: best=(val,(n2,n4))
    theory["srs_curves"]=curves
    theory["best_fixed_split_srs"]={"split":best[1],"P18":best[0],"reaches_90": best[0]>=0.90}
    theory["joint_srs_n4_4"]=theory["FD002"]["srs_power"]*theory["FD004"]["srs_power"]
    theory["P18_Q4"]=exact["Q4"]["P18"]
    theory["P18_M1"]=exact["M1"]["P18"]
    theory["P18_M2"]=exact["M2"]["P18"]
    theory["Q4_round12_reference"]=0.7722596995367821
    # Optimistic PPS upper: P(F>=3) if always sample as many failures as possible — still need size-legal design.
    # Max legal power <= max_{designs with size<=alpha} P_F(reject). Report that illegal oracle size>alpha blocks power=1.
    theory["ninety_percent_verdict"] = {
        "single_stage_fixed_split_SRS_max_P18": best[0],
        "single_stage_SRS_reaches_90": best[0] >= 0.90,
        "current_best_guaranteed_PPS_P18_approx": exact["M1"]["P18"],
        "bottleneck": (
            "n=4 时任意设计都无法在 f*=2 控型 I；拒绝至少要 f>=3。"
            "真实 K 下 SRS 联合最优固定分割仍远低于 0.90；"
            "把质量全放在真失败子集上的 oracle 设计在 f*=3 上 size>α，不合法。"
            "因此在严格 design-based α≤0.05、未超限须保守证明、B_rem=8 的单阶段保证设计下，90% 不可达。"
            "序贯自适应名额可能抬升联合成功率，但两边都需约 3 次失败命中才能过检，信息量仍紧，"
            "若不引入无严格保证的模型辅助假设，也不期望单靠序贯就稳定跨过 90%。"
        ),
    }

    res = {"note": "事后审计；不用于选策略。", "locked_primary": locked, "frames_truth": frames,
           "exact_design_success": exact, "theory_ceiling_posthoc": theory, "seconds": time.time()-t0}
    (OUT/"posthoc_theory_and_design_success.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print("WROTE", OUT/"posthoc_theory_and_design_success.json", "seconds", res["seconds"])

if __name__ == "__main__":
    main()
