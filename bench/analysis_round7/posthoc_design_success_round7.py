#!/usr/bin/env python3
"""Round-7 POST-HOC audit (run after the round-7 strategies were run on the locked bench).
Reads labels/heldout_outcomes.csv (only acceptable after the fact; strategies never read it).

1. Exact enumeration of the preregistered stratified designs S1, S2 over all stratified sampling outcomes,
   using the hidden outcomes, to get the design-based distribution of the correct-definite count.
   Reported SEPARATELY from the locked-seed score; no seed is selected.
2. Seed sensitivity: agent_input['random_seed'] replaced by 0..1999 (locked config file unchanged).
3. Size check: maximum type-I error of the stratified exact test over H0 compositions (no labels needed).
"""
from __future__ import annotations
import importlib, itertools, json, os, sys
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score
from agents.r7_common import stratified_exact_test, strata_of
from agents.audit_common import BoundState

N_SEEDS = 2000


def agent_input(cfg, seed=None):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"] if seed is None else seed,
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}


def main():
    cfg = load_locked_config()
    ai = agent_input(cfg)
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    st0 = BoundState(ai)
    cap = dict(st0.cap)
    res = {"note": "事后审计；读取 labels/ 只为枚举设计下的结果与评分。策略运行时没有读取。设计下成功率与锁定种子分数分开报告。"}

    # truth per scenario
    locked_scores = {}
    for name in ["agents.r7_s1_anchor_stratified", "agents.r7_s2_stratified_anchor_in_sample", "agents.r7_c1_split_check_ppi"]:
        mod = importlib.import_module(name)
        s = make_session(cfg); out = mod.run(agent_input(cfg), s); sc = score(out, s.reveals_used, cfg)
        locked_scores[name] = sc
    truth = {(p["dataset"], p["scenario_id"]): p["truth"] for p in locked_scores["agents.r7_s1_anchor_stratified"]["per_scenario"]}
    n_true_over = sum(1 for v in truth.values() if v == "超限")
    res["n_true_over_scenarios"] = n_true_over
    res["true_over_scenarios"] = [f"{a}/{b}" for (a, b), v in truth.items() if v == "超限"]

    # ---------- S1 exact enumeration ----------
    def strat_outcomes(ds, A_rem, B_rem, nA, nB, k_fix):
        cnt = Counter(); rej = 0; tot = 0
        for SA in itertools.combinations(A_rem, nA):
            for SB in itertools.combinations(B_rem, nB):
                fA = sum(Y[(ds, u)] for u in SA); fB = sum(Y[(ds, u)] for u in SB)
                t = stratified_exact_test([(len(A_rem), nA), (len(B_rem), nB)], [fA, fB], cap[ds], k_fix)
                tot += 1; rej += bool(t["reject"])
        return rej, tot

    s1 = {}
    probs = {}
    for ds, anchor in [("FD002", 62), ("FD004", 67)]:
        A, B = strata_of(st0, ds)
        A_rem = [u for u in A if u != anchor]
        k_fix = Y[(ds, anchor)]
        rej, tot = strat_outcomes(ds, A_rem, B, 1, 3, k_fix)
        s1[ds] = {"anchor": anchor, "anchor_outcome_posthoc": k_fix, "A_rem": A_rem, "reject": rej, "total": tot, "P_reject": rej / tot,
                  "K_drop_s11_posthoc": sum(Y[(ds, u)] for u in st0.lost[(ds, "drop_s11")])}
    p2, p4 = s1["FD002"]["P_reject"], s1["FD004"]["P_reject"]
    s1["distribution_correct"] = {"18": p2 * p4, "17": p2 * (1 - p4) + (1 - p2) * p4, "16": (1 - p2) * (1 - p4)}
    s1["assumption"] = "两个锚点返回 0，两个 drop_s20 及其他非 drop_s11 场景保守判定正确（与锁定运行一致，事后）"
    res["S1_exact"] = s1

    # ---------- S2 exact enumeration ----------
    s2 = {"per_dataset": {}}
    dist = Counter()
    per = {}
    for ds in ["FD002", "FD004"]:
        A, B = strata_of(st0, ds)
        s20 = st0.lost[(ds, "drop_s20")]
        outs = Counter()
        rows = []
        for SA in itertools.combinations(A, 1):
            for SB in itertools.combinations(B, 4):
                reviewed = list(SA) + list(SB)
                fA = sum(Y[(ds, u)] for u in SA); fB = sum(Y[(ds, u)] for u in SB)
                t = stratified_exact_test([(len(A), 1), (len(B), 4)], [fA, fB], cap[ds], 0)
                # drop_s11 decision
                k11 = sum(Y[(ds, u)] for u in reviewed if u in st0.lost[(ds, "drop_s11")])
                if k11 > cap[ds]:
                    d11 = "超限"
                else:
                    d11 = "超限" if t["reject"] else "证据不足"
                # drop_s20 conservative
                k20 = sum(Y[(ds, u)] for u in reviewed if u in s20)
                u20 = len([u for u in s20 if u not in reviewed])
                d20 = "超限" if k20 > cap[ds] else ("未超限" if k20 + u20 <= cap[ds] else "证据不足")
                c = 0; dang = 0; fo = 0
                for sid, d in [("drop_s11", d11), ("drop_s20", d20)]:
                    tr = truth[(ds, sid)]
                    if d in ("超限", "未超限") and d == tr: c += 1
                    if tr == "超限" and d == "未超限": dang += 1
                    if tr == "未超限" and d == "超限": fo += 1
                # all other scenarios in ds are conservative without review
                outs[(c, dang, fo, d11, d20)] += 1
        tot = sum(outs.values())
        per[ds] = outs
        s2["per_dataset"][ds] = {"total_designs": tot,
                                 "outcomes": {f"correct_in_pair={k[0]},dangerous={k[1]},false_over={k[2]},s11={k[3]},s20={k[4]}": v for k, v in sorted(outs.items())},
                                 "P_s11_decided_correctly": sum(v for k, v in outs.items() if k[3] == truth[(ds, "drop_s11")]) / tot,
                                 "P_s20_decided_correctly": sum(v for k, v in outs.items() if k[4] == truth[(ds, "drop_s20")]) / tot}
    # other scenarios: count how many are correct without any review
    base_other = 0
    for (ds, sid), tr in truth.items():
        if sid in ("drop_s11", "drop_s20"):
            continue
        lost = st0.lost[(ds, sid)]
        d = "未超限" if len(lost) <= cap[ds] else "证据不足"
        base_other += int(d == tr)
    s2["other_scenarios_correct_without_review"] = base_other
    total_dist = Counter(); dang_any = 0; fo_any = 0; tot_all = 0
    for k2, v2 in per["FD002"].items():
        for k4, v4 in per["FD004"].items():
            c = base_other + k2[0] + k4[0]
            total_dist[c] += v2 * v4; tot_all += v2 * v4
            if k2[1] + k4[1] > 0: dang_any += v2 * v4
            if k2[2] + k4[2] > 0: fo_any += v2 * v4
    s2["distribution_correct"] = {str(k): v / tot_all for k, v in sorted(total_dist.items())}
    s2["P_dangerous_gt0"] = dang_any / tot_all
    s2["P_false_over_gt0"] = fo_any / tot_all
    s2["total_design_outcomes"] = tot_all
    res["S2_exact"] = s2

    # ---------- seed sensitivity ----------
    sens = {}
    for name in ["agents.r7_s1_anchor_stratified", "agents.r7_s2_stratified_anchor_in_sample", "agents.r7_c1_split_check_ppi", "agents.r5_v1_anchor_srs_split"]:
        mod = importlib.import_module(name)
        cnt = Counter()
        for seed in range(N_SEEDS):
            s = make_session(cfg); out = mod.run(agent_input(cfg, seed), s); sc = score(out, s.reveals_used, cfg)
            p = sc["primary"]
            cnt[(p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], sc["secondary"]["n_false_over_alarm"])] += 1
        lp = locked_scores.get(name)
        sens[name] = {"distribution_over_seeds": {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(cnt.items())},
                      "share_correct_18": sum(v for k, v in cnt.items() if k[0] == 18) / N_SEEDS,
                      "share_dangerous_gt0": sum(v for k, v in cnt.items() if k[1] > 0) / N_SEEDS,
                      "share_false_over_gt0": sum(v for k, v in cnt.items() if k[3] > 0) / N_SEEDS,
                      "mean_correct": sum(k[0] * v for k, v in cnt.items()) / N_SEEDS}
        if lp is not None:
            p = lp["primary"]
            sens[name]["locked_seed_metrics"] = [p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], lp["secondary"]["n_false_over_alarm"]]
    res["seed_sensitivity"] = {"n_seeds": N_SEEDS, "versions": sens}

    # ---------- size check of the stratified test (no labels) ----------
    size = {}
    for label, (MA, MB, nA, nB, c, kf) in {"S1 FD002": (4, 16, 1, 3, 5, 0), "S1 FD004": (4, 15, 1, 3, 4, 0),
                                          "S2 FD002": (5, 16, 1, 4, 5, 0), "S2 FD004": (5, 15, 1, 4, 4, 0)}.items():
        rej = [(a, b) for a in range(nA + 1) for b in range(nB + 1)
               if stratified_exact_test([(MA, nA), (MB, nB)], [a, b], c, kf)["reject"]]
        mx = 0.0; argm = None
        for KA in range(MA + 1):
            for KB in range(MB + 1):
                if KA + KB > c - kf: continue
                pr = 0.0
                for a, b in rej:
                    pa = comb(KA, a) * comb(MA - KA, nA - a) / comb(MA, nA) if 0 <= nA - a <= MA - KA and a <= KA else 0
                    pb = comb(KB, b) * comb(MB - KB, nB - b) / comb(MB, nB) if 0 <= nB - b <= MB - KB and b <= KB else 0
                    pr += pa * pb
                if pr > mx: mx, argm = pr, (KA, KB)
        size[label] = {"rejection_region": rej, "max_type1_over_H0": mx, "argmax_KA_KB": argm}
    res["size_check"] = size
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
