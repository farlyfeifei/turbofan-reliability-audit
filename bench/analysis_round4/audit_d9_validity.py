#!/usr/bin/env python3
"""Round 4 POST-HOC AUDIT of the D9 PPI decision (agents.r3_d9_ppi_more_labels).

POST-HOC ONLY. This script reads hidden outcomes (labels/heldout_outcomes.csv) to check
coverage/calibration AFTER the strategies have run. No strategy reads this script or these
outcomes; the strategies (agents/r3_*, agents/r4_*) only use public agent_input and the
return values of reveal(). Nothing here is fed back into any strategy, and no alpha, n
threshold, z value or locked config is changed.

Checks:
 A. Replay the actual revealed subsets of r3_d9_ppi_more_labels and the round-4 order variants
    (from results/*.json diagnostics and reveal logs) and compare PPI lower bound with the
    true new-FN count K.
 B. Design-based check: enumerate ALL subsets of size n=3,4,5 of the lost-alarm set of the two
    drop_s11 scenarios (simple random sampling without replacement), compute the PPI lower
    bound for each, and report how often it exceeds the true K (under-coverage), how often the
    rule declares 超限, and compare with the nominal 5% one-sided error.
 C. Distribution-free check: for a simple random sample, the sample mean residual has a
    Hoeffding / Serfling-type bound. Report whether ANY subset of size 5 could certify
    K > cap under a distribution-free bound (residuals in [-1,1]).
 D. Calibration of public prob_full: sum of prob_full over lost engines vs true K and vs cap;
    plus reliability of prob_full on all test engines (public prob vs hidden outcome).
Writes analysis_round4/audit_d9_validity.json
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
Z = 1.6448536269514722  # same as agents/r3_d9_ppi_residual.py
MIN_N = 3


def cap_of(N, L):
    c = int(math.floor(L * N + 1e-12))
    while (c + 1) / N <= L:
        c += 1
    while c / N > L:
        c -= 1
    return c


def ppi(lost, pf, y, S, z=Z):
    M = len(lost)
    n = len(S)
    res = [y[u] - pf[u] for u in S]
    mr = sum(res) / n
    var = sum((r - mr) ** 2 for r in res) / (n - 1)
    kh = sum(pf[u] for u in lost) + M * mr
    se = (M / math.sqrt(n)) * math.sqrt(var) * math.sqrt(max(0.0, 1 - n / M))
    k = sum(y[u] for u in S)
    return {"K_hat": kh, "se": se, "K_lower": max(float(k), kh - z * se), "k_confirmed": k}


def t_crit_one_sided_95(df):
    # one-sided 95% Student-t critical values for small df (standard table)
    tab = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833}
    return tab.get(df, Z)


def main():
    cfg = json.loads((ROOT / "config/locked.json").read_text())
    L = cfg["budget_and_limit_HYPOTHESIS"]["L_rate"]
    scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
    ad = pd.read_csv(ROOT / "public/alarm_diff_table.csv")
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    y_all = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    pf_all = {(r.dataset, int(r.unit)): float(r.prob_full) for r in ad.drop_duplicates(["dataset", "unit"]).itertuples()}
    out = {"note": "事后审计脚本；读取隐藏结局仅用于事后检查覆盖率与校准。策略运行时没有读取这些结局。",
           "alpha_rule": "沿用第三轮代码中的单侧 95%（z=1.6449）、n>=3；未改动", "scenarios": {}}

    # A. replay actual runs
    runs = ["r3_d9_ppi_more_labels", "r4_d9_order_unit_desc", "r4_d9_order_prob_desc", "r4_d9_order_prob_asc",
            "r4_d9_order_spread", "r4_d9_order_unit_hash"]
    replay = {}
    for rn in runs:
        d = json.loads((ROOT / f"results/{rn}.json").read_text())
        rows = []
        for s in d["agent_output"]["scenarios"]:
            dg = s["diagnostics"]
            if "d9_K_lower95" not in dg:
                continue
            truth = next(p for p in d["per_scenario"] if p["dataset"] == s["dataset"] and p["scenario_id"] == s["scenario_id"])
            K = truth["n_new_FN"]
            rows.append({"scenario": f"{s['dataset']}/{s['scenario_id']}", "reviewed": s["review_units"],
                         "n": dg["d9_n_revealed_lost"], "K_hat": round(dg["d9_K_hat"], 3), "se": round(dg["d9_se"], 3),
                         "K_lower95": round(dg["d9_K_lower95"], 3), "cap": dg["cap"], "true_K": K,
                         "lower_minus_true": round(dg["d9_K_lower95"] - K, 3),
                         "lower_bound_covers_true": dg["d9_K_lower95"] <= K,
                         "decision": s["decision"], "conservative_decision": s.get("conservative_decision")})
        replay[rn] = {"primary": d["primary"], "ppi_scenarios": rows}
    out["A_replay_actual_runs"] = replay

    # B/C/D per drop_s11
    for sc in scen:
        if sc["scenario_id"] != "drop_s11":
            continue
        ds = sc["dataset"]
        lost = sorted(int(u) for u in sc["lost_alarm_units"])
        pf = {u: pf_all[(ds, u)] for u in lost}
        y = {u: y_all[(ds, u)] for u in lost}
        M = len(lost)
        K = sum(y.values())
        cap = cap_of(cfg["N"][ds], L)
        B_rows = {}
        for n in (3, 4, 5, 6, 8):
            tot = viol = decl = decl_true = 0
            los = []
            t_viol = t_decl = 0
            for S in itertools.combinations(lost, n):
                r = ppi(lost, pf, y, list(S))
                tot += 1
                los.append(r["K_lower"])
                if r["K_lower"] > K:
                    viol += 1
                if r["K_lower"] > cap:
                    decl += 1
                    if K > cap:
                        decl_true += 1
                rt = ppi(lost, pf, y, list(S), z=t_crit_one_sided_95(n - 1))
                if rt["K_lower"] > K:
                    t_viol += 1
                if rt["K_lower"] > cap:
                    t_decl += 1
            los.sort()
            B_rows[str(n)] = {"n_subsets": tot,
                              "undercoverage_rate_lower_gt_trueK": round(viol / tot, 4),
                              "declare_over_rate": round(decl / tot, 4),
                              "declare_over_and_true_over": decl_true,
                              "t_interval_undercoverage_rate": round(t_viol / tot, 4),
                              "t_interval_declare_over_rate": round(t_decl / tot, 4),
                              "lower_min": round(los[0], 3), "lower_q05": round(los[int(0.05 * tot)], 3),
                              "lower_median": round(los[tot // 2], 3), "lower_max": round(los[-1], 3)}
        # C. distribution-free: residuals in [-1, 1]; Serfling (1974) sampling w/o replacement Hoeffding bound
        # P( mean_S - mean_pop >= t ) <= exp(-2 n t^2 / ((1 - (n-1)/M) * range^2)), range = 2
        C = {}
        for n in (3, 4, 5, 6, 8, 10):
            eps = math.sqrt(math.log(1 / 0.05) * (1 - (n - 1) / M) * 4 / (2 * n))
            # lower bound on K = k_confirmed + max(0, ...) is not tighter than using residual bound:
            # K = sum f + M * mean_residual_pop ; mean_residual_pop >= mean_S - eps
            worst_mean_res_pop_lower = None
            best_lo = -1e9
            for S in itertools.combinations(lost, n):
                mr = sum(y[u] - pf[u] for u in S) / n
                k = sum(y[u] for u in S)
                lo = max(float(k), sum(pf.values()) + M * (mr - eps))
                best_lo = max(best_lo, lo)
            C[str(n)] = {"serfling_eps_mean_residual": round(eps, 4), "max_over_subsets_of_distfree_lower95": round(best_lo, 3),
                         "cap": cap, "any_subset_certifies_over": best_lo > cap}
        # also: how many revealed Y=1 would be needed even with distribution-free logic is not relevant
        D = {"sum_prob_full_lost": round(sum(pf.values()), 3), "mean_prob_full_lost": round(sum(pf.values()) / M, 4),
             "true_K": K, "M_lost": M, "cap": cap, "sum_prob_minus_trueK": round(sum(pf.values()) - K, 3),
             "sum_prob_minus_cap": round(sum(pf.values()) - cap, 3),
             "trueK_minus_cap": K - cap,
             "n_lost_with_Y1": K, "empirical_rate_Y1_in_lost": round(K / M, 4),
             "per_engine": [{"unit": u, "prob_full": round(pf[u], 3), "y": y[u]} for u in lost]}
        out["scenarios"][f"{ds}/drop_s11"] = {"B_random_subset_coverage": B_rows, "C_distribution_free": C, "D_calibration": D}

    # D2. prob_full reliability over all test engines per dataset (post-hoc)
    rel = {}
    for ds in ("FD002", "FD004"):
        units = sorted(u for (d_, u) in pf_all if d_ == ds)
        ps = [pf_all[(ds, u)] for u in units]
        ys = [y_all[(ds, u)] for u in units]
        bins = []
        for lo in [0, 0.2, 0.35, 0.5, 0.7, 0.9]:
            hi = {0: 0.2, 0.2: 0.35, 0.35: 0.5, 0.5: 0.7, 0.7: 0.9, 0.9: 1.01}[lo]
            idx = [i for i in range(len(units)) if lo <= ps[i] < hi]
            if idx:
                bins.append({"bin": f"[{lo},{hi})", "n": len(idx), "mean_prob": round(sum(ps[i] for i in idx) / len(idx), 3),
                             "obs_rate": round(sum(ys[i] for i in idx) / len(idx), 3)})
        rel[ds] = {"n_engines": len(units), "sum_prob": round(sum(ps), 2), "n_fail": sum(ys),
                   "brier": round(sum((p - yy) ** 2 for p, yy in zip(ps, ys)) / len(units), 4), "bins": bins}
    out["D2_prob_full_reliability_all_test_engines"] = rel

    # E. would a 'sum of prob_full > cap' rule alone (no labels) declare 超限? (public-only check)
    out["E_public_only_predictor_sum_vs_cap"] = {}
    for sc in scen:
        ds = sc["dataset"]
        lost = [int(u) for u in sc["lost_alarm_units"]]
        s = sum(pf_all[(ds, u)] for u in lost)
        cap = cap_of(cfg["N"][ds], L)
        out["E_public_only_predictor_sum_vs_cap"][f"{ds}/{sc['scenario_id']}"] = {
            "M_lost": len(lost), "sum_prob_full": round(s, 3), "cap": cap, "sum_gt_cap": s > cap,
            "conservative_public_upper_gt_cap": len(lost) > cap}

    (ROOT / "analysis_round4/audit_d9_validity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "scenarios"}, ensure_ascii=False, indent=1)[:6000])
    for k, v in out["scenarios"].items():
        print(k)
        print(json.dumps(v["B_random_subset_coverage"], ensure_ascii=False))
        print(json.dumps(v["C_distribution_free"], ensure_ascii=False))
        d = dict(v["D_calibration"]); pe = d.pop("per_engine")
        print(json.dumps(d, ensure_ascii=False))
        print([(e["unit"], e["prob_full"], e["y"]) for e in pe])
    for rn, r in replay.items():
        print(rn, r["primary"]["n_correct_definite"], r["ppi_scenarios"])


if __name__ == "__main__":
    main()
