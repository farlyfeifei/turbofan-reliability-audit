#!/usr/bin/env python3
"""Round 4 POST-HOC AUDIT (part 2): distribution-free PPI-style lower bound under simple random
sampling without replacement, and a 'predictor-only' baseline.

POST-HOC ONLY: reads hidden outcomes (labels/) to compute true K and to evaluate. No strategy
reads this script or the outcomes.

Distribution-free bound (no normality assumption), for residuals r_i = Y_i - f_i in [-1, 1]:
  finite-population Hoeffding inequality:
    P( mean_S(r) - mean_pop(r) >= t ) <= exp( -2 n t^2 / ((1 - (n-1)/M) * (b-a)^2) ),  b-a = 2
  => with prob >= 0.95: mean_pop(r) >= mean_S(r) - eps,
     K = sum_i f_i + M * mean_pop(r) >= sum_i f_i + M * (mean_S(r) - eps).
  Also combine with conservative confirmed count k (lower bound max(k, ...)).
This bound is only valid if S is a simple random sample; the D9 schedules are deterministic.
"""
from __future__ import annotations
import itertools, json, math
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def cap_of(N, L):
    c = int(math.floor(L * N + 1e-12))
    while (c + 1) / N <= L: c += 1
    while c / N > L: c -= 1
    return c

def main():
    cfg = json.loads((ROOT / "config/locked.json").read_text())
    L = cfg["budget_and_limit_HYPOTHESIS"]["L_rate"]
    scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
    ad = pd.read_csv(ROOT / "public/alarm_diff_table.csv")
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    y_all = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    pf_all = {(r.dataset, int(r.unit)): float(r.prob_full) for r in ad.drop_duplicates(["dataset", "unit"]).itertuples()}
    out = {"note": "事后审计；隐藏结局只用于计算真实 K 与评估，策略运行时未读取。",
           "assumption": "分布无关界要求 S 为不放回简单随机样本；D9 补标签的选样是确定性顺序，不满足。",
           "scenarios": {}}
    for sc in scen:
        ds = sc["dataset"]
        lost = sorted(int(u) for u in sc["lost_alarm_units"])
        M = len(lost)
        if M < 4: continue
        pf = {u: pf_all[(ds, u)] for u in lost}
        y = {u: y_all[(ds, u)] for u in lost}
        K = sum(y.values()); cap = cap_of(cfg["N"][ds], L)
        rows = {}
        for n in range(3, min(M, 10) + 1):
            eps = math.sqrt(math.log(1 / 0.05) * (1 - (n - 1) / M) * 4 / (2 * n))
            tot = cert = cert_false = viol = 0
            viol_pred = 0
            max_lo = -1e9
            for S in itertools.combinations(lost, n):
                mr = sum(y[u] - pf[u] for u in S) / n
                k = sum(y[u] for u in S)
                lo_pred = sum(pf.values()) + M * (mr - eps)
                lo = max(float(k), lo_pred)
                tot += 1
                max_lo = max(max_lo, lo)
                if lo > cap:
                    cert += 1
                    if K <= cap: cert_false += 1
                if lo > K: viol += 1
            rows[str(n)] = {"n_subsets": tot, "eps": round(eps, 4),
                            "frac_subsets_certify_over": round(cert / tot, 4),
                            "false_certify": cert_false,
                            "frac_lower_gt_trueK": round(viol / tot, 4),
                            "max_lower": round(max_lo, 3)}
        out["scenarios"][f"{ds}/{sc['scenario_id']}"] = {"M": M, "true_K": K, "cap": cap,
            "sum_prob_full": round(sum(pf.values()), 3), "by_n": rows}
    (ROOT / "analysis_round4/audit_d9_distfree.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for k, v in out["scenarios"].items():
        print(k, {kk: v[kk] for kk in ("M", "true_K", "cap", "sum_prob_full")})
        for n, r in v["by_n"].items():
            print("   n=", n, r)

if __name__ == "__main__":
    main()
