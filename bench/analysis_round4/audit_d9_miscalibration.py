#!/usr/bin/env python3
"""Round 4 POST-HOC AUDIT (part 5): what happens to the D9 more-labels rule if the frozen
model's prob_full were NOT informative about outcomes on the lost-alarm engines.

POST-HOC ONLY: reads labels/heldout_outcomes.csv to build synthetic outcome vectors that keep
the public inputs (lost sets, prob_full) unchanged. No strategy reads this script or outcomes.

Synthetic worlds (per dataset, engines independent):
  W1 'uninformative, boundary': P(Y=1) equal for all engines, chosen so E[K] of drop_s11 is at
     the cap (FD002 q = 5/21, FD004 q = 4/20).
  W2 'anti-informative': outcomes negatively related to prob_full: engines with prob_full >= 0.6
     fail with prob a, others with prob b > a, scaled so E[K] of drop_s11 equals the cap.
Report, over draws where the true K of drop_s11 is <= cap (truly 未超限):
  rate at which the strategy finally outputs 超限 (误报超限), split by whether the decision came
  from conservative counting or from the PPI rule.
"""
from __future__ import annotations
import json, random, sys
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis_round4"))
from audit_d9_random_orders import agent_input, run_order, ppi_decide  # noqa
from agents.audit_common import BoundState
from bench.protocol import load_locked_config

NDRAW = 4000

def main():
    cfg = load_locked_config()
    ai = agent_input(cfg); B = ai["B_total_reveals"]
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    engines = sorted({(r.dataset, int(r.unit)) for r in lab.itertuples()})
    ad = pd.read_csv(ROOT / "public/alarm_diff_table.csv")
    pf = {(r.dataset, int(r.unit)): float(r.prob_full) for r in ad.drop_duplicates(["dataset", "unit"]).itertuples()}
    st0 = BoundState(ai); caps = dict(st0.cap)
    drop = {ds: [u for s in ai["scenarios"] if s["dataset"] == ds and s["scenario_id"] == "drop_s11" for u in map(int, s["lost_alarm_units"])] for ds in caps}
    out = {"note": "事后审计；合成结局只用于检查规则在模型概率失准时的误报超限率。策略运行时未读取。", "draws": NDRAW, "worlds": {}}

    def probs_for(world):
        p = {}
        info = {}
        for ds in caps:
            M = len(drop[ds]); target = caps[ds]
            if world == "W1_uninformative_boundary":
                for e in engines:
                    if e[0] == ds: p[e] = target / M
                info[ds] = {"q_all": target / M}
            else:
                hi = [u for u in drop[ds] if pf[(ds, u)] >= 0.6]
                lo = [u for u in drop[ds] if pf[(ds, u)] < 0.6]
                # set a = b/4 ; solve |hi|*a + |lo|*b = target
                b = target / (len(hi) / 4 + len(lo)); a = b / 4
                for e in engines:
                    if e[0] == ds:
                        p[e] = a if pf[e] >= 0.6 else b
                info[ds] = {"n_hi": len(hi), "n_lo": len(lo), "p_fail_if_prob_ge_0.6": round(a, 4), "p_fail_if_prob_lt_0.6": round(b, 4)}
        return p, info

    for world in ("W1_uninformative_boundary", "W2_anti_informative"):
        p, info = probs_for(world)
        agg = {ds: Counter() for ds in caps}
        for seed in range(NDRAW):
            rng = random.Random(20261217 + seed)
            synth = {e: int(rng.random() < p[e]) for e in engines}
            st, pfd = run_order(ai, synth, B, lambda c: c[1])
            for ds in caps:
                skey = (ds, "drop_s11"); a = agg[ds]
                K = sum(synth[(ds, u)] for u in drop[ds])
                cons = st.decision(skey)
                a["draws"] += 1
                if cons == "证据不足":
                    final, lo = ppi_decide(st, pfd, skey)
                    src = "ppi"
                else:
                    final, src = cons, "conservative"
                if K <= caps[ds]:
                    a["true_not_over"] += 1
                    if final == "超限":
                        a["false_over"] += 1
                        a[f"false_over_from_{src}"] += 1
                if final == "超限":
                    a["declared_over"] += 1
                if src == "ppi" and lo is not None:
                    a["ppi_bound_computed"] += 1
                    if lo > K: a["lower_gt_trueK"] += 1
        res = {}
        for ds, c in agg.items():
            d = dict(c)
            d["false_over_rate_given_true_not_over"] = round(c["false_over"] / c["true_not_over"], 4) if c["true_not_over"] else None
            d["undercoverage_rate"] = round(c["lower_gt_trueK"] / c["ppi_bound_computed"], 4) if c["ppi_bound_computed"] else None
            d["design"] = info[ds]
            res[ds] = d
        out["worlds"][world] = res
    (ROOT / "analysis_round4/audit_d9_miscalibration.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
