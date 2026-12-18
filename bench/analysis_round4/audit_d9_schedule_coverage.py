#!/usr/bin/env python3
"""Round 4 POST-HOC AUDIT (part 4): coverage of the PPI lower bound under the ACTUAL (deterministic,
adaptive) D9 more-labels schedule, and a null check in which prob_full carries no information.

POST-HOC ONLY: reads labels/ to obtain outcomes and builds perturbed outcome vectors.
No strategy reads this script or the outcomes.

F1. Random-order schedules (same 2000 permutations as audit_d9_random_orders.py): for each
    drop_s11 scenario, record n, the PPI lower bound, the true K, and whether lower > true K.
F2. Null check: keep the public inputs (lost sets, prob_full) fixed and replace outcomes by
    independent Bernoulli draws with P(Y=1) = q, for several q chosen so that the scenario
    is NOT over the limit (true K <= cap) with non-trivial probability, or just over.
    Outcomes inside a dataset are drawn independently (no engine structure).
    Report: P(declare 超限 | true K <= cap)  = false '超限' rate of the rule,
            P(lower > true K)              = under-coverage of the lower bound.
    The strategy schedule is re-run for every draw because the shared phase reacts to outcomes.
"""
from __future__ import annotations
import json, math, random, sys
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis_round4"))
from audit_d9_random_orders import agent_input, run_order, ppi_decide, SimSession  # noqa
from agents.audit_common import BoundState
from agents.r3_common import shared_phase, prob_lookup
from agents.r3_d9_ppi_more_labels import n_revealed
from bench.protocol import load_locked_config

def main():
    cfg = load_locked_config()
    ai = agent_input(cfg); B = ai["B_total_reveals"]
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    labels = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    out = {"note": "事后审计；读取隐藏结局用于评估覆盖率；零假设检查用合成结局替换。策略运行时未读取这些结局。"}

    # F1
    f1 = {}
    recs = {"FD002/drop_s11": [], "FD004/drop_s11": []}
    for seed in range(2000):
        rng = random.Random(10000 + seed); perm = {}
        def key(c, perm=perm, rng=rng):
            if c not in perm: perm[c] = rng.random()
            return perm[c]
        st, pf = run_order(ai, labels, B, key)
        for skey in st.lost:
            if skey[1] != "drop_s11": continue
            if st.decision(skey) != "证据不足": continue
            d, lo = ppi_decide(st, pf, skey)
            ds = skey[0]
            K = sum(labels[(ds, u)] for u in st.lost[skey])
            n = sum(1 for u in st.lost[skey] if (ds, u) in st.known)
            recs[f"{ds}/drop_s11"].append({"n": n, "lo": lo, "K": K, "decl": d == "超限"})
    for k, rows in recs.items():
        withlo = [r for r in rows if r["lo"] is not None]
        f1[k] = {"n_schedules": len(rows), "n_with_ppi_bound": len(withlo),
                 "n_distribution": dict(sorted(Counter(r["n"] for r in rows).items())),
                 "undercoverage_lower_gt_trueK": sum(r["lo"] > r["K"] for r in withlo),
                 "declared_over": sum(r["decl"] for r in rows),
                 "declared_over_when_conservative_undecided": sum(r["decl"] for r in rows)}
    out["F1_actual_outcomes_random_orders"] = f1

    # F2 null
    engines = sorted(labels)
    drop = {ds: sorted(int(u) for sc in ai["scenarios"] if sc["dataset"] == ds and sc["scenario_id"] == "drop_s11" for u in sc["lost_alarm_units"]) for ds in ("FD002", "FD004")}
    caps = {}
    st0 = BoundState(ai); caps = dict(st0.cap)
    f2 = {}
    for q in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5):
        agg = {ds: Counter() for ds in drop}
        NDRAW = 2000
        for seed in range(NDRAW):
            rng = random.Random(777 + seed)
            synth = {e: int(rng.random() < q) for e in engines}
            st, pf = run_order(ai, synth, B, lambda c: c[1])  # original unit-ascending order
            for ds in drop:
                skey = (ds, "drop_s11")
                K = sum(synth[(ds, u)] for u in drop[ds])
                cons = st.decision(skey)
                a = agg[ds]
                a["draws"] += 1
                if K <= caps[ds]:
                    a["true_not_over"] += 1
                if cons != "证据不足":
                    a["conservative_decided"] += 1
                    final = cons
                else:
                    final, lo = ppi_decide(st, pf, skey)
                    if lo is not None:
                        a["ppi_bound_computed"] += 1
                        if lo > K: a["lower_gt_trueK"] += 1
                if final == "超限" and K <= caps[ds]:
                    a["false_over"] += 1
                if final == "超限":
                    a["declared_over"] += 1
        f2[str(q)] = {ds: dict(c) for ds, c in agg.items()}
        for ds in drop:
            c = agg[ds]
            f2[str(q)][ds]["false_over_rate_given_true_not_over"] = round(c["false_over"] / c["true_not_over"], 4) if c["true_not_over"] else None
            f2[str(q)][ds]["undercoverage_rate"] = round(c["lower_gt_trueK"] / c["ppi_bound_computed"], 4) if c["ppi_bound_computed"] else None
    out["F2_null_bernoulli"] = f2
    out["F2_caps"] = caps
    (ROOT / "analysis_round4/audit_d9_schedule_coverage.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
