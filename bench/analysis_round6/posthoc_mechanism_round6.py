#!/usr/bin/env python3
"""Round 6 POST-HOC mechanism diagnostic (not preregistered; labelled exploratory).

Question: why does the scenario-level consistency check never block a D9 false 超限 (G1 == D9 in
all 4000 draws of W1 and W2)? Hypothesis: the PPI lower bound and the consistency check use the
same revealed residuals; whenever PPI proposes 超限 on n=5 reviewed engines, the observed failures
are already not significantly below the prob_full expectation.

Reads labels/ only to build synthetic outcomes (same W1/W2 construction and seeds as round 4).
"""
from __future__ import annotations
import json, random, sys
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis_round4")); sys.path.insert(0, str(ROOT / "analysis_round6"))
from audit_d9_random_orders import agent_input, run_order, ppi_decide  # noqa
from posthoc_consistency_audit_round6 import check_from_values  # noqa
from agents.audit_common import BoundState
from agents.r3_common import prob_lookup
from bench.protocol import load_locked_config

NDRAW = 4000


def main():
    cfg = load_locked_config(); ai = agent_input(cfg); B = ai["B_total_reveals"]
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    labels = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    engines = sorted(labels)
    pf, _ = prob_lookup(ai)
    st0 = BoundState(ai); caps = dict(st0.cap)
    drop = {ds: st0.lost[(ds, "drop_s11")] for ds in caps}
    out = {"note": "事后、探索性机制诊断；非预登记。", "worlds": {}}
    for world in ("W1_uninformative_boundary", "W2_anti_informative"):
        p = {}
        for ds in caps:
            M = len(drop[ds]); target = caps[ds]
            if world.startswith("W1"):
                for e in engines:
                    if e[0] == ds: p[e] = target / M
            else:
                hi = [u for u in drop[ds] if pf[(ds, u)] >= 0.6]; lo = [u for u in drop[ds] if pf[(ds, u)] < 0.6]
                b = target / (len(hi) / 4 + len(lo)); a = b / 4
                for e in engines:
                    if e[0] == ds: p[e] = a if pf[e] >= 0.6 else b
        res = {}
        for ds in caps:
            c = Counter(); pmin_prop = 1.0; pvals_prop = []
            for seed in range(NDRAW):
                rng = random.Random(20261217 + seed)
                synth = {e: int(rng.random() < p[e]) for e in engines}
                st, pfd = run_order(ai, synth, B, lambda c_: c_[1])
                skey = (ds, "drop_s11")
                if st.decision(skey) != "证据不足":
                    continue
                prop, _ = ppi_decide(st, pfd, skey)
                units = [(ds, u) for u in drop[ds] if (ds, u) in st.known]
                chk, plow = check_from_values([pfd.get(k, 0.5) for k in units], [st.known[k] for k in units])
                K = sum(synth[(ds, u)] for u in drop[ds])
                c[f"n_revealed={len(units)}"] += 1
                if prop == "超限":
                    c["ppi_proposes_over"] += 1
                    c[f"ppi_proposes_over_and_scene_{chk}"] += 1
                    if plow is not None:
                        pmin_prop = min(pmin_prop, plow); pvals_prop.append(plow)
                    if K <= caps[ds]:
                        c["ppi_false_over"] += 1
                        c[f"ppi_false_over_and_scene_{chk}"] += 1
                else:
                    c["ppi_not_over"] += 1
                    c[f"ppi_not_over_and_scene_{chk}"] += 1
            d = dict(c)
            d["min_scene_p_low_when_ppi_proposes_over"] = pmin_prop
            pvals_prop.sort()
            d["median_scene_p_low_when_ppi_proposes_over"] = pvals_prop[len(pvals_prop) // 2] if pvals_prop else None
            res[ds] = d
        out["worlds"][world] = res
    (ROOT / "analysis_round6/posthoc_mechanism_round6.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
