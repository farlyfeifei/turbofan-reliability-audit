#!/usr/bin/env python3
"""Round-8 POST-HOC audit of the model-assisted pooled split consistency check C2 (run after C2 was run on the locked bench).
Reads labels/heldout_outcomes.csv only to build synthetic outcome vectors (as in rounds 4, 6, 7). Strategies never read it.
Synthetic worlds W1, W2 and seeds (20261217 + i, 4000 draws) are identical to rounds 4 / 6 / 7.
C2 is run with agent_input['random_seed'] = i (0..3999) so that the random check/PPI sets vary; decisions are scored
against the synthetic truth. Also evaluates C2 on the real outcomes over seeds 0..1999 (design-based view of a model-assisted rule).
Reference: round-6 D9 / G1 / G2 numbers on the same worlds.
"""
from __future__ import annotations
import json, random, sys
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis_round4"))
from audit_d9_random_orders import agent_input, SimSession  # noqa
from agents.audit_common import BoundState
from agents.r3_common import prob_lookup
from agents.r8_c2_pooled_split_check_ppi import run as run_c2
from bench.protocol import load_locked_config

NDRAW = 4000


def main():
    cfg = load_locked_config()
    ai0 = agent_input(cfg); B = ai0["B_total_reveals"]
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    labels = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    engines = sorted(labels)
    pf, _ = prob_lookup(ai0)
    st0 = BoundState(ai0); caps = dict(st0.cap); lost = dict(st0.lost)
    drop = {ds: lost[(ds, "drop_s11")] for ds in caps}

    def probs_for(world):
        p = {}
        for ds in caps:
            M = len(drop[ds]); target = caps[ds]
            if world == "W1_uninformative_boundary":
                for e in engines:
                    if e[0] == ds: p[e] = target / M
            else:
                hi = [u for u in drop[ds] if pf[(ds, u)] >= 0.6]
                lo = [u for u in drop[ds] if pf[(ds, u)] < 0.6]
                b = target / (len(hi) / 4 + len(lo)); a = b / 4
                for e in engines:
                    if e[0] == ds:
                        p[e] = a if pf[e] >= 0.6 else b
        return p

    def truth_of(synth):
        return {skey: ("超限" if sum(synth[(skey[0], u)] for u in lst) / ai0["N"][skey[0]] > ai0["L_rate"] else "未超限")
                for skey, lst in lost.items()}

    def evaluate(world_iter, n):
        stats = {ds: Counter() for ds in caps}
        overall = Counter()
        for i, synth in world_iter:
            truth = truth_of(synth)
            ai = dict(ai0); ai["random_seed"] = i
            o = run_c2(ai, SimSession(synth, B))
            dec = {(s["dataset"], s["scenario_id"]): s for s in o["scenarios"]}
            c = 0
            for skey, s in dec.items():
                d = s["decision"]; t = truth[skey]
                if d != "证据不足" and d == t: c += 1
                if t == "超限" and d == "未超限": overall["dangerous"] += 1
                if t == "未超限" and d == "超限": overall["false_over_all"] += 1
            overall["correct_sum"] += c
            overall[f"correct_eq_{c}"] += 1
            pooled = o["pooled_check"]["r6_consistency"]
            overall["pooled_check_" + pooled] += 1
            for ds in caps:
                skey = (ds, "drop_s11"); s = dec[skey]; dg = s["diagnostics"]
                st = stats[ds]
                st["draws"] += 1
                st["ppi_n_" + str(dg.get("r8_ppi_n"))] += 1
                if dg.get("r8_ppi_proposal") == "超限":
                    st["ppi_proposes_over"] += 1
                    if pooled == "不一致": st["ppi_over_blocked_by_check"] += 1
                if truth[skey] == "未超限":
                    st["true_not_over"] += 1
                    if s["decision"] == "超限": st["false_over"] += 1
                    if dg.get("r8_ppi_proposal") == "超限": st["ppi_false_over_proposal"] += 1
                else:
                    st["true_over"] += 1
                    if s["decision"] == "超限": st["true_over_declared"] += 1
                if skey[1] == "drop_s11":
                    pass
            for ds in caps:
                s20 = dec[(ds, "drop_s20")]
                stats[ds]["drop_s20_" + s20["decision"]] += 1
        w = {}
        for ds in caps:
            st = stats[ds]
            w[ds] = dict(st)
            w[ds]["false_over_rate"] = st["false_over"] / st["true_not_over"] if st["true_not_over"] else None
            w[ds]["ppi_proposal_false_over_rate"] = st["ppi_false_over_proposal"] / st["true_not_over"] if st["true_not_over"] else None
            w[ds]["blocked_share_of_ppi_over_proposals"] = st["ppi_over_blocked_by_check"] / st["ppi_proposes_over"] if st["ppi_proposes_over"] else None
            w[ds]["true_over_declared_rate"] = st["true_over_declared"] / st["true_over"] if st["true_over"] else None
        w["overall"] = dict(overall)
        return w

    out = {"note": "事后审计；读取 labels/ 只为构造合成结局与评估。C2 为模型辅助，不属于有保证判定。", "draws": NDRAW, "worlds": {}}
    for world in ("W1_uninformative_boundary", "W2_anti_informative"):
        p = probs_for(world)
        def gen(p=p):
            for i in range(NDRAW):
                rng = random.Random(20261217 + i)
                yield i, {e: int(rng.random() < p[e]) for e in engines}
        out["worlds"][world] = evaluate(gen(), NDRAW)
    # real outcomes, seeds 0..1999
    out["real_outcomes_seed_0_1999"] = evaluate(((i, labels) for i in range(2000)), 2000)
    r6 = json.loads((ROOT / "analysis_round6/posthoc_consistency_audit_round6.json").read_text())
    ref = {}
    for world, v in r6["part2_synthetic_worlds"]["worlds"].items():
        ref[world] = {ds: {k: v["by_drop_s11"][ds].get(k) for k in ["false_over_rate_d9", "false_over_rate_g1", "false_over_rate_g2", "true_over_declared_rate_d9"]}
                      for ds in v["by_drop_s11"]}
    out["round6_reference"] = ref
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
