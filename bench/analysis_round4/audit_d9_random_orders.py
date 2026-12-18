#!/usr/bin/env python3
"""Round 4 POST-HOC AUDIT (part 3): order sensitivity of the D9 more-labels schedule.

Runs the *decision procedure* of agents.r3_d9_ppi_more_labels inside a local re-implementation,
but replaces the within-scenario public order (unit-id ascending) by random permutations
(seeded). This is a POST-HOC audit: the simulated session reads labels/heldout_outcomes.csv to
answer reveal calls, exactly as the evaluator does, and the true K is used only to score.
The deployed strategies are not modified and do not read this script.

Also reports a 'predictor-only' reference: conservative shared-priority decisions, with every
remaining 证据不足 scenario declared 超限 iff the public sum of prob_full over its lost-alarm
engines exceeds cap (uses NO revealed outcomes for the override). This is reported only as a
diagnostic of how much outcome information the PPI decision adds; it is not proposed as a method.
"""
from __future__ import annotations
import json, math, random, hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from agents.audit_common import BoundState
from agents.r3_common import shared_phase, prob_lookup
from agents.r3_d9_ppi_more_labels import n_revealed
from agents.r3_d9_ppi_residual import MIN_N, Z
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios

class SimSession:
    def __init__(self, labels, B):
        self.lab = labels; self.B = B; self.seen = {}
    @property
    def reveals_remaining(self):
        return self.B - len(self.seen)
    def reveal(self, ds, u):
        key = (str(ds), int(u))
        if key not in self.seen:
            if len(self.seen) >= self.B:
                raise RuntimeError("budget")
            self.seen[key] = self.lab[key]
        return self.seen[key]

def agent_input(cfg):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {"N": cfg["N"], "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}

def ppi_decide(st, pf, skey):
    ds = skey[0]; lost = st.lost[skey]; M = len(lost)
    S = [u for u in lost if (ds, u) in st.known]; n = len(S)
    k, _ = st.counts(skey)
    if not (n >= MIN_N and n < M):
        return "证据不足", None
    res = [st.known[(ds, u)] - pf.get((ds, u), 0.5) for u in S]
    mr = sum(res) / n
    var = sum((r - mr) ** 2 for r in res) / (n - 1)
    kh = sum(pf.get((ds, u), 0.5) for u in lost) + M * mr
    se = (M / math.sqrt(n)) * math.sqrt(var) * math.sqrt(max(0.0, 1 - n / M))
    lo = max(float(k), kh - Z * se)
    return ("超限" if lo > st.cap[ds] else "证据不足"), lo

def run_order(ai, labels, B, order_key):
    st = BoundState(ai); pf, _ = prob_lookup(ai); sess = SimSession(labels, B); trace = []
    shared_phase(st, sess, trace)
    while len(st.order) < st.B:
        und = st.undecided()
        if not und: break
        target = None
        for s in sorted(und, key=lambda s: (n_revealed(st, s), s)):
            pool = st.unreviewed_candidates([s])
            if pool:
                target = min(pool, key=lambda c: (order_key(c), c)); break
        if target is None: break
        if not st.review(sess, target[0], target[1]): break
    return st, pf

def score_decisions(st, pf, truth, rule="ppi"):
    correct = dang = insuff = false_over = 0
    decs = {}
    for skey in st.lost:
        d = st.decision(skey)
        if d == "证据不足" and rule == "ppi":
            d, _ = ppi_decide(st, pf, skey)
        elif d == "证据不足" and rule == "pred_only":
            ds = skey[0]
            if sum(pf.get((ds, u), 0.5) for u in st.lost[skey]) > st.cap[ds]:
                d = "超限"
        decs[skey] = d
        t = truth[skey]
        if d == "证据不足": insuff += 1
        elif d == t: correct += 1
        if t == "超限" and d == "未超限": dang += 1
        if t == "未超限" and d == "超限": false_over += 1
    return {"correct": correct, "dangerous": dang, "insufficient": insuff, "false_over": false_over,
            "drop_s11": {f"{a}/{b}": decs[(a, b)] for (a, b) in decs if b == "drop_s11"}}

def main():
    cfg = load_locked_config()
    ai = agent_input(cfg)
    B = ai["B_total_reveals"]
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    labels = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    truth = {}
    for sc in ai["scenarios"]:
        ds = sc["dataset"]; K = sum(labels[(ds, int(u))] for u in sc["lost_alarm_units"])
        truth[(ds, sc["scenario_id"])] = "超限" if K / ai["N"][ds] > ai["L_rate"] else "未超限"

    # check re-implementation reproduces r3 result with unit-ascending order
    st, pf = run_order(ai, labels, B, lambda c: c[1])
    base = score_decisions(st, pf, truth)
    out = {"note": "事后审计；模拟会话读取隐藏结局以回答 reveal，与评测器一致；策略本身未改动、未读取本脚本。",
           "replication_unit_ascending": base, "replication_reviewed": [list(x) for x in st.order]}

    # random permutation orders
    N_PERM = 2000
    stats = {"ppi": [], "conservative_only": []}
    for seed in range(N_PERM):
        rng = random.Random(10000 + seed)
        perm = {}
        def key(c, perm=perm, rng=rng):
            if c not in perm: perm[c] = rng.random()
            return perm[c]
        st, pf = run_order(ai, labels, B, key)
        stats["ppi"].append(score_decisions(st, pf, truth, "ppi"))
        stats["conservative_only"].append(score_decisions(st, pf, truth, "conservative"))
    summ = {}
    for rule, rows in stats.items():
        from collections import Counter
        summ[rule] = {"n_orders": len(rows),
                      "correct_distribution": dict(sorted(Counter(r["correct"] for r in rows).items())),
                      "dangerous_total": sum(r["dangerous"] for r in rows),
                      "false_over_total": sum(r["false_over"] for r in rows),
                      "FD002_drop_s11_declared_over": sum(r["drop_s11"]["FD002/drop_s11"] == "超限" for r in rows),
                      "FD004_drop_s11_declared_over": sum(r["drop_s11"]["FD004/drop_s11"] == "超限" for r in rows)}
    out["random_order_permutations"] = summ

    # predictor-only reference on the shared-priority schedule and on the D9 more-labels schedule
    refs = {}
    for name, key in (("d9_more_labels_unit_ascending", lambda c: c[1]),):
        st, pf = run_order(ai, labels, B, key)
        refs[name] = {"ppi": score_decisions(st, pf, truth, "ppi"),
                      "predictor_only_override": score_decisions(st, pf, truth, "pred_only"),
                      "conservative_only": score_decisions(st, pf, truth, "conservative")}
    out["predictor_only_reference"] = refs
    out["predictor_only_reference_note"] = ("仅作诊断：若不用任何 reveal 结局、只看公开 prob_full 之和是否超过 cap 来把证据不足改判超限，"
                                            "在同一复核结果上会得到什么。不作为方法提出。")
    (ROOT / "analysis_round4/audit_d9_random_orders.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
