#!/usr/bin/env python3
"""Round-8 PUBLIC-ONLY design search over a preregistration candidate family (no labels/ or frozen truth read).
Planning model: Y ~ independent Bernoulli(prob_full). Objective: planning P(correct = 18).
Family (generalises the round-8 family):
  Stage 0: V1 anchors (FD002 62, FD004 67).
  Stage 0b (optional, adaptive): for a dataset whose drop_s20 is still conservative-undecided after the anchor
     (anchor returned 1), spend up to m reviews on unrevealed drop_s20 lost engines in public prob_full-ASCENDING
     order, stopping as soon as drop_s20 is decided.
  Stage 1 (optional): targeted conservative confirmation on dataset(s) X, public prob_full-descending order,
     at most c_max, stop when proved or impossible.
  Stage 2: remaining budget split between undecided drop_s11 (even, or fixed), SRS + exact hypergeometric test.
"""
import itertools, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_plan_public_round8 import *  # noqa
from plan_common_public_round8 import cons as cons_pub


def consd(ds, sid, kn):
    return cons_pub(ds, sid, {(ds, u): y for u, y in kn.items()})


def repair(ds, kn, m):
    """branches (prob, kn, used) after adaptive drop_s20 repair with at most m reviews."""
    branches = [(1.0, dict(kn), 0)]
    for _ in range(m):
        nxt = []
        for p, k_, used in branches:
            if consd(ds, "drop_s20", k_) != "证据不足":
                nxt.append((p, k_, used)); continue
            cands = [u for u in lost[(ds, "drop_s20")] if u not in k_]
            if not cands:
                nxt.append((p, k_, used)); continue
            u = min(cands, key=lambda u: (pf[(ds, u)], u))
            for y in (0, 1):
                k2 = dict(k_); k2[u] = y
                nxt.append((p * wy(ds, u, y), k2, used + 1))
        branches = nxt
    return branches


def confirm(ds, kn, c_max):
    branches = [(1.0, dict(kn), 0)]
    for _ in range(c_max):
        nxt = []
        for p, k_, used in branches:
            if consd(ds, "drop_s11", k_) != "证据不足":
                nxt.append((p, k_, used)); continue
            kk = sum(y for u, y in k_.items() if u in lost[(ds, "drop_s11")])
            if kk + (c_max - used) <= cap[ds]:
                nxt.append((p, k_, used)); continue
            cands = [u for u in lost[(ds, "drop_s11")] if u not in k_]
            if not cands:
                nxt.append((p, k_, used)); continue
            u = min(cands, key=lambda u: (-pf[(ds, u)], u))
            for y in (0, 1):
                k2 = dict(k_); k2[u] = y
                nxt.append((p * wy(ds, u, y), k2, used + 1))
        branches = nxt
    return branches


def evaluate(repair_m=(0, 0), confirm_plan=(), fixed_split=None, anchors=True):
    # global branches: prob, {ds: kn}, used
    states = [(1.0, {"FD002": {}, "FD004": {}}, 0)]
    if anchors:
        for ds in DSS:
            a = ANCH[ds]
            nxt = []
            for p, K, used in states:
                for y in (0, 1):
                    K2 = {d: dict(v) for d, v in K.items()}; K2[ds][a] = y
                    nxt.append((p * wy(ds, a, y), K2, used + 1))
            states = nxt
    for ds, m in zip(DSS, repair_m):
        if m <= 0:
            continue
        nxt = []
        for p, K, used in states:
            for pr, k2, u2 in repair(ds, K[ds], min(m, B - used)):
                K3 = {d: dict(v) for d, v in K.items()}; K3[ds] = k2
                nxt.append((p * pr, K3, used + u2))
        states = nxt
    for ds, cmax in confirm_plan:
        nxt = []
        for p, K, used in states:
            for pc, k2, u2 in confirm(ds, K[ds], min(cmax, B - used)):
                K3 = {d: dict(v) for d, v in K.items()}; K3[ds] = k2
                nxt.append((p * pc, K3, used + u2))
        states = nxt
    p18 = 0.0; exph = 0.0
    for p, K, used in states:
        rem = B - used
        undec = [ds for ds in DSS if consd(ds, "drop_s11", K[ds]) == "证据不足"]
        alloc = {}
        if fixed_split is None:
            if len(undec) == 2:
                alloc[undec[0]] = -(-rem // 2); alloc[undec[1]] = rem - alloc[undec[0]]
            elif len(undec) == 1:
                alloc[undec[0]] = rem
        else:
            if len(undec) == 2:
                q = min(fixed_split[0], rem)
                alloc = {"FD002": q, "FD004": rem - q}
            elif len(undec) == 1:
                alloc[undec[0]] = rem
        vals = {ds: ds_eval(ds, tuple(sorted(K[ds].items())), alloc.get(ds, 0), "hyper" if ds in alloc else "none") for ds in DSS}
        p18 += p * vals["FD002"][1] * vals["FD004"][1]
        exph += p * (vals["FD002"][0] + vals["FD004"][0])
    return p18, exph


if __name__ == "__main__":
    res = {}
    base = evaluate()
    print("V1-like", base, flush=True)
    res["V1_like"] = base
    for m2 in range(0, 4):
        for m4 in range(0, 4):
            r = evaluate((m2, m4))
            res[f"repair_m2={m2}_m4={m4}"] = r
            print(f"repair m2={m2} m4={m4}", tuple(round(x, 4) for x in r), flush=True)
    for m2 in range(0, 3):
        for m4 in range(0, 3):
            for a in range(0, 9):
                r = evaluate((m2, m4), fixed_split=(a,))
                res[f"repair_m2={m2}_m4={m4}_splitFD002={a}"] = r
    for m2 in range(0, 3):
        for m4 in range(0, 3):
            for X in DSS:
                for c in range(1, 7):
                    r = evaluate((m2, m4), confirm_plan=((X, c),))
                    res[f"repair_m2={m2}_m4={m4}_confirm{X}_c{c}"] = r
    top = sorted(res.items(), key=lambda kv: -kv[1][0])[:25]
    for k, v in top:
        print("TOP", k, tuple(round(x, 4) for x in v))
    Path(__file__).with_suffix(".json").write_text(json.dumps({k: list(map(float, v)) for k, v in res.items()}, indent=1))
