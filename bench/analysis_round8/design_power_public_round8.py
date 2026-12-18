#!/usr/bin/env python3
"""Round-8 design-stage calculation, PUBLIC INFORMATION ONLY (public scenario table + public prob_full,
B, L_rate). No labels/ or frozen truth read.

Planning model: each engine outcome Y ~ independent Bernoulli(prob_full); the planning 'truth' of a scenario is
K_s > cap under this model (planning only, not a guarantee).
Objectives: planning P(all 4 hard scenarios decided correctly) = planning P(correct = 18), and planning
expected number of correctly decided hard scenarios (the other 14 scenarios are decided correctly without review).

Design family:
  Stage 0: deterministic anchor reviews for the two drop_s20 (V1 anchor rule: FD002 62, FD004 67), optional.
  Stage 1: conservative targeted confirmation for chosen datasets: unrevealed lost engines of that drop_s11 in
           public prob_full-descending order (tie: smaller unit); at most c_max reviews; stop early when proved
           超限 or when a conservative proof is impossible within the remaining confirmation cap.
  Stage 2: all remaining reviews split between the drop_s11 scenarios still undecided; SRS without replacement
           from unrevealed lost engines + exact one-sided hypergeometric test (alpha = 0.05).
Decisions: conservative bounds first; exact test may only turn 证据不足 into 超限.
"""
import itertools, json, sys
from math import comb
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_common_public_round8 import *  # noqa


def pb(ps):
    d = [1.0]
    for p in ps:
        nd = [0.0] * (len(d) + 1)
        for k, v in enumerate(d):
            nd[k] += v * (1 - p)
            nd[k + 1] += v * p
        d = nd
    return np.array(d)


def p_gt(dist, m):
    """P(X >= m) for distribution dist indexed from 0."""
    if m <= 0:
        return 1.0
    return float(dist[m:].sum()) if m < len(dist) else 0.0


_subs_cache = {}


def subset_arrays(rem, n, shared):
    key = (tuple(rem), n, tuple(shared))
    if key in _subs_cache:
        return _subs_cache[key]
    subs = np.array(list(itertools.combinations(range(len(rem)), n)), dtype=int) if n > 0 else np.zeros((1, 0), dtype=int)
    _subs_cache[key] = subs
    return subs


def dataset_hard_expect(ds, kn, n):
    """Expected over SRS of n (and planning truth) of [correct(drop_s11) + correct(drop_s20)] and the joint
    P(both correct), returned as a pair, for one dataset given known outcomes kn (dataset ds only)."""
    s11 = lost[(ds, "drop_s11")]
    s20 = set(lost[(ds, "drop_s20")])
    rem = [u for u in s11 if (ds, u) not in kn]
    n = min(n, len(rem))
    pre = [u for u in s11 if (ds, u) in kn]
    k_prev = sum(kn[(ds, u)] for u in pre)
    M = len(rem)
    c = cap[ds]
    # base known counts
    k20_known = sum(kn[(ds, u)] for u in s20 if (ds, u) in kn)
    u20_unknown = sum(1 for u in s20 if (ds, u) not in kn)
    if n <= 0:
        subsets = [()]
    else:
        subsets = list(itertools.combinations(rem, n))
    wS = 1.0 / len(subsets)
    rejf = [n > 0 and tail_ge(M, c - k_prev, n, f) <= ALPHA for f in range(n + 1)]
    d11_cons = cons(ds, "drop_s11", kn)
    tot_sum = 0.0
    tot_both = 0.0
    for S in subsets:
        Sh = [u for u in S if u in s20]
        Se = [u for u in S if u not in s20]
        dE = pb([pf[(ds, u)] for u in Se])
        for yh in itertools.product((0, 1), repeat=len(Sh)):
            wh = 1.0
            for u, y in zip(Sh, yh):
                wh *= wy(ds, u, y)
            fsh = sum(yh)
            # drop_s20 after revealing Sh
            k20 = k20_known + fsh
            u20 = u20_unknown - len(Sh)
            if k20 > c:
                d20 = "超限"
            elif k20 + u20 <= c:
                d20 = "未超限"
            else:
                d20 = "证据不足"
            rest20 = [pf[(ds, u)] for u in s20 if (ds, u) not in kn and u not in Sh]
            dt20 = pb(rest20)
            pt20 = p_gt(dt20, c - k20 + 1)
            pc20 = pt20 if d20 == "超限" else ((1 - pt20) if d20 == "未超限" else 0.0)
            # drop_s11: over f_e
            for fe, pe in enumerate(dE):
                if pe == 0:
                    continue
                f = fsh + fe
                k11 = k_prev + f
                if d11_cons == "超限" or k11 > c:
                    d11 = "超限"
                elif d11_cons == "未超限":
                    d11 = "未超限"
                elif rejf[f]:
                    d11 = "超限"
                else:
                    d11 = "证据不足"
                rest11 = [pf[(ds, u)] for u in rem if u not in S]
                dt11 = pb(rest11)
                pt11 = p_gt(dt11, c - k11 + 1)
                pc11 = pt11 if d11 == "超限" else ((1 - pt11) if d11 == "未超限" else 0.0)
                w = wS * wh * pe
                tot_sum += w * (pc11 + pc20)
                tot_both += w * pc11 * pc20
    return tot_sum, tot_both


def confirm(ds, kn, c_max):
    branches = [(1.0, dict(kn), 0)]
    for step in range(c_max):
        nxt = []
        for p, k_, used in branches:
            if cons(ds, "drop_s11", k_) != "证据不足":
                nxt.append((p, k_, used)); continue
            kk = sum(k_[(ds, u)] for u in lost[(ds, "drop_s11")] if (ds, u) in k_)
            if kk + (c_max - used) <= cap[ds]:
                nxt.append((p, k_, used)); continue
            cands = [u for u in lost[(ds, "drop_s11")] if (ds, u) not in k_]
            if not cands:
                nxt.append((p, k_, used)); continue
            u = min(cands, key=lambda u: (-pf[(ds, u)], u))
            for y in (0, 1):
                k2 = dict(k_); k2[(ds, u)] = y
                nxt.append((p * wy(ds, u, y), k2, used + 1))
        branches = nxt
    return branches


def alloc_even(rem_budget, undec):
    alloc = {}
    if len(undec) == 2:
        alloc[undec[0]] = -(-rem_budget // 2)
        alloc[undec[1]] = rem_budget - alloc[undec[0]]
    elif len(undec) == 1:
        alloc[undec[0]] = rem_budget
    return alloc


def run_plan(anchors, confirm_plan, fixed_split=None):
    """confirm_plan: list of (ds, c_max) in execution order.
    fixed_split: None -> even split; otherwise dict {'first': ds, 'n_first': q}: if both undecided, give q to
    'first' (capped by remaining) and rest to the other."""
    start = [(1.0, {})]
    used0 = 0
    if anchors:
        used0 = 2
        for ds in ["FD002", "FD004"]:
            a = ANCH[ds]
            nxt = []
            for p, kn in start:
                for y in (0, 1):
                    k2 = dict(kn); k2[(ds, a)] = y
                    nxt.append((p * wy(ds, a, y), k2))
            start = nxt
    p18 = 0.0
    exph = 0.0
    memo = {}
    for p0, kn0 in start:
        states = [(p0, kn0, used0)]
        for ds, cmax in confirm_plan:
            nxt = []
            for p, kn, used in states:
                c = min(cmax, B - used)
                for pc, k2, u2 in confirm(ds, kn, c):
                    nxt.append((p * pc, k2, used + u2))
            states = nxt
        for p, kn, used in states:
            rem_budget = B - used
            undec = [ds for ds in ["FD002", "FD004"] if cons(ds, "drop_s11", kn) == "证据不足"]
            if fixed_split is None:
                alloc = alloc_even(rem_budget, undec)
            else:
                if len(undec) == 2:
                    q = min(fixed_split["n_first"], rem_budget)
                    alloc = {fixed_split["first"]: q}
                    other = [d for d in undec if d != fixed_split["first"]][0]
                    alloc[other] = rem_budget - q
                elif len(undec) == 1:
                    alloc = {undec[0]: rem_budget}
                else:
                    alloc = {}
            vals = {}
            for ds in ["FD002", "FD004"]:
                kd = tuple(sorted((u, y) for (d, u), y in kn.items() if d == ds))
                key = (ds, kd, alloc.get(ds, 0))
                if key not in memo:
                    memo[key] = dataset_hard_expect(ds, {(ds, u): y for u, y in kd}, alloc.get(ds, 0))
                vals[ds] = memo[key]
            p18 += p * vals["FD002"][1] * vals["FD004"][1]
            exph += p * (vals["FD002"][0] + vals["FD004"][0])
    return {"plan_P18": p18, "plan_E_hard_correct": exph}


if __name__ == "__main__":
    out = {"note": "public-only planning; model = independent Bernoulli(prob_full); planning truth K>cap under model",
           "cap": cap, "plans": {}}
    P = out["plans"]
    P["anchors_even_split(V1-like)"] = run_plan(True, [])
    for a in range(0, 9):
        P[f"anchors_fixed_split_FD002={a}_FD004={8-a}"] = run_plan(True, [], {"first": "FD002", "n_first": a})
    for c in range(1, 9):
        P[f"anchors_confirmFD004_cmax{c}_even"] = run_plan(True, [("FD004", c)])
    for c in range(1, 9):
        P[f"anchors_confirmFD002_cmax{c}_even"] = run_plan(True, [("FD002", c)])
    P["noanchor_even_split"] = run_plan(False, [])
    for k, v in P.items():
        print(k, {a: round(b, 4) for a, b in v.items()}, flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
