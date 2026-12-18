"""Round-9 PUBLIC-ONLY design calculation (reads only public/ files; no labels, no frozen truth).

Compares, conditional on both V1 anchors returning 0 (a runtime-observable event; the conditioning itself uses
no hidden outcomes), the following stage-2 designs for the two drop_s11 scenarios with an even split of the
remaining 8 reviews (4 + 4):
  SRS  : simple random sampling without replacement from all unrevealed lost engines of drop_s11 (V1 frame),
         exact hypergeometric test, alpha = 0.05.
  PPS  : sequential probability-proportional-to-size sampling without replacement, size = public prob_full,
         from the same frame; exact design-based test p = max over failure sets A with |A| <= cap (k_prev = 0)
         of P_design(f(S) >= f_obs | A), f = number of sampled engines returning 1; reject if p <= 0.05.
Also reports the same for allocations (n_FD002, n_FD004) other than (4, 4).
Planning power uses Y ~ independent Bernoulli(public prob_full) and planning truth K > cap under that model.
Planning power is NOT a guarantee and is used only for design choice.
"""
import itertools, json, sys
from math import comb
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pps_enum_public_round9 import pf, lost, frame_after_anchor, seq_pps_samples

ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}


def pb(ps):
    d = np.array([1.0])
    for p in ps:
        nd = np.zeros(len(d) + 1); nd[:-1] += d * (1 - p); nd[1:] += d * p; d = nd
    return d


def tail_ge_pb(dist, m):
    if m <= 0: return 1.0
    return float(dist[m:].sum()) if m < len(dist) else 0.0


def design(ds, n, kind):
    fr = frame_after_anchor(ds)
    M = len(fr)
    c = CAP[ds]
    idx = {u: i for i, u in enumerate(fr)}
    if kind == "srs":
        keys = [frozenset(s) for s in itertools.combinations(range(M), n)]
        probs = np.full(len(keys), 1.0 / len(keys))
    else:
        keys, probs = seq_pps_samples([pf[(ds, u)] for u in fr], n)
    # failure sets allowed under H0: K <= c
    h0 = [frozenset(s) for k in range(0, c + 1) for s in itertools.combinations(range(M), k)]
    # p-value for every sample: max over H0 of P(f* >= f_obs)
    pvals = []
    for S in keys:
        f_obs = None
        pvals.append(S)
    # precompute for speed: for each H0 set A, distribution of f
    maxp_by_f = {}
    for A in h0:
        dist = np.zeros(n + 1)
        for S, p in zip(keys, probs):
            dist[len(S & A)] += p
        tail = np.array([dist[f:].sum() for f in range(n + 1)])
        for f in range(n + 1):
            maxp_by_f[f] = max(maxp_by_f.get(f, 0.0), float(tail[f]))
    rej = [f for f in range(n + 1) if maxp_by_f[f] <= ALPHA + 1e-12]
    # planning power: enumerate samples, weight by design prob; for each sample and outcome pattern of sample,
    # compute P(decision correct) under planning model
    p_correct = 0.0
    p_reject = 0.0
    rest_all = None
    for S, p in zip(keys, probs):
        S_units = [fr[i] for i in S]
        rest = [u for i, u in enumerate(fr) if i not in S]
        drest = pb([pf[(ds, u)] for u in rest])
        for ys in itertools.product((0, 1), repeat=n):
            w = p
            for u, y in zip(S_units, ys):
                w *= pf[(ds, u)] if y == 1 else 1 - pf[(ds, u)]
            f = sum(ys)
            # planning P(K > c | sample outcomes) = P(rest failures >= c - f + 1)
            pt = tail_ge_pb(drest, c - f + 1)
            decided_over = (f > c) or (f in rej)
            if decided_over:
                p_correct += w * pt
                p_reject += w
            # decided not-over never happens for drop_s11 with these n
    return {"M": M, "n": n, "max_p_by_f": {str(k): v for k, v in sorted(maxp_by_f.items())},
            "rejection_region_f": rej, "plan_P_reject": p_reject, "plan_P_correct": p_correct}


if __name__ == "__main__":
    res = {"note": "public-only design calculation; conditional on both anchors returning 0; planning model Bernoulli(prob_full)"}
    for ds in ["FD002", "FD004"]:
        for kind in ["srs", "pps"]:
            for n in range(2, 7):
                r = design(ds, n, kind)
                res[f"{ds}|{kind}|n={n}"] = r
                print(ds, kind, n, "rej", r["rejection_region_f"], "plan_P_correct %.4f" % r["plan_P_correct"], flush=True)
    combos = {}
    for kind in ["srs", "pps"]:
        for a in range(2, 7):
            b = 8 - a
            if not 2 <= b <= 6: continue
            v = res[f"FD002|{kind}|n={a}"]["plan_P_correct"] * res[f"FD004|{kind}|n={b}"]["plan_P_correct"]
            combos[f"{kind}|FD002={a}|FD004={b}"] = v
            print(kind, a, b, "plan joint %.4f" % v)
    res["plan_joint_correct_both"] = combos
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
