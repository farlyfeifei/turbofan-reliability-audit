#!/usr/bin/env python3
"""Round-15 PUBLIC-ONLY anchor-arrangement design calculation (new directory, new file).
Reads only public/scenarios_public.json and public/alarm_diff_table.csv (public prob_full). No labels, no frozen truth.

Question: the anchor phase of V1/Q1-Q5 reviews, per dataset, the drop_s20 lost-alarm engine serving most scenarios
(FD002 62, FD004 67). Both anchors happen to be drop_s11 engines as well. Here we evaluate, under the public planning
model Y ~ independent Bernoulli(public prob_full), every deterministic choice of the two anchors (any lost-alarm engine
of the dataset's drop_s20), keeping the rest of Q4 / Q5 unchanged:
  anchors -> remaining budget split equally between still conservative-undecided drop_s11 (FD002 gets ceil(r/2))
  -> sequential PPS without replacement on the drop_s11 engines not yet reviewed -> conservative decisions, and the exact
  design-based PPS test (alpha = 0.05, same size measure, using k_prev = revealed failures that belong to drop_s11)
  may turn 证据不足 into 超限 for drop_s11.
Metrics per dataset (planning model): P(drop_s11 correct definite) and P(all 9 scenarios of the dataset correct definite);
joint P(all 18 correct) = product over datasets (datasets independent under the planning model and sampled independently).
Computation is exact under the independent planning model: anchor outcomes enumerated; all n-subsets enumerated with
their design probabilities; outcomes of engines outside anchors and outside the drop_s11 frame enumerated; drop_s11 frame
outcomes handled through Poisson-binomial distributions of counts in scenario-specific groups.
Size measures: Q5 (FD002 trunc c=0.6 gamma 3.15; FD004 trunc c=0.75 gamma 3.15) and Q4 (trunc c=0.8; FD002 1.35, FD004 2.30).
"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.r9_common import subset_probabilities

ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}
SIZES = {
    "Q5": {"FD002": (0.6, 3.15), "FD004": (0.75, 3.15)},
    "Q4": {"FD002": (0.8, 1.35), "FD004": (0.8, 2.30)},
}
ANCH_CANDS = {"FD002": [41, 43, 62, 99, 146, 158], "FD004": [67, 111, 121, 159, 224]}
V1_ANCH = {"FD002": 62, "FD004": 67}

import csv
scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
pf = {(r["dataset"], int(r["unit"])): float(r["prob_full"]) for r in csv.DictReader(open(ROOT / "public/alarm_diff_table.csv"))}
lost = {(s["dataset"], s["scenario_id"]): sorted(s["lost_alarm_units"]) for s in scen}


def size(kind, ds, p):
    c, g = SIZES[kind][ds]
    return min(p, c) ** g


def pb_groups(assign, probs, ngrp):
    """Distribution over count vectors (base n+1 digits) of groups; assign[i] = group of engine i or -1 if ignored."""
    dist = {(0,) * ngrp: 1.0}
    for g, p in zip(assign, probs):
        if g < 0:
            continue
        nd = {}
        for k, v in dist.items():
            nd[k] = nd.get(k, 0.0) + v * (1 - p)
            k2 = list(k); k2[g] += 1; k2 = tuple(k2)
            nd[k2] = nd.get(k2, 0.0) + v * p
        dist = nd
    return dist


_TEST_CACHE = {}


def maxp_by_f(kind, ds, frame, n, k_prev):
    key = (kind, ds, tuple(frame), n, k_prev)
    if key in _TEST_CACHE:
        return _TEST_CACHE[key]
    w = [size(kind, ds, pf[(ds, u)]) for u in frame]
    pr = subset_probabilities(w, n)
    masks = list(pr)
    c = CAP[ds] - k_prev
    M = len(frame)
    maxp = {f: 0.0 for f in range(n + 1)}
    if c < 0:
        maxp = {f: 0.0 for f in range(n + 1)}
    else:
        for kk in range(0, min(c, M) + 1):
            for A in itertools.combinations(range(M), kk):
                am = 0
                for i in A:
                    am |= 1 << i
                for f in range(n + 1):
                    t = sum(pr[m] for m in masks if bin(m & am).count("1") >= f)
                    if t > maxp[f]:
                        maxp[f] = t
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    out = (pr, maxp, rej)
    _TEST_CACHE[key] = out
    return out


def allocation(anchors, known):
    targets = []
    for d in ["FD002", "FD004"]:
        L = lost[(d, "drop_s11")]
        kk = sum(known[u] for u in L if u in known)
        un = sum(1 for u in L if u not in known)
        und = not (kk > CAP[d] or kk + un <= CAP[d])
        cands = [x for x in L if x not in known]
        if und and cands:
            targets.append(d)
    r = 10 - len(anchors_reviewed(anchors))
    alloc = {"FD002": 0, "FD004": 0}
    if len(targets) == 2:
        alloc["FD002"] = -(-r // 2); alloc["FD004"] = r - (-(-r // 2))
    elif len(targets) == 1:
        alloc[targets[0]] = r
    return alloc


def anchors_reviewed(anchors):
    # anchor_phase reviews one engine per dataset (drop_s20 undecided before any review: always true here)
    return [anchors["FD002"], anchors["FD004"]]


def evaluate_dataset(ds, anchors, kind):
    keys = [k for k in lost if k[0] == ds]
    rev = anchors_reviewed(anchors)
    rev_units = sorted(set(rev))
    s11 = lost[(ds, "drop_s11")]
    res = {"P_s11_correct": 0.0, "P_all_correct": 0.0, "patterns": []}
    for pattern in itertools.product([0, 1], repeat=len(rev_units)):
        known = dict(zip(rev_units, pattern))
        p_pat = 1.0
        for d in ["FD002", "FD004"]:
            u = anchors[d]; q = pf[(d, u)]
            p_pat *= q if known[u] == 1 else 1 - q
        alloc = allocation(anchors, known)
        n = alloc[ds]
        frame = sorted(u for u in s11 if u not in known)
        k_prev = sum(known[u] for u in s11 if u in known)
        extras = sorted({u for k in keys for u in lost[k]} - set(s11) - set(known))
        p_s11 = 0.0; p_all = 0.0
        if n > 0:
            pr, maxp, rej = maxp_by_f(kind, ds, frame, n, k_prev)
        else:
            pr, maxp, rej = {0: 1.0}, {}, []
        M = len(frame)
        idx = {u: i for i, u in enumerate(frame)}
        for mask, pS in pr.items():
            S = [frame[i] for i in range(M) if (mask >> i) & 1]
            R = [u for u in frame if u not in S]
            for ex_pat in itertools.product([0, 1], repeat=len(extras)):
                p_ex = 1.0
                for u, y in zip(extras, ex_pat):
                    q = pf[(ds, u)]; p_ex *= q if y == 1 else 1 - q
                exk = dict(zip(extras, ex_pat))
                # groups among S and among R: per scenario membership pattern
                def grouping(units):
                    groups = {}
                    assign = []
                    for u in units:
                        sig = tuple(1 if u in lost[k] else 0 for k in keys)
                        if sig not in groups:
                            groups[sig] = len(groups)
                        assign.append(groups[sig])
                    return groups, assign
                gS, aS = grouping(S)
                gR, aR = grouping(R)
                dS = pb_groups(aS, [pf[(ds, u)] for u in S], len(gS))
                dR = pb_groups(aR, [pf[(ds, u)] for u in R], len(gR))
                for cS, pA in dS.items():
                    yS = None
                    f = None
                    for cR, pB in dR.items():
                        # scenario counts
                        ok_all = True; ok_s11 = False
                        for k in keys:
                            L = lost[k]
                            k_known = sum(known[u] for u in L if u in known) + sum(cS[gS[sig]] for sig, gS_ in [(sig, gS) for sig in gS] if sig[keys.index(k)] == 1)
                            un = sum(1 for u in L if u in R) + sum(1 for u in L if u in extras and False)
                            # unknown = in L, not known (anchors), not in S
                            un = sum(1 for u in L if u not in known and u not in S)
                            cons = "超限" if k_known > CAP[ds] else ("未超限" if k_known + un <= CAP[ds] else "证据不足")
                            dd = cons
                            if k == (ds, "drop_s11") and cons == "证据不足" and n > 0:
                                fs = sum(cS[g] for sig, g in gS.items())  # all sampled engines are in drop_s11
                                if fs in rej:
                                    dd = "超限"
                            K_true = sum(known[u] for u in L if u in known) + k_known - sum(known[u] for u in L if u in known) \
                                + sum(cR[gR[sig]] for sig in gR if sig[keys.index(k)] == 1) + sum(exk[u] for u in L if u in exk)
                            t = "超限" if K_true > CAP[ds] else "未超限"
                            good = dd in ("超限", "未超限") and dd == t
                            if k == (ds, "drop_s11"):
                                ok_s11 = good
                            if not good:
                                ok_all = False
                        w = p_pat * pS * p_ex * pA * pB
                        if ok_s11:
                            p_s11 += w
                        if ok_all:
                            p_all += w
        res["P_s11_correct"] += p_s11
        res["P_all_correct"] += p_all
        res["patterns"].append({"anchor_outcomes": {str(u): known[u] for u in rev_units}, "p": p_pat, "n": n,
                                "frame_M": M, "k_prev": k_prev, "rejection_region_f": rej,
                                "max_p_by_f": {str(f): v for f, v in maxp.items()}})
    return res


if __name__ == "__main__":
    t0 = time.time()
    out = {"note": __doc__, "results": {}}
    anchors0 = dict(V1_ANCH)
    for kind in ["Q5", "Q4"]:
        for ds in ["FD002", "FD004"]:
            r = evaluate_dataset(ds, anchors0, kind)
            print(kind, ds, "V1 anchors", r["P_s11_correct"], r["P_all_correct"], round(time.time() - t0, 1), flush=True)
