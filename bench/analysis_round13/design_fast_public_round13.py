"""Round-13 PUBLIC-ONLY design calculation, fast version (new file; reads only public/ files via the round-9 helpers).
Replaces design_public_round13.py, which enumerated ordered permutations (infeasible for n = 5, 6) and was stopped
before producing output. Subset probabilities are computed with the subset dynamic program of agents.r9_common
(same design: sequential PPS without replacement). Same candidates, splits and planning model as design_public_round13.py.

 (a) budget split between the two drop_s11 after the V1 anchors (remaining 8): (n_FD002, n_FD004) in
     {(2,6),(3,5),(4,4),(5,3),(6,2)}; Q4 split is (4,4).
 (b) truncated-size family with finer truncation points c in {0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95},
     gamma in {0.00, 0.05, ..., 4.00}; plus Q4 itself.
 (c) size logistic: w = 1 / (1 + exp(-a * (prob_full - b))), a in {2, 5, 10, 20}, b in {0.3, 0.4, ..., 0.9}.
Conditional on both anchors returning 0. Same exact design-based test as rounds 9-12, recomputed for each size and n.
Planning model: Y ~ independent Bernoulli(public prob_full); planning truth = K > cap. Planning power is not a guarantee.
Metric for a split: joint planning probability that BOTH drop_s11 are correctly judged 超限.
"""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis_round12")); sys.path.insert(0, str(ROOT / "analysis_round9"))
from agents.r9_common import subset_probabilities
from size_family_public_round12 import frame_after_anchor, pf
from pps_gamma_public_round9 import pb, tail_ge_pb

ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}
Q4 = {"FD002": (0.8, 1.35), "FD004": (0.8, 2.30)}
SPLITS = [(2, 6), (3, 5), (4, 4), (5, 3), (6, 2)]


def evaluate_w(ds, n, w, k_prev=0):
    fr = frame_after_anchor(ds); M = len(fr)
    c = CAP[ds] - k_prev
    pr = subset_probabilities(list(w), n)
    masks = list(pr); probs = np.array([pr[m] for m in masks])
    S = np.array([[(m >> i) & 1 for i in range(M)] for m in masks], dtype=float)
    h0 = [s for k in range(0, max(c, -1) + 1) for s in itertools.combinations(range(M), k)]
    A = np.zeros((M, len(h0)))
    for j, s in enumerate(h0):
        for i in s: A[i, j] = 1.0
    F = (S @ A).astype(int)
    maxp = {f: float((probs[:, None] * (F >= f)).sum(axis=0).max()) for f in range(n + 1)}
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    p_correct = 0.0
    pfr = [pf[(ds, u)] for u in fr]
    for r, m in enumerate(masks):
        idx = [i for i in range(M) if (m >> i) & 1]
        rest = [i for i in range(M) if not (m >> i) & 1]
        drest = pb([pfr[i] for i in rest])
        for ys in itertools.product((0, 1), repeat=n):
            wt = probs[r]
            for i, y in zip(idx, ys):
                wt *= pfr[i] if y == 1 else 1 - pfr[i]
            f = sum(ys); k11 = k_prev + f
            pt = tail_ge_pb(drest, CAP[ds] - k11 + 1)
            if k11 > CAP[ds] or f in rej:
                p_correct += wt * pt
    return {"rejection_region_f": rej, "max_p_by_f": {str(f): maxp[f] for f in range(n + 1)}, "plan_P_correct": float(p_correct)}


def candidates(ds):
    fr = frame_after_anchor(ds)
    p = [pf[(ds, u)] for u in fr]
    out = []
    c4, g4 = Q4[ds]
    out.append(("Q4", {"c": c4, "gamma": g4}, [min(x, c4) ** g4 for x in p]))
    for c in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        for g in [round(0.05 * i, 2) for i in range(0, 81)]:
            out.append(("trunc", {"c": c, "gamma": g}, [min(x, c) ** g for x in p]))
    for a in (2, 5, 10, 20):
        for b in [round(0.1 * i, 1) for i in range(3, 10)]:
            out.append(("logistic", {"a": a, "b": b}, [1 / (1 + math.exp(-a * (x - b))) for x in p]))
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = {"note": __doc__}
    table = {}
    # sanity: reproduce round-12 Q4 planning values at n = 4
    for ds in ["FD002", "FD004"]:
        for n in range(2, 7):
            for fam, par, w in candidates(ds):
                r = evaluate_w(ds, n, w)
                key = (ds, n, fam, json.dumps(par, sort_keys=True))
                table[key] = r
                res["|".join(map(str, key))] = {"family": fam, "params": par, "n": n, **r}
            print(ds, n, "done", "%.0fs" % (time.time() - t0), flush=True)
    summary = {}
    for n2, n4 in SPLITS:
        row = {"split": [n2, n4]}
        q4 = table[("FD002", n2, "Q4", json.dumps({"c": 0.8, "gamma": 1.35}, sort_keys=True))]["plan_P_correct"] * \
             table[("FD004", n4, "Q4", json.dumps({"c": 0.8, "gamma": 2.3}, sort_keys=True))]["plan_P_correct"]
        row["Q4_size_joint"] = q4
        best = {}
        for ds, n in [("FD002", n2), ("FD004", n4)]:
            xs = [(k, v) for k, v in table.items() if k[0] == ds and k[1] == n]
            k, v = max(xs, key=lambda kv: (round(kv[1]["plan_P_correct"], 12), kv[0][2] == "Q4"))
            best[ds] = {"family": k[2], "params": json.loads(k[3]), "plan_P_correct": v["plan_P_correct"], "rejection_region_f": v["rejection_region_f"]}
        row["best_per_dataset"] = best
        row["best_joint"] = best["FD002"]["plan_P_correct"] * best["FD004"]["plan_P_correct"]
        summary[f"{n2}-{n4}"] = row
        print(json.dumps(row, ensure_ascii=False), flush=True)
    res["summary_by_split"] = summary
    out = Path(__file__).with_suffix(".json")
    assert not out.exists()
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
