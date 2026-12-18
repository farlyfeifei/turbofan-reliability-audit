"""Round-13 PUBLIC-ONLY design calculation, vectorised chunked version 3c (new file; rest distribution sized M-n+1; maxp via matrix-vector product; planning sum vectorised over subsets; reads only public/ files via round-9 helpers).
Same candidates, splits, test and planning model as design_fast_public_round13.py / design_public_round13.py; only the
computation is reorganised (H0 sets processed in chunks of 400 to bound memory; an earlier n=6 test ran out of memory): planning P(correct) is summed over the Poisson-binomial distribution of f within each
sample composition instead of enumerating 2^n outcome patterns. Checked against round-12 values at n = 4.
History: design_public_round13.py (ordered permutations) was stopped before any output; design_fast_public_round13.py
(subset DP, outcome enumeration) was stopped after FD002 n = 2, 3 because n = 5, 6 would take hours.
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
    masks = np.array(list(pr), dtype=np.int64); probs = np.array([pr[int(m)] for m in masks])
    bits = ((masks[:, None] >> np.arange(M)[None, :]) & 1).astype(np.float32)
    h0 = [s for k in range(0, max(c, -1) + 1) for s in itertools.combinations(range(M), k)]
    maxp = {f: 0.0 for f in range(n + 1)}
    CH = 400
    for j0 in range(0, len(h0), CH):
        chunk = h0[j0:j0 + CH]
        A = np.zeros((M, len(chunk)), dtype=np.float32)
        for j, s in enumerate(chunk):
            for i in s: A[i, j] = 1.0
        F = np.rint(bits @ A).astype(int)
        for f in range(n + 1):
            maxp[f] = max(maxp[f], float((probs @ (F >= f)).max()))
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    pfr = np.array([pf[(ds, u)] for u in fr])
    bitsb = bits.astype(bool)
    # vectorised Poisson-binomial over all subsets: distribution of f in the sample, and of failures in the rest
    def pb_rows(sel):
        D = np.zeros((len(masks), n + 1)); D[:, 0] = 1.0
        for i in range(M):
            s = sel[:, i]
            if not s.any():
                continue
            sh = np.zeros_like(D); sh[:, 1:] = D[:, :-1]
            Dn = D * (1 - pfr[i]) + sh * pfr[i]
            D = np.where(s[:, None], Dn, D)
        return D
    Din = pb_rows(bitsb)
    def pb_rows_rest(sel):
        Dd = np.zeros((len(masks), M - n + 1)); Dd[:, 0] = 1.0
        for i in range(M):
            s = sel[:, i]
            if not s.any():
                continue
            sh = np.zeros_like(Dd); sh[:, 1:] = Dd[:, :-1]
            Dn = Dd * (1 - pfr[i]) + sh * pfr[i]
            Dd = np.where(s[:, None], Dn, Dd)
        return Dd
    Drest = pb_rows_rest(~bitsb)
    coef = np.zeros((len(masks), n + 1))
    for f in range(n + 1):
        k11 = k_prev + f
        if k11 > CAP[ds] or f in rej:
            m = CAP[ds] - k11 + 1
            if m <= 0:
                coef[:, f] = 1.0
            else:
                coef[:, f] = Drest[:, m:].sum(axis=1) if m < Drest.shape[1] else 0.0
    p_correct = float((probs * (Din * coef).sum(axis=1)).sum())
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
    for ds in ["FD002", "FD004"]:
        for n in range(2, 7):
            for fam, par, w in candidates(ds):
                r = evaluate_w(ds, n, w)
                key = (ds, n, fam, json.dumps(par, sort_keys=True))
                table[key] = r
                res["|".join(map(str, key))] = {"family": fam, "params": par, "n": n, **r}
            print(ds, n, "done", "%.0fs" % (time.time() - t0), flush=True)
    chk = {ds: table[(ds, 4, "Q4", json.dumps({"c": Q4[ds][0], "gamma": Q4[ds][1]}, sort_keys=True))]["plan_P_correct"] for ds in Q4}
    res["check_Q4_n4"] = chk
    print("check Q4 n=4", chk, flush=True)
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
