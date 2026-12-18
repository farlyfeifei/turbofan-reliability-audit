"""Round-9 PUBLIC-ONLY design calculation (reads only public/ files; no labels, no frozen truth).

Sequential PPS without replacement with size measure w_i = prob_full_i ** gamma, gamma in {0, 0.25, 0.5, 1, 2}
(gamma = 0 is SRS). Conditional on both V1 anchors returning 0, frame = unrevealed lost engines of drop_s11,
n = 4 per dataset (even split of the remaining 8).
Exact design-based test: p = max over failure sets A with |A| <= cap - k_prev (k_prev = 0 given anchor 0)
of P_design(f(S) >= f_obs | A); reject if p <= 0.05. Also with k_prev = 1 (anchor returned 1) for reference.
Planning power: Y ~ independent Bernoulli(public prob_full); planning truth = K > cap under that model.
Vectorised over failure sets. Public only; planning power is not a guarantee.
"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pps_enum_public_round9 import pf, frame_after_anchor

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


def pps_design_matrix(weights, n):
    M = len(weights)
    w = np.asarray(weights, float)
    out = {}
    for perm in itertools.permutations(range(M), n):
        p = 1.0; rem = w.sum(); used = 0.0
        for i in perm:
            p *= w[i] / (rem - used); used += w[i]
        key = frozenset(perm)
        out[key] = out.get(key, 0.0) + p
    keys = sorted(out, key=lambda s: sorted(s))
    S = np.zeros((len(keys), M))
    for r, k in enumerate(keys):
        for i in k: S[r, i] = 1.0
    return keys, S, np.array([out[k] for k in keys])


def evaluate(ds, n, gamma, k_prev):
    fr = frame_after_anchor(ds); M = len(fr)
    c = CAP[ds] - k_prev
    w = [pf[(ds, u)] ** gamma for u in fr]
    keys, S, probs = pps_design_matrix(w, n)
    # failure indicator matrix over H0 sets
    h0 = [s for k in range(0, max(c, -1) + 1) for s in itertools.combinations(range(M), k)]
    A = np.zeros((M, len(h0)))
    for j, s in enumerate(h0):
        for i in s: A[i, j] = 1.0
    F = (S @ A).astype(int)  # samples x H0 sets : f
    maxp = {}
    for f in range(n + 1):
        if len(h0) == 0:
            maxp[f] = 0.0; continue
        tail = (probs[:, None] * (F >= f)).sum(axis=0)
        maxp[f] = float(tail.max())
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    p_correct = 0.0; p_reject = 0.0
    for r, Sk in enumerate(keys):
        units = [fr[i] for i in Sk]
        rest = [u for i, u in enumerate(fr) if i not in Sk]
        drest = pb([pf[(ds, u)] for u in rest])
        for ys in itertools.product((0, 1), repeat=n):
            wt = probs[r]
            for u, y in zip(units, ys):
                wt *= pf[(ds, u)] if y == 1 else 1 - pf[(ds, u)]
            f = sum(ys)
            k11 = k_prev + f
            pt = tail_ge_pb(drest, CAP[ds] - k11 + 1)
            if k11 > CAP[ds] or f in rej:
                p_correct += wt * pt; p_reject += wt
    return {"M": M, "n": n, "gamma": gamma, "k_prev": k_prev, "n_H0_sets": len(h0),
            "max_p_by_f": {str(k): v for k, v in maxp.items()}, "rejection_region_f": rej,
            "plan_P_reject": p_reject, "plan_P_correct": p_correct}


if __name__ == "__main__":
    t0 = time.time()
    res = {"note": "public-only; conditional on both anchors returning 0 unless k_prev=1; planning model Bernoulli(prob_full)"}
    for k_prev in (0, 1):
        for ds in ["FD002", "FD004"]:
            for n in (3, 4, 5):
                for gamma in (0, 0.25, 0.5, 1, 2):
                    r = evaluate(ds, n, gamma, k_prev)
                    res[f"kprev={k_prev}|{ds}|n={n}|gamma={gamma}"] = r
                    print(f"kprev={k_prev}", ds, "n", n, "gamma", gamma, "rej", r["rejection_region_f"],
                          "plan_P_correct %.4f" % r["plan_P_correct"], "%.0fs" % (time.time() - t0), flush=True)
    joint = {}
    for k_prev in (0, 1):
        for gamma in (0, 0.25, 0.5, 1, 2):
            joint[f"kprev={k_prev}|gamma={gamma}|4+4"] = res[f"kprev={k_prev}|FD002|n=4|gamma={gamma}"]["plan_P_correct"] * \
                res[f"kprev={k_prev}|FD004|n=4|gamma={gamma}"]["plan_P_correct"]
    res["plan_joint_correct_both"] = joint
    for k, v in joint.items(): print(k, round(v, 4))
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
