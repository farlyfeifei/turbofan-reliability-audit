"""Round-12 PUBLIC-ONLY design calculation (reads only public/ files; no labels, no frozen truth).
Alternative size measures for sequential PPS without replacement on the V1 frame (conditional on both anchors
returning 0, n = 4 per dataset), compared with the round-11 design Q3 (power size, FD002 gamma 0.65, FD004 1.25).

Families (per dataset):
  power : w = prob_full ** gamma                       (reference; round 9-11)
  rank  : w = r_i ** beta, r_i = rank of prob_full within the frame (1 = smallest; ties get average rank)
  trunc : w = min(prob_full, c) ** gamma, c in {0.8, 0.9}
Same exact design-based test as round 9, recomputed for each size measure.
Planning model: Y ~ independent Bernoulli(public prob_full); planning truth = K > cap. Planning power is not a guarantee.
Selection rule (fixed here, before preregistration text): for each dataset choose the candidate with the largest
planning P(drop_s11 correctly judged 超限); ties -> Q3's power size first, then by family order power, rank, trunc.
"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis_round9"))
from pps_gamma_public_round9 import pb, tail_ge_pb, pps_design_matrix, pf, frame_after_anchor

ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}
Q3 = {"FD002": 0.65, "FD004": 1.25}


def avg_ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def evaluate_w(ds, n, w, k_prev=0):
    fr = frame_after_anchor(ds)
    c = CAP[ds] - k_prev
    keys, S, probs = pps_design_matrix(w, n)
    h0 = [s for k in range(0, max(c, -1) + 1) for s in itertools.combinations(range(len(fr)), k)]
    A = np.zeros((len(fr), len(h0)))
    for j, s in enumerate(h0):
        for i in s: A[i, j] = 1.0
    F = (S @ A).astype(int)
    maxp = {f: float((probs[:, None] * (F >= f)).sum(axis=0).max()) for f in range(n + 1)}
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    p_correct = 0.0
    for r, Sk in enumerate(keys):
        units = [fr[i] for i in Sk]
        rest = [u for i, u in enumerate(fr) if i not in Sk]
        drest = pb([pf[(ds, u)] for u in rest])
        for ys in itertools.product((0, 1), repeat=n):
            wt = probs[r]
            for u, y in zip(units, ys):
                wt *= pf[(ds, u)] if y == 1 else 1 - pf[(ds, u)]
            f = sum(ys); k11 = k_prev + f
            pt = tail_ge_pb(drest, CAP[ds] - k11 + 1)
            if k11 > CAP[ds] or f in rej:
                p_correct += wt * pt
    return {"rejection_region_f": rej, "max_p_f3": maxp.get(3), "plan_P_correct": float(p_correct)}


def candidates(ds):
    fr = frame_after_anchor(ds)
    p = [pf[(ds, u)] for u in fr]
    out = []
    for g in [round(0.05 * i, 2) for i in range(0, 61)]:
        out.append(("power", {"gamma": g}, [x ** g for x in p]))
    for b in [round(0.25 * i, 2) for i in range(0, 25)]:
        rk = avg_ranks(p)
        out.append(("rank", {"beta": b}, [x ** b for x in rk]))
    for c in (0.8, 0.9):
        for g in [round(0.05 * i, 2) for i in range(0, 61)]:
            out.append(("trunc", {"c": c, "gamma": g}, [min(x, c) ** g for x in p]))
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = {"note": "public-only; conditional on both anchors returning 0; n=4 per dataset"}
    sel = {}
    for ds in ["FD002", "FD004"]:
        rows = []
        for fam, par, w in candidates(ds):
            r = evaluate_w(ds, 4, w)
            key = f"{ds}|{fam}|{json.dumps(par, sort_keys=True)}"
            res[key] = {"family": fam, "params": par, **r}
            rows.append((fam, par, r))
        order = {"power": 0, "rank": 1, "trunc": 2}
        def score(x):
            fam, par, r = x
            is_q3 = fam == "power" and par.get("gamma") == Q3[ds]
            return (round(r["plan_P_correct"], 12), is_q3, -order[fam])
        best = max(rows, key=score)
        q3 = [x for x in rows if x[0] == "power" and x[1].get("gamma") == Q3[ds]][0]
        sel[ds] = {"family": best[0], "params": best[1], "plan_P_correct": best[2]["plan_P_correct"], "rejection_region_f": best[2]["rejection_region_f"],
                   "Q3_plan_P_correct": q3[2]["plan_P_correct"]}
        fam_best = {}
        for fam in ["power", "rank", "trunc"]:
            b = max([x for x in rows if x[0] == fam], key=lambda x: x[2]["plan_P_correct"])
            fam_best[fam] = {"params": b[1], "plan_P_correct": b[2]["plan_P_correct"], "rejection_region_f": b[2]["rejection_region_f"]}
        sel[ds]["best_by_family"] = fam_best
        print(ds, json.dumps(sel[ds]), "%.0fs" % (time.time() - t0), flush=True)
    res["selected"] = sel
    res["plan_joint_selected"] = sel["FD002"]["plan_P_correct"] * sel["FD004"]["plan_P_correct"]
    res["plan_joint_Q3"] = sel["FD002"]["Q3_plan_P_correct"] * sel["FD004"]["Q3_plan_P_correct"]
    print("joint selected", res["plan_joint_selected"], "joint Q3", res["plan_joint_Q3"])
    out = Path(__file__).with_suffix(".json")
    assert not out.exists()
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
