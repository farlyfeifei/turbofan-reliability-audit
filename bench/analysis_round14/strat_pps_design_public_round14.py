"""Round-14 PUBLIC-ONLY design calculation (new file). Reads only public/ files (scenario table, prob_full); no labels.
Follows analysis_round14/选择规则_轮14_预设.md (stratified PPS: strata A = shared, B = exclusive within the drop_s11
frame after the V1 anchor; independent sequential PPS without replacement within each stratum; statistic f = total
failures in the sample; exact design-based test p = max over H0 failure sets of P(f* >= f_obs)).
Planning model identical to rounds 9-13 (conditional on both anchors returning 0; Y ~ independent Bernoulli(prob_full)).
"""
import csv, itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "public"
ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}
ANCH = {"FD002": 62, "FD004": 67}
N = 4
CS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
GS = [round(0.25 * i, 2) for i in range(0, 17)]
Q4 = {"FD002": (0.8, 1.35), "FD004": (0.8, 2.30)}
Q5 = {"FD002": (0.6, 3.15), "FD004": (0.75, 3.15)}

scen = json.loads((PUB / "scenarios_public.json").read_text())
lost = {(s["dataset"], s["scenario_id"]): sorted(int(u) for u in s["lost_alarm_units"]) for s in scen}
pf = {(r["dataset"], int(r["unit"])): float(r["prob_full"]) for r in csv.DictReader(open(PUB / "alarm_diff_table.csv"))}


def strata_after_anchor(ds):
    fr = [u for u in lost[(ds, "drop_s11")] if u != ANCH[ds]]
    ids = [s for s in lost if s[0] == ds and s[1] != "drop_s11"]
    A = [u for u in fr if any(u in lost[s] for s in ids)]
    B = [u for u in fr if u not in A]
    return fr, A, B


def pb(ps):
    d = np.array([1.0])
    for p in ps:
        nd = np.zeros(len(d) + 1); nd[:-1] += d * (1 - p); nd[1:] += d * p; d = nd
    return d


def tail_ge_pb(dist, m):
    if m <= 0: return 1.0
    return float(dist[m:].sum()) if m < len(dist) else 0.0


def subset_probs(weights, n):
    """Design probability of each n-subset (tuple of local indices) under sequential PPS without replacement."""
    M = len(weights)
    w = np.asarray(weights, float)
    if n == 0:
        return {(): 1.0}
    out = {}
    for perm in itertools.permutations(range(M), n):
        p = 1.0; rem = w.sum(); used = 0.0
        for i in perm:
            p *= w[i] / (rem - used); used += w[i]
        key = tuple(sorted(perm))
        out[key] = out.get(key, 0.0) + p
    return out


def size_w(p, c, g):
    return min(p, c) ** g


def evaluate_design(ds, samples):
    """samples: list of (units tuple, design prob)."""
    fr, _, _ = strata_after_anchor(ds)
    idx = {u: i for i, u in enumerate(fr)}
    M = len(fr)
    c = CAP[ds]
    keys = [tuple(s) for s, _ in samples]
    probs = np.array([p for _, p in samples])
    S = np.zeros((len(keys), M))
    for r, k in enumerate(keys):
        for u in k: S[r, idx[u]] = 1.0
    h0 = [s for k in range(0, c + 1) for s in itertools.combinations(range(M), k)]
    A = np.zeros((M, len(h0)))
    for j, s in enumerate(h0):
        for i in s: A[i, j] = 1.0
    F = np.rint(S @ A).astype(int)
    n = max(len(k) for k in keys)
    maxp = {f: float((probs[:, None] * (F >= f)).sum(axis=0).max()) for f in range(n + 1)}
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    p_correct = 0.0
    for r, k in enumerate(keys):
        rest = [u for u in fr if u not in k]
        drest = pb([pf[(ds, u)] for u in rest])
        m = len(k)
        for ys in itertools.product((0, 1), repeat=m):
            wt = probs[r]
            for u, y in zip(k, ys):
                wt *= pf[(ds, u)] if y == 1 else 1 - pf[(ds, u)]
            f = sum(ys)
            pt = tail_ge_pb(drest, CAP[ds] - f + 1)
            if f > CAP[ds] or f in rej:
                p_correct += wt * pt
    return {"rejection_region_f": rej, "max_p_by_f": {str(f): v for f, v in maxp.items()},
            "plan_P_correct": float(p_correct), "n_samples": len(keys), "prob_sum": float(probs.sum())}


def unstrat_samples(ds, c, g):
    fr, _, _ = strata_after_anchor(ds)
    sp = subset_probs([size_w(pf[(ds, u)], c, g) for u in fr], N)
    return [(tuple(fr[i] for i in k), p) for k, p in sp.items()]


def strat_samples(ds, nA, cA, gA, cB, gB):
    _, A, B = strata_after_anchor(ds)
    nB = N - nA
    if nA > len(A) or nB > len(B):
        return None
    pa = subset_probs([size_w(pf[(ds, u)], cA, gA) for u in A], nA)
    pb_ = subset_probs([size_w(pf[(ds, u)], cB, gB) for u in B], nB)
    out = []
    for ka, p1 in pa.items():
        for kb, p2 in pb_.items():
            out.append((tuple(sorted([A[i] for i in ka] + [B[i] for i in kb])), p1 * p2))
    return out


def job(args):
    ds, nA, cA, gA, cB, gB = args
    s = strat_samples(ds, nA, cA, gA, cB, gB)
    r = evaluate_design(ds, s)
    return ds, {"n_A": nA, "n_B": N - nA, "A": {"c": cA, "gamma": gA}, "B": {"c": cB, "gamma": gB}, **r}


if __name__ == "__main__":
    t0 = time.time()
    res = {"note": __doc__, "strata": {}}
    for ds in ["FD002", "FD004"]:
        fr, A, B = strata_after_anchor(ds)
        res["strata"][ds] = {"frame": fr, "A": A, "B": B}
        print(ds, "frame", len(fr), "A", A, "B", len(B), flush=True)
    # reference checks: unstratified Q4 / Q5 scales, and stratified SRS with n_A = 1 (should match S1 design family)
    ref = {}
    for ds in ["FD002", "FD004"]:
        for nm, (c, g) in [("Q4", Q4[ds]), ("Q5", Q5[ds])]:
            ref[f"{ds}|{nm}"] = evaluate_design(ds, unstrat_samples(ds, c, g))
            print("ref", ds, nm, ref[f"{ds}|{nm}"]["plan_P_correct"], ref[f"{ds}|{nm}"]["rejection_region_f"], "%.0fs" % (time.time() - t0), flush=True)
    res["reference_unstratified"] = ref
    jobs = []
    for ds in ["FD002", "FD004"]:
        for nA in [0, 1, 2, 3]:
            gAs = GS if nA > 0 else [0.0]
            cAs = CS if nA > 0 else [1.0]
            for cA in cAs:
                for gA in gAs:
                    for cB in CS:
                        for gB in GS:
                            jobs.append((ds, nA, cA, gA, cB, gB))
    print("n_jobs", len(jobs), flush=True)
    rows = {"FD002": [], "FD004": []}
    with Pool(3) as pool:
        for i, (ds, r) in enumerate(pool.imap_unordered(job, jobs, chunksize=20)):
            rows[ds].append(r)
            if (i + 1) % 2000 == 0:
                print("done", i + 1, "%.0fs" % (time.time() - t0), flush=True)
    res["candidates"] = rows
    sel = {}
    for ds in ["FD002", "FD004"]:
        best = max(rows[ds], key=lambda r: (round(r["plan_P_correct"], 12), -r["n_A"], r["B"]["c"], -r["B"]["gamma"], r["A"]["c"], -r["A"]["gamma"]))
        sel[ds] = best
        top = sorted(rows[ds], key=lambda r: -r["plan_P_correct"])[:10]
        sel[ds + "_top10"] = top
        by_nA = {}
        for nA in [0, 1, 2, 3]:
            xs = [r for r in rows[ds] if r["n_A"] == nA]
            by_nA[str(nA)] = max(xs, key=lambda r: r["plan_P_correct"]) if xs else None
        sel[ds + "_best_by_nA"] = by_nA
        print(ds, "selected", json.dumps({k: best[k] for k in ["n_A", "n_B", "A", "B", "plan_P_correct", "rejection_region_f"]}), flush=True)
    res["selected"] = sel
    res["plan_joint_selected"] = sel["FD002"]["plan_P_correct"] * sel["FD004"]["plan_P_correct"]
    out = Path(__file__).with_suffix(".json")
    assert not out.exists()
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("joint", res["plan_joint_selected"], "%.0fs" % (time.time() - t0))
