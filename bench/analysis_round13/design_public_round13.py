"""Round-13 PUBLIC-ONLY design calculation (reads only public/ files; no labels, no frozen truth). New file.

Directions explored before round-13 preregistration:
 (a) budget split between the two drop_s11 after the V1 anchors (remaining 8): (n_FD002, n_FD004) in
     {(2,6),(3,5),(4,4),(5,3),(6,2)}; Q4 split is (4,4).
 (b) truncated-size family with finer truncation points c in {0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95}
     (round 12 only compared c in {0.8, 0.9}), gamma in {0.00, 0.05, ..., 4.00}; plus Q4 itself.
 (c) size logistic: w = 1 / (1 + exp(-a * (prob_full - b))), a in {2, 5, 10, 20}, b in {0.3, 0.4, ..., 0.9}.
Conditional on both anchors returning 0. Same exact design-based test as rounds 9-12, recomputed for each size and n.
Planning model: Y ~ independent Bernoulli(public prob_full); planning truth = K > cap. Planning power is not a guarantee.
Metric for a split: joint planning probability that BOTH drop_s11 are correctly judged 超限 (product over datasets),
which equals planning P(all 18 correct) when both anchors return 0 (other scenarios are then decided conservatively).
"""
import itertools, json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis_round12"))
from size_family_public_round12 import evaluate_w, frame_after_anchor, pf

Q4 = {"FD002": (0.8, 1.35), "FD004": (0.8, 2.30)}
SPLITS = [(2, 6), (3, 5), (4, 4), (5, 3), (6, 2)]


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
        for fam, par, w in candidates(ds):
            for n in range(2, 7):
                r = evaluate_w(ds, n, w)
                key = f"{ds}|n={n}|{fam}|{json.dumps(par, sort_keys=True)}"
                res[key] = {"family": fam, "params": par, "n": n, **r}
                table[(ds, n, fam, json.dumps(par, sort_keys=True))] = r
        print(ds, "done", "%.0fs" % (time.time() - t0), flush=True)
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
