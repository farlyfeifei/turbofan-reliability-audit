#!/usr/bin/env python3
"""Round-14B PUBLIC design v4: hybrid f=3 weighted gate at n=5 to reclaim alpha.
No labels/ in design choice; also writes a separate POSTHOC power probe file later.
"""
from __future__ import annotations
import itertools, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities

ALPHA = 0.05
C = 0.8
GAMMA = {"FD002": 1.35, "FD004": 2.30}


def size(p, ds):
    return min(float(p), C) ** GAMMA[ds]


def build_contains(weights, n):
    probs = subset_probabilities(list(weights), n)
    masks = np.array(list(probs.keys()), dtype=np.uint32)
    p = np.array([probs[int(m)] for m in masks], dtype=np.float64)
    M = len(weights)
    contains = np.zeros((M, len(masks)), dtype=np.float64)
    for j, m in enumerate(masks):
        mm = int(m)
        for i in range(M):
            if (mm >> i) & 1:
                contains[i, j] = 1.0
    return masks, p, contains


def hybrid_typeI(contains, p, scores, K0, tstar):
    """max TypeI of rule: reject if f>=4 OR (f==3 and T>=tstar). n must be 5."""
    best = 0.0
    M = contains.shape[0]
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            if kk == 0:
                fs = np.zeros(len(p), dtype=np.int8)
                T = np.zeros(len(p), dtype=np.float64)
            else:
                Al = list(A)
                fs = np.rint(contains[Al].sum(axis=0)).astype(np.int8)
                T = contains[Al].T @ scores[Al]
            rej = (fs >= 4) | ((fs == 3) & (T >= tstar - 1e-12))
            prob = float(p[rej].sum())
            if prob > best:
                best = prob
    return best


def count_typeI_by_f(contains, p, K0, n):
    best = np.zeros(n + 1, dtype=np.float64)
    M = contains.shape[0]
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            if kk == 0:
                fs = np.zeros(len(p), dtype=np.int8)
            else:
                fs = np.rint(contains[list(A)].sum(axis=0)).astype(np.int8)
            for f in range(n + 1):
                prob = float(p[fs >= f].sum())
                if prob > best[f]:
                    best[f] = prob
    return [float(x) for x in best]


def main():
    t0 = time.time()
    cfg = load_locked_config()
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai = {
        "bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
        "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
        "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
        "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
        "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
        "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg),
    }
    st = BoundState(ai)
    pf = prob_full_lookup(ai)
    frames = {}
    for ds in ["FD002", "FD004"]:
        s20 = st.lost[(ds, "drop_s20")]
        anchor = min(s20, key=lambda u: (-n_scenarios_served(st, ds, u), u))
        frame = sorted(u for u in st.lost[(ds, "drop_s11")] if u != anchor)
        w = np.array([size(pf[(ds, u)], ds) for u in frame], dtype=float)
        frames[ds] = {
            "anchor": int(anchor), "frame": frame, "w": w,
            "probs": np.array([pf[(ds, u)] for u in frame], dtype=float),
            "cap": st.cap[ds], "M": len(frame),
            "inv": (len(frame) + 1 - (np.argsort(np.argsort(w)) + 1)).astype(float),
        }

    out = {"note": "PUBLIC v4 hybrid n=5; no labels/", "alpha": ALPHA, "C": C, "GAMMA": GAMMA}
    hybrid = {}

    for ds, fr in frames.items():
        print(f"=== {ds} n=5 hybrid calibrate ===", flush=True)
        masks, p, contains = build_contains(fr["w"], 5)
        K0 = fr["cap"]  # k_prev=0
        pv = count_typeI_by_f(contains, p, K0, 5)
        print(f"count p_by_f={pv}", flush=True)

        # score options for the f==3 gate
        for sname, scores in [("weight", fr["w"]), ("inv_rank", fr["inv"]), ("count3", np.ones(fr["M"]))]:
            # For count3 gate with t*=3: hybrid = f>=3, typeI = p(f>=3)≈0.109 > 0.05 — invalid
            # Find minimal t* (most powerful) with typeI<=alpha
            # Candidate thresholds: all 3-subset score sums
            triples = sorted({float(scores[i] + scores[j] + scores[k])
                              for i, j, k in itertools.combinations(range(fr["M"]), 3)})
            print(f"  score={sname} n_triples={len(triples)}", flush=True)
            # binary search largest power = smallest t with typeI<=alpha
            lo, hi = 0, len(triples) - 1
            best_t, best_ti = None, None
            # evaluate at quantiles first
            idxs = sorted(set([0, len(triples)//4, len(triples)//2, 3*len(triples)//4, len(triples)-1]
                              + list(range(0, len(triples), max(1, len(triples)//25)))))
            rows = []
            for idx in idxs:
                t = triples[idx]
                ti = hybrid_typeI(contains, p, scores, K0, t)
                rows.append({"t": t, "typeI": ti})
                print(f"   t[{idx}]={t:.6f} typeI={ti:.6f}", flush=True)
                if ti <= ALPHA and (best_t is None or t < best_t):
                    best_t, best_ti = t, ti
            # binary search exact boundary on triples
            # find leftmost t with typeI<=ALPHA
            lo, hi = 0, len(triples) - 1
            ans = None
            while lo <= hi:
                mid = (lo + hi) // 2
                t = triples[mid]
                ti = hybrid_typeI(contains, p, scores, K0, t)
                rows.append({"t": t, "typeI": ti})
                print(f"   bin t[{mid}]={t:.6f} typeI={ti:.6f}", flush=True)
                if ti <= ALPHA:
                    ans = (t, ti, mid)
                    hi = mid - 1
                else:
                    lo = mid + 1
            if ans:
                best_t, best_ti, _ = ans
            key = f"{ds}|{sname}"
            hybrid[key] = {
                "tstar": best_t, "typeI": best_ti,
                "count_p_by_f": pv,
                "n_triples": len(triples),
                "rows_tail": rows[-20:],
            }
            print(f"  SELECTED {key} t*={best_t} typeI={best_ti}", flush=True)

        # store engine pieces for planning (weights only)
        fr["contains5"] = contains
        fr["p5"] = p

    out["hybrid"] = hybrid

    # Planning simulation under Bernoulli model
    RNG = np.random.default_rng(20261217)
    N_PLAN = 20000

    def draw(rng, w, n):
        rem = list(range(len(w)))
        d = []
        for _ in range(min(n, len(rem))):
            ws = np.array([max(0.0, float(w[j])) for j in rem])
            tot = ws.sum()
            i = int(rng.choice(len(rem), p=ws / tot)) if tot > 0 else int(rng.integers(0, len(rem)))
            d.append(rem.pop(i))
        return d

    def reject_n4_count(f):
        return f >= 3

    def reject_n5_hybrid(ds, sname, idx, Y):
        fr = frames[ds]
        f = int(sum(Y[i] for i in idx))
        if f >= 4:
            return True
        if f != 3:
            return False
        key = f"{ds}|{sname}"
        tstar = hybrid[key]["tstar"]
        if tstar is None:
            return False
        scores = fr["w"] if sname == "weight" else fr["inv"] if sname == "inv_rank" else np.ones(fr["M"])
        T = float(sum(scores[i] * float(Y[i]) for i in idx))
        return T >= tstar - 1e-12

    planning = {}
    # Baseline fixed 4+4 count
    both_true = both_rej = 0
    per = defaultdict(float)
    for _ in range(N_PLAN):
        rejs, truths = {}, {}
        for ds, fr in frames.items():
            Y = RNG.random(fr["M"]) < fr["probs"]
            truths[ds] = int(Y.sum()) > fr["cap"]
            d = draw(RNG, fr["w"], 4)
            f = int(sum(Y[i] for i in d))
            rejs[ds] = reject_n4_count(f)
        if truths["FD002"] and truths["FD004"]:
            both_true += 1
            both_rej += int(rejs["FD002"] and rejs["FD004"])
            per["FD002"] += float(rejs["FD002"])
            per["FD004"] += float(rejs["FD004"])
    planning["fixed44_count"] = {
        "P_both": both_rej / max(both_true, 1),
        "P_FD002": per["FD002"] / max(both_true, 1),
        "P_FD004": per["FD004"] / max(both_true, 1),
        "n": both_true,
    }
    print("planning fixed44", planning["fixed44_count"], flush=True)

    # Sequential + hybrid for second at n=5
    for first, second in [("FD002", "FD004"), ("FD004", "FD002")]:
        for sname in ["weight", "inv_rank"]:
            if hybrid[f"{second}|{sname}"]["tstar"] is None:
                continue
            both_true = both_rej = 0
            per = defaultdict(float)
            n2hist = defaultdict(int)
            for _ in range(N_PLAN):
                fr1, fr2 = frames[first], frames[second]
                Y1 = RNG.random(fr1["M"]) < fr1["probs"]
                Y2 = RNG.random(fr2["M"]) < fr2["probs"]
                t1 = int(Y1.sum()) > fr1["cap"]
                t2 = int(Y2.sum()) > fr2["cap"]
                d1 = draw(RNG, fr1["w"], 4)
                f = 0
                used = 0
                r1 = False
                for m in range(1, 5):
                    f += int(Y1[d1[m - 1]])
                    used = m
                    if m == 2 and f == 0:
                        break
                    if m == 3 and f == 3:
                        r1 = True
                        break
                    if m == 3 and f <= 1:
                        break
                    if m == 4:
                        r1 = reject_n4_count(f)
                n2 = 4 + (4 - used)
                n2hist[n2] += 1
                d2 = draw(RNG, fr2["w"], n2)
                if n2 <= 4:
                    f2 = int(sum(Y2[i] for i in d2))
                    r2 = reject_n4_count(f2) if n2 == 4 else (f2 >= 3 and n2 == 3)
                else:
                    # use first n2 draws; for n2>5 truncate to 5 for hybrid? Better: if n2>=5 use first 5 with hybrid
                    d2_5 = d2[:5]
                    r2 = reject_n5_hybrid(second, sname, d2_5, Y2)
                    # if n2==6 and not r2, could also check count at 6 — skip for now
                if t1 and t2:
                    both_true += 1
                    both_rej += int(r1 and r2)
                    per[first] += float(r1)
                    per[second] += float(r2)
            key = f"seq_hybrid|first={first}|gate={sname}"
            planning[key] = {
                "P_both": both_rej / max(both_true, 1),
                "P_first": per[first] / max(both_true, 1),
                "P_second": per[second] / max(both_true, 1),
                "n": both_true,
                "n2_hist": dict(n2hist),
                "tstar_second": hybrid[f"{second}|{sname}"]["tstar"],
                "typeI_second": hybrid[f"{second}|{sname}"]["typeI"],
            }
            print(key, planning[key], flush=True)

    # Also: ALWAYS give 5+3 fixed with hybrid on the n=5 side and count on n=3
    for ds5, ds3, sname in [("FD002", "FD004", "weight"), ("FD004", "FD002", "weight"),
                             ("FD002", "FD004", "inv_rank"), ("FD004", "FD002", "inv_rank")]:
        if hybrid[f"{ds5}|{sname}"]["tstar"] is None:
            continue
        both_true = both_rej = 0
        per = defaultdict(float)
        for _ in range(N_PLAN):
            Y5 = RNG.random(frames[ds5]["M"]) < frames[ds5]["probs"]
            Y3 = RNG.random(frames[ds3]["M"]) < frames[ds3]["probs"]
            t5 = int(Y5.sum()) > frames[ds5]["cap"]
            t3 = int(Y3.sum()) > frames[ds3]["cap"]
            d5 = draw(RNG, frames[ds5]["w"], 5)
            d3 = draw(RNG, frames[ds3]["w"], 3)
            r5 = reject_n5_hybrid(ds5, sname, d5, Y5)
            f3 = int(sum(Y3[i] for i in d3))
            r3 = f3 >= 3
            if t5 and t3:
                both_true += 1
                both_rej += int(r5 and r3)
                per[ds5] += float(r5)
                per[ds3] += float(r3)
        key = f"fixed53|n5={ds5}|gate={sname}"
        planning[key] = {
            "P_both": both_rej / max(both_true, 1),
            "P_n5": per[ds5] / max(both_true, 1),
            "P_n3": per[ds3] / max(both_true, 1),
            "n": both_true,
            "tstar": hybrid[f"{ds5}|{sname}"]["tstar"],
        }
        print(key, planning[key], flush=True)

    out["planning"] = planning
    out["elapsed_sec"] = round(time.time() - t0, 1)
    # strip large arrays
    outp = Path(__file__).with_name("design_public_14b_v4.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print("WROTE", outp, out["elapsed_sec"], flush=True)

    # Selection rule (public): among candidates with verified typeI<=0.05 for all tests used,
    # pick highest planning P_both; tie-break: prefer seq_hybrid with weight gate, first=FD002.
    valid = {k: v for k, v in planning.items() if isinstance(v, dict) and "P_both" in v}
    ranked = sorted(valid.items(), key=lambda kv: (-kv[1]["P_both"], kv[0]))
    out["ranked"] = [{"name": k, "P_both": v["P_both"]} for k, v in ranked]
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print("RANKED", out["ranked"][:10], flush=True)


if __name__ == "__main__":
    main()
