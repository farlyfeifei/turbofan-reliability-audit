#!/usr/bin/env python3
"""Round-14B PUBLIC design v3: vectorized full-enum weighted PPS exact tests + planning.
No labels/.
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
RNG = np.random.default_rng(20261217)


def size(p, ds):
    return min(float(p), C) ** GAMMA[ds]


class ExactPPS:
    def __init__(self, weights, scores, k_prev, cap, n):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.scores = np.asarray(scores, dtype=np.float64)
        self.M = len(weights)
        self.n = min(n, self.M)
        self.k_prev = k_prev
        self.cap = cap
        self.K0 = cap - k_prev
        probs = subset_probabilities(list(self.weights), self.n)
        self.masks = np.array(list(probs.keys()), dtype=np.uint32)
        self.p = np.array([probs[int(m)] for m in self.masks], dtype=np.float64)
        # contains[i, j] = mask j contains unit i
        self.contains = np.zeros((self.M, len(self.masks)), dtype=np.float64)
        for j, m in enumerate(self.masks):
            mm = int(m)
            for i in range(self.M):
                if (mm >> i) & 1:
                    self.contains[i, j] = 1.0
        self.n_h0 = sum(math.comb(self.M, kk) for kk in range(0, max(0, self.K0) + 1)) if self.K0 >= 0 else 0

    def pmax(self, t_obs: float) -> float:
        if self.K0 < 0:
            return 0.0
        best = 0.0
        M = self.M
        for kk in range(0, self.K0 + 1):
            for A in itertools.combinations(range(M), kk):
                if kk == 0:
                    T = np.zeros(len(self.masks), dtype=np.float64)
                else:
                    T = self.contains[list(A)].T @ self.scores[list(A)]
                prob = float(self.p[T >= t_obs - 1e-12].sum())
                if prob > best:
                    best = prob
                    if best >= 1.0 - 1e-15:
                        return 1.0
        return best

    def pmax_count_by_f(self):
        """Count statistic: scores ignored; f = |S∩A|."""
        if self.K0 < 0:
            return [0.0] * (self.n + 1)
        best = np.zeros(self.n + 1, dtype=np.float64)
        for kk in range(0, self.K0 + 1):
            for A in itertools.combinations(range(self.M), kk):
                if kk == 0:
                    fs = np.zeros(len(self.masks), dtype=np.int8)
                else:
                    fs = np.rint(self.contains[list(A)].sum(axis=0)).astype(np.int8)
                for f in range(self.n + 1):
                    prob = float(self.p[fs >= f].sum())
                    if prob > best[f]:
                        best[f] = prob
        return [min(1.0, float(x)) for x in best]

    def min_reject_t_on_grid(self, grid):
        min_t = None
        rows = []
        for t in grid:
            p = self.pmax(t)
            rows.append((t, p))
            if p <= ALPHA and min_t is None:
                min_t = t
        return min_t, rows


def draw_seq_pps(rng, weights, n):
    rem = list(range(len(weights)))
    drawn = []
    for _ in range(min(n, len(rem))):
        ws = np.array([max(0.0, weights[j]) for j in rem], dtype=float)
        tot = ws.sum()
        if tot <= 0:
            pick_i = int(rng.integers(0, len(rem)))
        else:
            pick_i = int(rng.choice(len(rem), p=ws / tot))
        drawn.append(rem.pop(pick_i))
    return drawn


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
            "anchor": int(anchor), "frame": frame, "weights": w,
            "probs": np.array([pf[(ds, u)] for u in frame], dtype=float),
            "cap": st.cap[ds], "k_prev": 0, "M": len(frame),
        }
        print(ds, "M", len(frame), "cap", st.cap[ds], "w_range", float(w.min()), float(w.max()), flush=True)

    out = {"note": "PUBLIC v3; no labels/", "alpha": ALPHA, "C": C, "GAMMA": GAMMA}

    # 1) Full count p-values for n=3,4,5 both datasets
    count = {}
    for ds, fr in frames.items():
        count[ds] = {}
        for n in [3, 4, 5]:
            print(f"count full {ds} n={n} ...", flush=True)
            ex = ExactPPS(fr["weights"], np.ones(fr["M"]), fr["k_prev"], fr["cap"], n)
            pv = ex.pmax_count_by_f()
            rej = [f for f, p in enumerate(pv) if p <= ALPHA]
            count[ds][str(n)] = {"p_by_f": pv, "reject_f": rej, "n_H0": ex.n_h0}
            print(f"  {pv} rej={rej}", flush=True)
    out["count_full"] = count

    # 2) Weight-score exact tests n=4: find which T reject; compare power vs count via planning
    # Grid: all sums of up to 4 distinct weights (too many C(20,k)); use empirical from masks
    weight_meta = {}
    engines = {}
    for ds, fr in frames.items():
        print(f"weight-score engine {ds} n=4 ...", flush=True)
        eng = ExactPPS(fr["weights"], fr["weights"], fr["k_prev"], fr["cap"], 4)
        engines[(ds, 4, "weight")] = eng
        # Build grid from possible T: sum of scores over subsets of each mask
        grid = set([0.0])
        for j in range(len(eng.masks)):
            idx = np.where(eng.contains[:, j] > 0.5)[0]
            sc = eng.scores[idx]
            for r in range(1, 5):
                for comb in itertools.combinations(range(len(idx)), r):
                    grid.add(float(sc[list(comb)].sum()))
        grid = sorted(grid)
        print(f"  grid size {len(grid)} n_H0={eng.n_h0}", flush=True)
        # Find minimal rejecting t by scanning descending unique rounded
        # Binary search on sorted grid
        lo, hi = 0, len(grid) - 1
        min_t = None
        # scan from high T to low to find boundary (high T => small p)
        # Actually find smallest t with p<=alpha
        # To save time: evaluate at count-equivalent style points and deciles
        # Full scan every k-th then refine
        step = max(1, len(grid) // 80)
        samples = list(grid[::step]) + grid[-5:]
        # ensure include sums of 2,3 heaviest
        w = fr["weights"]
        for k in [2, 3, 4]:
            samples.append(float(np.sort(w)[-k:].sum()))
        samples = sorted(set(round(x, 12) for x in samples))
        rows = []
        min_t = None
        for t in samples:
            p = eng.pmax(t)
            rows.append({"t": t, "p": p, "reject": p <= ALPHA})
            if p <= ALPHA and (min_t is None or t < min_t):
                min_t = t
            print(f"  t={t:.6f} p={p:.6f} rej={p<=ALPHA}", flush=True)
        # Refine: if min_t found, search lower bound among full grid near min_t
        if min_t is not None:
            # check all grid points in [min_t - margin, min_t]
            cand = [t for t in grid if min_t - 1e-9 <= t <= min_t + 1e-9 or (t < min_t and t >= min_t * 0.8)]
            # better: binary search smallest t with p<=alpha on full grid
            lo, hi = 0, len(grid) - 1
            ans = min_t
            # find rightmost index with p>alpha then next
            # evaluate sparsely with exponential
            for t in grid:
                if t >= min_t - 1e-12:
                    # already know min_t works; check smaller
                    pass
            # Check a denser band below current min_t
            band = [t for t in grid if t <= min_t + 1e-12]
            band = band[:: max(1, len(band)//40)] + [min_t]
            for t in sorted(set(band)):
                p = eng.pmax(t)
                rows.append({"t": t, "p": p, "reject": p <= ALPHA})
                if p <= ALPHA and t < min_t:
                    min_t = t
                    print(f"  refine t={t:.6f} p={p:.6f}", flush=True)
        weight_meta[ds] = {"min_reject_t_approx": min_t, "sample_rows": rows[-30:], "n_grid": len(grid)}
        print(f"  approx min_reject_t={min_t}", flush=True)

    out["weight_n4_meta"] = weight_meta

    # Also inv_rank score
    inv_meta = {}
    for ds, fr in frames.items():
        ranks = np.argsort(np.argsort(fr["weights"])) + 1  # 1=light
        inv = (fr["M"] + 1 - ranks).astype(float)
        print(f"inv_rank engine {ds} n=4 ...", flush=True)
        eng = ExactPPS(fr["weights"], inv, fr["k_prev"], fr["cap"], 4)
        engines[(ds, 4, "inv_rank")] = eng
        # For inv_rank, T is integer-valued between 0 and sum of top ranks
        maxT = int(inv.sum())  # won't need
        # possible T: sums of 0..4 distinct inv ranks from a sample — scan 0..sum(top4 inv)
        top = float(np.sort(inv)[-4:].sum())
        grid = list(range(0, int(top) + 1))
        min_t = None
        rows = []
        for t in grid:
            p = eng.pmax(float(t))
            rows.append({"t": t, "p": p, "reject": p <= ALPHA})
            if p <= ALPHA and min_t is None:
                min_t = t
        inv_meta[ds] = {"min_reject_t": min_t, "p_by_t_sparse": [r for r in rows if r["t"] % 2 == 0 or r["reject"] or (min_t and abs(r["t"]-min_t)<=2)]}
        print(f"  min_reject_t={min_t}", flush=True)
        # Compare: at T corresponding to f=2 with heaviest ranks — can we reject f=2?
        # heaviest 2 inv ranks sum
        h2 = float(np.sort(inv)[-2:].sum())
        h3 = float(np.sort(inv)[-3:].sum())
        print(f"  p(T>=h2={h2})={eng.pmax(h2)} p(T>=h3={h3})={eng.pmax(h3)}", flush=True)
    out["inv_rank_n4_meta"] = inv_meta

    # 3) Planning power: fixed 4+4 with count vs weight vs inv_rank
    N_PLAN = 8000
    planning = {}
    for sname in ["count", "weight", "inv_rank"]:
        print("planning", sname, flush=True)
        both_true = 0
        both_rej = 0
        per = defaultdict(float)
        for _ in range(N_PLAN):
            rejs = {}
            truths = {}
            for ds, fr in frames.items():
                Y = RNG.random(fr["M"]) < fr["probs"]
                truths[ds] = int(Y.sum()) > fr["cap"]
                d = draw_seq_pps(RNG, fr["weights"], 4)
                if sname == "count":
                    f = int(sum(Y[i] for i in d))
                    # use full count table
                    pv = count[ds]["4"]["p_by_f"]
                    rejs[ds] = f <= 4 and pv[f] <= ALPHA
                else:
                    eng = engines[(ds, 4, sname)]
                    T = float(sum(eng.scores[i] * float(Y[i]) for i in d))
                    rejs[ds] = eng.pmax(T) <= ALPHA
            if truths["FD002"] and truths["FD004"]:
                both_true += 1
                both_rej += int(rejs["FD002"] and rejs["FD004"])
                per["FD002"] += float(rejs["FD002"])
                per["FD004"] += float(rejs["FD004"])
        planning[sname] = {
            "P_both": both_rej / max(both_true, 1),
            "P_FD002": per["FD002"] / max(both_true, 1),
            "P_FD004": per["FD004"] / max(both_true, 1),
            "n_both_true": both_true,
        }
        print(planning[sname], flush=True)
    out["planning_fixed44"] = planning

    # 4) Sequential early-stop on first (count n=4 rules) + second gets leftover with COUNT at n
    # We already know this hurts under planning for count. Try: sequential + second uses weight at n=4
    # only (ignore extra draws for test — wasteful). OR: use extras as additional SRS confirmation.
    #
    # Better idea: ALPHA-splitting two-look on EACH dataset with fixed 4+4 (no transfer):
    # Look1 after m=3: reject if f=3 (p≈0.014); Look2 after m=4: reject if f>=3 but with remaining alpha.
    # Actually nested: same as fixed n=4 for type I. No power gain alone.
    #
    # Key design: use weight statistic at n=4 fixed — if planning shows gain, pick it.
    # Plus: adaptive ORDER — review the dataset with higher public expected information first
    # for early reject+transfer, and second uses a SPECIAL n=5 test: reject if
    #   (f>=4) OR (f==3 AND weight-T >= t*) where t* calibrated for overall type I<=0.05.
    #
    # Calibrate hybrid rejection at n=5 for FD004/FD002 with full enum.

    hybrid = {}
    for ds, fr in frames.items():
        print(f"hybrid n=5 calibrate {ds} ...", flush=True)
        eng_c = ExactPPS(fr["weights"], np.ones(fr["M"]), 0, fr["cap"], 5)
        pv = eng_c.pmax_count_by_f()
        print(f"  count p={pv}", flush=True)
        eng_w = ExactPPS(fr["weights"], fr["weights"], 0, fr["cap"], 5)
        engines[(ds, 5, "weight")] = eng_w
        # Hybrid rule: reject if f>=4 OR (f==3 and T_w >= t*)
        # Find smallest t* such that max TypeI of hybrid <= 0.05
        # TypeI(A) = P(F>=4|A) + P(F==3, T>=t*|A)
        # Need full enum over A to find t*.
        w = fr["weights"]
        # Candidate t*: sums of 3 weights from possible triples in frames
        triples = sorted({float(w[i] + w[j] + w[k]) for i, j, k in itertools.combinations(range(fr["M"]), 3)})
        # binary search on triples
        def hybrid_typeI(tstar):
            best = 0.0
            M = fr["M"]
            K0 = fr["cap"]
            contains = eng_w.contains  # for n=5
            p = eng_w.p
            scores = eng_w.scores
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
        # Find minimal t such that hybrid_typeI(t)<=alpha (higher t => lower typeI)
        lo, hi = 0, len(triples) - 1
        ans_t = None
        ans_p = None
        # triples sorted ascending; we need typeI<=alpha, take smallest such t (most powerful)
        # Actually smaller t => more rejections => higher typeI. Find smallest t with typeI<=alpha.
        checked = []
        for idx in range(0, len(triples), max(1, len(triples)//30)):
            t = triples[idx]
            ti = hybrid_typeI(t)
            checked.append({"t": t, "typeI": ti})
            print(f"  hybrid t={t:.6f} typeI={ti:.6f}", flush=True)
            if ti <= ALPHA and (ans_t is None or t < ans_t):
                ans_t = t
                ans_p = ti
        # refine near boundary
        if ans_t is not None:
            band = [t for t in triples if abs(t - ans_t) / max(ans_t, 1e-9) < 0.2 or t <= ans_t]
            band = band[:: max(1, len(band)//40)]
            for t in sorted(band):
                ti = hybrid_typeI(t)
                checked.append({"t": t, "typeI": ti})
                if ti <= ALPHA and t < ans_t:
                    ans_t, ans_p = t, ti
                    print(f"  refine t={t:.6f} typeI={ti:.6f}", flush=True)
        else:
            # try very high t = only f>=4 (equivalent to count)
            ans_t = float("inf")
            ans_p = pv[4] if len(pv) > 4 else None
        hybrid[ds] = {"tstar": ans_t, "typeI": ans_p, "count_p_by_f": pv, "checked_tail": checked[-15:]}
        print(f"  selected t*={ans_t} typeI={ans_p}", flush=True)

    out["hybrid_n5"] = hybrid

    # 5) Planning: seq first FD002 count early-stop; second FD004 hybrid n=4+leftover
    def sim_seq_hybrid(first, second, n_rep=8000):
        fr1, fr2 = frames[first], frames[second]
        both_true = both_rej = 0
        per = defaultdict(float)
        n2_hist = defaultdict(int)
        for _ in range(n_rep):
            Y1 = RNG.random(fr1["M"]) < fr1["probs"]
            Y2 = RNG.random(fr2["M"]) < fr2["probs"]
            t1 = int(Y1.sum()) > fr1["cap"]
            t2 = int(Y2.sum()) > fr2["cap"]
            d1 = draw_seq_pps(RNG, fr1["weights"], 4)
            used1 = 0
            rej1 = False
            f = 0
            for m in range(1, 5):
                f += int(Y1[d1[m - 1]])
                used1 = m
                if m == 2 and f == 0:
                    break
                if m == 3 and f == 3:
                    rej1 = True
                    break
                if m == 3 and f <= 1:
                    break
                if m == 4:
                    pv = count[first]["4"]["p_by_f"]
                    rej1 = pv[f] <= ALPHA
            n2 = 4 + (4 - used1)
            n2_hist[n2] += 1
            d2 = draw_seq_pps(RNG, fr2["weights"], n2)
            f2 = int(sum(Y2[i] for i in d2))
            if n2 == 4:
                pv = count[second]["4"]["p_by_f"]
                rej2 = pv[f2] <= ALPHA
            elif n2 >= 5:
                # hybrid if calibrated
                tstar = hybrid[second]["tstar"]
                if tstar is None or (isinstance(tstar, float) and math.isinf(tstar)):
                    # fall back count at n2
                    eng_c = ExactPPS(fr2["weights"], np.ones(fr2["M"]), 0, fr2["cap"], n2)
                    # too slow to rebuild each time — use cached count n=5
                    pv5 = count[second]["5"]["p_by_f"]
                    rej2 = f2 <= 5 and pv5[min(f2, 5)] <= ALPHA if n2 == 5 else f2 >= 4
                else:
                    Tw = float(sum(fr2["weights"][i] * float(Y2[i]) for i in d2))
                    rej2 = (f2 >= 4) or (f2 == 3 and Tw >= tstar - 1e-12)
            else:
                rej2 = False
            if t1 and t2:
                both_true += 1
                both_rej += int(rej1 and rej2)
                per[first] += float(rej1)
                per[second] += float(rej2)
        return {
            "P_both": both_rej / max(both_true, 1),
            "P_first": per[first] / max(both_true, 1),
            "P_second": per[second] / max(both_true, 1),
            "n_both_true": both_true,
            "n2_hist": dict(n2_hist),
        }

    for first, second in [("FD002", "FD004"), ("FD004", "FD002")]:
        print(f"planning seq+hybrid first={first}", flush=True)
        # only if hybrid tstar finite
        if hybrid[second]["tstar"] is not None and not (isinstance(hybrid[second]["tstar"], float) and math.isinf(hybrid[second]["tstar"])):
            r = sim_seq_hybrid(first, second)
        else:
            r = {"note": "hybrid t* not found; skipped", "tstar": hybrid[second]["tstar"]}
        planning[f"seq_hybrid|first={first}"] = r
        print(r, flush=True)

    out["planning"] = planning
    out["elapsed_sec"] = round(time.time() - t0, 1)
    # drop engines from serialization
    outp = Path(__file__).with_name("design_public_14b_v3.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print("WROTE", outp, out["elapsed_sec"], flush=True)


if __name__ == "__main__":
    main()
