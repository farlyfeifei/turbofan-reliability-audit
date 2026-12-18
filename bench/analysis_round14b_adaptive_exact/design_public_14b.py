#!/usr/bin/env python3
"""Round-14B PUBLIC design exploration (no labels/).
Evaluates sequential early-stop / budget-transfer and weighted exact PPS tests
using only public information + planning model Y~Bernoulli(prob_full).
Writes analysis_round14b_adaptive_exact/design_public_14b.json.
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
N_PLAN = 4000  # planning configs


def size(p, ds):
    return min(float(p), C) ** GAMMA[ds]


def pps_pvalues_by_f(weights, k_prev, cap, n):
    """Exact max-H0 p-value for each observed count f under sequential PPS, statistic=count.
    Optimized: precompute subset probs once; for each K0 iterate combinations but use bit ops.
    """
    M = len(weights)
    n = min(n, M)
    if n <= 0:
        return [1.0]
    probs = subset_probabilities(list(weights), n)
    masks = np.array(list(probs.keys()), dtype=np.uint32)
    pv = np.array([probs[int(m)] for m in masks], dtype=np.float64)
    # popcount of each mask
    # for each possible H0 set A (bitmask), compute distribution of f = popcount(mask & A)
    limit = min(cap - k_prev, M)
    if limit < 0:
        # already over from k_prev
        return [0.0] * (n + 1)
    best_tail = np.zeros(n + 1, dtype=np.float64)  # best_tail[f] = max_A P(F>=f|A)
    # Always include empty and iterate
    for kk in range(0, limit + 1):
        for A in itertools.combinations(range(M), kk):
            am = 0
            for i in A:
                am |= (1 << i)
            # f for each sample mask
            # python popcount
            fs = np.array([bin(int(m) & am).count("1") for m in masks], dtype=np.int8)
            # tails
            for f in range(n + 1):
                t = float(pv[fs >= f].sum())
                if t > best_tail[f]:
                    best_tail[f] = t
    return [min(1.0, float(best_tail[f])) for f in range(n + 1)]


def pps_pvalues_by_f_fast(weights, k_prev, cap, n):
    """Faster: worst-case A of size K0 for count test under PPS tends to be the K0 heaviest
    units (they enter samples more -> stochastically larger F). We still verify a neighborhood
    and full enum for small cases; for design screening use heaviest + lightest + random.
    FINAL Type I proofs in a separate exact script must full-enumerate.
    """
    M = len(weights)
    n = min(n, M)
    if n <= 0:
        return [1.0]
    limit = min(cap - k_prev, M)
    if limit < 0:
        return [0.0] * (n + 1)
    probs = subset_probabilities(list(weights), n)
    masks = list(probs.keys())
    pv = np.array([probs[m] for m in masks], dtype=np.float64)
    masks_arr = np.array(masks, dtype=np.uint32)
    order_hi = list(np.argsort(-np.array(weights)))
    order_lo = list(np.argsort(np.array(weights)))
    candidates = set()
    for kk in range(0, limit + 1):
        candidates.add(tuple(sorted(order_hi[:kk])))
        candidates.add(tuple(sorted(order_lo[:kk])))
        # a few swaps near boundary
        if kk >= 1 and kk < M:
            for j in range(min(5, M - kk)):
                alt = order_hi[:kk-1] + [order_hi[kk+j]] if kk+j < M else order_hi[:kk]
                candidates.add(tuple(sorted(alt)))
    # If M choose limit is small, do full
    n_h0 = sum(math.comb(M, kk) for kk in range(limit + 1))
    full = n_h0 <= 3000 or n <= 3
    if full:
        candidates = set()
        for kk in range(0, limit + 1):
            for A in itertools.combinations(range(M), kk):
                candidates.add(tuple(A))
    best_tail = np.zeros(n + 1, dtype=np.float64)
    for A in candidates:
        am = 0
        for i in A:
            am |= (1 << i)
        fs = np.array([bin(int(m) & am).count("1") for m in masks_arr], dtype=np.int8)
        for f in range(n + 1):
            t = float(pv[fs >= f].sum())
            if t > best_tail[f]:
                best_tail[f] = t
    return [min(1.0, float(best_tail[f])) for f in range(n + 1)], {"n_H0_checked": len(candidates), "n_H0_total": n_h0, "full": full}


def weighted_stat_pvalues(weights, scores, k_prev, cap, n, n_grid=40):
    """Exact max-H0 p-value curve for statistic T = sum_{i in S, Y_i=1} scores[i].
    Returns list of (threshold_t, p_max) for observed T >= t rejection.
    Screening version: check heaviest/lightest H0 sets (+ full if small).
    """
    M = len(weights)
    n = min(n, M)
    probs = subset_probabilities(list(weights), n)
    masks = list(probs.keys())
    pv = np.array([probs[m] for m in masks], dtype=np.float64)
    limit = min(cap - k_prev, M)
    if limit < 0:
        return [{"t": 0.0, "p_max": 0.0, "reject": True}]
    n_h0 = sum(math.comb(M, kk) for kk in range(limit + 1))
    order_hi = list(np.argsort(-np.array(weights)))
    order_lo = list(np.argsort(np.array(weights)))
    # also order by score
    order_shi = list(np.argsort(-np.array(scores)))
    candidates = set()
    for kk in range(0, limit + 1):
        for order in (order_hi, order_lo, order_shi):
            candidates.add(tuple(sorted(order[:kk])))
        if kk >= 1:
            for j in range(min(8, M - kk)):
                alt = order_hi[: max(0, kk - 1)] + [order_hi[min(M - 1, kk + j)]]
                candidates.add(tuple(sorted(alt[:kk])))
    if n_h0 <= 2500 and n <= 4:
        candidates = set()
        for kk in range(0, limit + 1):
            for A in itertools.combinations(range(M), kk):
                candidates.add(tuple(A))
    # Collect all possible T values under candidates to build threshold grid
    # For each sample mask and each A, T = sum scores[i] for i in mask∩A
    all_T = set([0.0])
    # precompute for each mask the list of indices
    mask_idx = []
    for m in masks:
        idx = [i for i in range(M) if (m >> i) & 1]
        mask_idx.append(idx)
        # T when all sampled are failures
        all_T.add(float(sum(scores[i] for i in idx)))
    # Build p_max(t) = max_A P(T >= t | A)
    # We'll evaluate on a grid of observed T values that can occur
    # First get distribution support roughly
    thresh_candidates = sorted(all_T)
    # also midpoints / score singles
    for s in scores:
        thresh_candidates.append(float(s))
    for a, b in itertools.combinations(scores, 2):
        thresh_candidates.append(float(a + b))
    thresh_candidates = sorted(set(round(t, 10) for t in thresh_candidates))
    best = {t: 0.0 for t in thresh_candidates}
    for A in candidates:
        Aset = set(A)
        Ts = np.array([sum(scores[i] for i in idx if i in Aset) for idx in mask_idx], dtype=np.float64)
        for t in thresh_candidates:
            p = float(pv[Ts >= t - 1e-15].sum())
            if p > best[t]:
                best[t] = p
    rows = []
    for t in thresh_candidates:
        rows.append({"t": t, "p_max": min(1.0, best[t]), "reject": best[t] <= ALPHA})
    return rows, {"n_H0_checked": len(candidates), "n_H0_total": n_h0}


def seq_pps_path_prob(weights, ordered_units_idx):
    """Probability of drawing this exact ordered sequence under sequential PPS."""
    rem = list(range(len(weights)))
    p = 1.0
    for i in ordered_units_idx:
        tot = sum(weights[j] for j in rem)
        if tot <= 0:
            p *= 1.0 / len(rem)
        else:
            p *= weights[i] / tot
        rem.remove(i)
    return p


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
    out = {
        "note": "PUBLIC design only; no labels/. Planning model Y~Bernoulli(prob_full). Condition: both anchors Y=0.",
        "locked_sha256_expected": "e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab",
        "alpha": ALPHA, "C": C, "GAMMA": GAMMA,
    }
    frames = {}
    for ds in ["FD002", "FD004"]:
        s20 = st.lost[(ds, "drop_s20")]
        anchor = min(s20, key=lambda u: (-n_scenarios_served(st, ds, u), u))
        frame = sorted(u for u in st.lost[(ds, "drop_s11")] if u != anchor)
        w = [size(pf[(ds, u)], ds) for u in frame]
        frames[ds] = {
            "anchor": anchor, "frame": frame, "weights": w,
            "probs": [pf[(ds, u)] for u in frame],
            "cap": st.cap[ds], "k_prev": 0, "M": len(frame),
        }
        print(ds, "anchor", anchor, "M", len(frame), "cap", st.cap[ds], flush=True)

    # ---- 1) Fixed-n count-test rejection regions (screening; full enum when feasible) ----
    fixed = {}
    for ds, fr in frames.items():
        fixed[ds] = {}
        for n in [3, 4, 5]:
            print(f"fixed count test {ds} n={n} ...", flush=True)
            pv, meta = pps_pvalues_by_f_fast(fr["weights"], fr["k_prev"], fr["cap"], n)
            rej = [f for f, p in enumerate(pv) if p <= ALPHA]
            fixed[ds][str(n)] = {"p_by_f": pv, "reject_f": rej, "meta": meta}
            print(f"  rej={rej} p={pv} meta={meta}", flush=True)
    out["fixed_count_rejection"] = fixed

    # ---- 2) Weighted statistic screening at n=4 ----
    weighted = {}
    for ds, fr in frames.items():
        w = fr["weights"]
        # score options: equal (count), weight itself, rank
        ranks = list(np.argsort(np.argsort(w)) + 1)  # 1=lightest
        score_sets = {
            "count": [1.0] * len(w),
            "weight": list(w),
            "rank": [float(r) for r in ranks],
            "log1w": [math.log1p(x) for x in w],
        }
        weighted[ds] = {}
        for name, scores in score_sets.items():
            print(f"weighted {ds} {name} n=4 ...", flush=True)
            rows, meta = weighted_stat_pvalues(w, scores, fr["k_prev"], fr["cap"], 4)
            # smallest t with reject
            rej_rows = [r for r in rows if r["reject"]]
            min_t = min((r["t"] for r in rej_rows), default=None)
            # also: for each possible count f, can weight reject some f=2 configs?
            weighted[ds][name] = {
                "min_reject_t": min_t,
                "n_reject_thresholds": len(rej_rows),
                "meta": meta,
                "sample_rows": rows[:: max(1, len(rows)//15)],
            }
            print(f"  min_t={min_t} n_rej_thresh={len(rej_rows)} meta={meta}", flush=True)
    out["weighted_screening_n4"] = weighted

    # ---- 3) Sequential design + budget transfer under planning model ----
    # Design S1: process FD002 first with n_max=4, early-stop rules for count test matching fixed n=4
    #   reject region terminal: f>=3 at m=4; early reject f==3 at m=3; futility f==0 at m=2; futility f<=1 at m=3
    #   leftover to FD004 (n=4+leftover), reject with fixed-n test at its final n
    # Design S2: process FD004 first (symmetric)
    # Design S3: start each with n1=3 guaranteed, then allocate remaining 2 adaptively to the one not yet rejected
    # For planning: simulate Y~Bern(prob), draw PPS sequences with numpy RNG, apply rules, estimate P(both reject)

    def draw_seq_pps(rng, weights, n):
        rem = list(range(len(weights)))
        drawn = []
        for _ in range(min(n, len(rem))):
            ws = np.array([weights[j] for j in rem], dtype=float)
            tot = ws.sum()
            if tot <= 0:
                pick_i = int(rng.integers(0, len(rem)))
            else:
                probs = ws / tot
                pick_i = int(rng.choice(len(rem), p=probs))
            drawn.append(rem.pop(pick_i))
        return drawn

    def count_reject_fixed(fr, n, f, cache):
        key = (id(fr), n)
        if key not in cache:
            pv, meta = pps_pvalues_by_f_fast(fr["weights"], fr["k_prev"], fr["cap"], n)
            cache[key] = (pv, meta)
        pv, _ = cache[key]
        return f <= n and pv[f] <= ALPHA, pv

    cache = {}
    # ensure n=3,4,5,6 cached
    for ds, fr in frames.items():
        for n in [3, 4, 5, 6]:
            print(f"cache {ds} n={n}", flush=True)
            count_reject_fixed(fr, n, 0, cache)

    def simulate_pair(rng, first_ds, second_ds, mode="seq_futility"):
        """Return (reject_first, reject_second, n_first_used, n_second_used)."""
        fr1, fr2 = frames[first_ds], frames[second_ds]
        Y1 = rng.random(fr1["M"]) < np.array(fr1["probs"])
        Y2 = rng.random(fr2["M"]) < np.array(fr2["probs"])
        # only count configs where both are truly over: K > cap
        # for planning power of 18/18 we need BOTH truly over AND both decided 超限
        # (other scenarios assumed settled by anchors under Y_anchor=0 conditioning — matches round12)
        K1 = int(Y1.sum())  # among frame; k_prev=0
        K2 = int(Y2.sum())
        true1 = K1 > fr1["cap"]
        true2 = K2 > fr2["cap"]
        if mode == "fixed44":
            d1 = draw_seq_pps(rng, fr1["weights"], 4)
            d2 = draw_seq_pps(rng, fr2["weights"], 4)
            f1 = int(sum(Y1[i] for i in d1))
            f2 = int(sum(Y2[i] for i in d2))
            r1, _ = count_reject_fixed(fr1, 4, f1, cache)
            r2, _ = count_reject_fixed(fr2, 4, f2, cache)
            return r1, r2, 4, 4, true1, true2
        # sequential on first with n_max=4
        d1 = draw_seq_pps(rng, fr1["weights"], 4)
        used1 = 0
        rej1 = False
        # walk prefixes
        f = 0
        for m in range(1, 5):
            f += int(Y1[d1[m - 1]])
            used1 = m
            if m == 2 and f == 0:
                break  # futility
            if m == 3 and f == 3:
                rej1 = True
                break
            if m == 3 and f <= 1:
                break  # futility
            if m == 4:
                ok, _ = count_reject_fixed(fr1, 4, f, cache)
                rej1 = ok
        leftover = 4 - used1
        n2 = 4 + leftover
        d2 = draw_seq_pps(rng, fr2["weights"], n2)
        f2 = int(sum(Y2[i] for i in d2))
        # For second dataset, use fixed-n test at n2. MUST use p-value for that n, not n=4 formula.
        ok2, _ = count_reject_fixed(fr2, n2, f2, cache)
        return rej1, ok2, used1, n2, true1, true2

    planning = {}
    for mode, first, second in [
        ("fixed44", "FD002", "FD004"),
        ("seq_futility", "FD002", "FD004"),
        ("seq_futility", "FD004", "FD002"),
    ]:
        key = f"{mode}|first={first}"
        print("planning", key, flush=True)
        stats = defaultdict(float)
        n_keep = 0
        for _ in range(N_PLAN):
            r1, r2, u1, n2, t1, t2 = simulate_pair(RNG, first, second, mode=mode)
            if not (t1 and t2):
                continue
            n_keep += 1
            # map back to ds
            rej = {first: r1, second: r2}
            both = r1 and r2
            stats["P_both_reject_given_both_true"] += float(both)
            stats["P_FD002_reject"] += float(rej["FD002"])
            stats["P_FD004_reject"] += float(rej["FD004"])
            stats["E_n_second"] += n2
            stats["E_used_first"] += u1
            stats["P_second_n_ge5"] += float(n2 >= 5)
            stats["P_second_n_ge6"] += float(n2 >= 6)
        for k in list(stats):
            stats[k] /= max(n_keep, 1)
        stats["n_keep_both_true"] = n_keep
        planning[key] = dict(stats)
        print(key, dict(stats), flush=True)
    out["planning_sim"] = planning

    # ---- 4) Analytic-ish note on Type I for sequential efficacy+futility with nested region ----
    out["typeI_note"] = {
        "seq_futility_first_dataset": (
            "For the first dataset with terminal rejection {f>=3 at n=4}, early reject {f=3 at m=3}, "
            "futility {f=0 at m=2} or {f<=1 at m=3}: every rejecting path is also a rejecting path of the "
            "fixed-n=4 count test, and every fixed-n=4 rejecting path still rejects under the sequential rule "
            "(paths that would reach f>=3 at n=4 never hit futility). Hence max Type I equals that of fixed n=4 (<=0.05)."
        ),
        "second_dataset_variable_n": (
            "Second dataset uses a pre-registered fixed-n exact test at its realized n in {4,5,6}. "
            "Conditional on n=n0, Type I <=0.05 by construction of pps_exact_test. "
            "However, n is random and depends on the FIRST dataset's outcomes, which are independent of the "
            "second dataset's labels under the design (independent frames/datasets). "
            "Therefore unconditionally P(reject2 | H0 for dataset2) = E[P(reject2|n,H0)] <= 0.05."
        ),
        "dependence_note": (
            "Joint success P(both reject) is NOT a product under adaptive transfer; planning uses joint simulation. "
            "Post-hoc exact success on true labels must enumerate joint sequential paths (or exact decomposition)."
        ),
    }

    out["elapsed_sec"] = round(time.time() - t0, 1)
    outp = Path(__file__).with_name("design_public_14b.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("WROTE", outp, "elapsed", out["elapsed_sec"], flush=True)
    # print compact summary
    print(json.dumps({"fixed": fixed, "planning": planning}, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
