#!/usr/bin/env python3
"""Round-14B PUBLIC design v2: full-enum weighted exact PPS tests + sequential designs.
No labels/. Condition anchors Y=0. Planning model Y~Bernoulli(prob_full).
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
N_PLAN = 6000


def size(p, ds):
    return min(float(p), C) ** GAMMA[ds]


def full_count_p_by_f(weights, k_prev, cap, n):
    M = len(weights)
    n = min(n, M)
    probs = subset_probabilities(list(weights), n)
    masks = list(probs.keys())
    pv = np.array([probs[m] for m in masks], dtype=np.float64)
    masks_a = np.array(masks, dtype=np.uint64)
    limit = min(cap - k_prev, M)
    best = np.zeros(n + 1, dtype=np.float64)
    if limit < 0:
        return [0.0] * (n + 1)
    # vectorized over masks; loop H0 sets
    for kk in range(0, limit + 1):
        for A in itertools.combinations(range(M), kk):
            am = 0
            for i in A:
                am |= (1 << i)
            fs = np.array([(int(m) & am).bit_count() for m in masks_a], dtype=np.int8)
            # cumulative from top
            for f in range(n + 1):
                t = float(pv[fs >= f].sum())
                if t > best[f]:
                    best[f] = t
    return [min(1.0, float(x)) for x in best]


def full_weighted_analysis(weights, scores, k_prev, cap, n):
    """Full H0 enum. For every sample mask, compute T and max_A P(T'>=T_obs|A).
    Also summarize: among masks with each count f, what fraction can reject.
    """
    M = len(weights)
    n = min(n, M)
    probs = subset_probabilities(list(weights), n)
    masks = list(probs.keys())
    p_mask = np.array([probs[m] for m in masks], dtype=np.float64)
    limit = min(cap - k_prev, M)
    scores = np.array(scores, dtype=np.float64)
    mask_idx = []
    for m in masks:
        idx = [i for i in range(M) if (m >> i) & 1]
        mask_idx.append(np.array(idx, dtype=np.int16))
    # Precompute for each H0 A the T distribution: list of (T_values aligned to masks)
    # Memory: n_H0 * n_masks — for FD002 C(20,<=5)=21700 * 4845 ~ 100M floats too big
    # Instead: for each mask, compute p_max(T_obs) by looping A — still heavy but OK for n=4
    # Optimized approach: T = sum_{i in S∩A} s_i = sum_{i in S} s_i * 1[i in A]
    # For fixed S, as function of A: we need max_{|A|<=K0} P_{S'~design}(T(S',A) >= T(S,A_true))
    # Wait — p-value for observed sample S_obs with observed Y is:
    #   T_obs = sum_{i in S_obs} scores[i]*Y_i
    #   p = max_{A: |A|<=K0} P(T(S*) >= T_obs | failures=A)
    # where T(S*)=sum_{i in S*} scores[i]*1[i in A]
    # So for each possible A, P depends on A; T_obs also depends on which units failed in S_obs,
    # i.e. on A_true ∩ S_obs. When we observe data, A_true is unknown; Y on S_obs is known.
    # Under H0 we take worst A. T_obs is fixed from data.
    #
    # For design power analysis under known Y (planning): T_obs = sum_{i in S} scores[i]*Y_i
    # reject if max_A P(T>=T_obs|A) <= alpha.
    #
    # To know which (S, Y_pattern) reject, for each S and each possible failure pattern on S
    # (2^n patterns), compute T_obs and p_max. That's C(M,n)*2^n — for n=4: 4845*16 ≈ 77k, OK.
    #
    # Precompute for each A: array T_A[mask_index] = sum scores on mask∩A
    n_h0 = sum(math.comb(M, kk) for kk in range(max(0, limit) + 1))
    print(f"  weighted full M={M} n={n} n_masks={len(masks)} n_H0={n_h0}", flush=True)
    # Store T matrix compactly as float32: shape (n_h0, n_masks) may be large
    # FD004: C(19,<=4)=5036 * C(19,4)=3876 ≈ 19.5M float32 ≈ 78MB OK
    # FD002: 21700*4845 ≈ 105M float32 ≈ 420MB — might be tight; stream instead
    use_matrix = n_h0 * len(masks) < 40_000_000
    A_list = []
    for kk in range(0, max(0, limit) + 1):
        for A in itertools.combinations(range(M), kk):
            A_list.append(A)
    if use_matrix:
        Tmat = np.zeros((len(A_list), len(masks)), dtype=np.float32)
        for ai, A in enumerate(A_list):
            Aset = set(A)
            for mi, idx in enumerate(mask_idx):
                Tmat[ai, mi] = float(scores[idx].sum()) if False else float(sum(scores[i] for i in idx if i in Aset))
            # faster:
        # rewrite faster fill
        Tmat = np.zeros((len(A_list), len(masks)), dtype=np.float32)
        score_on = []
        for idx in mask_idx:
            score_on.append(scores[idx])
        for ai, A in enumerate(A_list):
            ab = np.zeros(M, dtype=bool)
            for i in A:
                ab[i] = True
            for mi, idx in enumerate(mask_idx):
                Tmat[ai, mi] = float(scores[idx][ab[idx]].sum())
        def pmax_for_t(t_obs):
            # for each A, P(T>=t_obs)= sum p_mask[Tmat[A]>=t_obs]
            # max over A
            best = 0.0
            for ai in range(len(A_list)):
                p = float(p_mask[Tmat[ai] >= t_obs - 1e-12].sum())
                if p > best:
                    best = p
                    if best >= 1.0 - 1e-15:
                        break
            return best
    else:
        # streaming: precompute nothing big; for each t query loop A
        A_bit = []
        for A in A_list:
            am = 0
            for i in A:
                am |= (1 << i)
            A_bit.append(am)
        def pmax_for_t(t_obs):
            best = 0.0
            for am in A_bit:
                # T for each mask
                Ts = np.array([sum(scores[i] for i in idx if (am >> i) & 1) for idx in mask_idx], dtype=np.float64)
                p = float(p_mask[Ts >= t_obs - 1e-12].sum())
                if p > best:
                    best = p
            return best

    # Build map: for each mask and each y-pattern (as bitmask on the n positions), T and reject?
    # Summarize by f=number of failures in sample
    by_f = {f: {"p_mass": 0.0, "p_mass_rejectable_bestY": 0.0, "n_masks": 0} for f in range(n + 1)}
    # For planning power: we'll simulate separately using pmax_for_t
    # Find minimal T that rejects
    # Probe T values: all sums of subsets of scores of size <=n
    probe_T = set([0.0])
    for k in range(1, n + 1):
        # too many C(M,k); instead use scores of each mask's subsets
        for idx in mask_idx:
            sc = scores[idx]
            for r in range(1, n + 1):
                for comb in itertools.combinations(range(n), r):
                    probe_T.add(float(sum(sc[j] for j in comb)))
    probe_T = sorted(probe_T)
    print(f"  probing {len(probe_T)} T thresholds", flush=True)
    min_reject_t = None
    p_at = {}
    # subsample probe for speed if huge
    if len(probe_T) > 500:
        # keep count-like and quantiles
        probe_use = sorted(set(
            [0.0] + probe_T[:: max(1, len(probe_T)//200)] + probe_T[-20:]
            + [float(f) for f in range(n + 1)]  # if scores~1
        ))
    else:
        probe_use = probe_T
    for t in probe_use:
        p = pmax_for_t(t)
        p_at[t] = p
        if p <= ALPHA and min_reject_t is None:
            min_reject_t = t
    # Also specifically: for count-equivalent, T=f when scores=1
    count_p = [pmax_for_t(float(f)) for f in range(n + 1)]
    return {
        "min_reject_t": min_reject_t,
        "count_equiv_p_by_f": count_p,
        "count_equiv_reject_f": [f for f, p in enumerate(count_p) if p <= ALPHA],
        "n_H0": len(A_list),
        "n_masks": len(masks),
        "p_at_sample_t": {str(k): v for k, v in list(p_at.items())[:: max(1, len(p_at)//20)]},
        "pmax_fn_ready": True,
    }, pmax_for_t, masks, p_mask, mask_idx, scores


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
        w = [size(pf[(ds, u)], ds) for u in frame]
        frames[ds] = {
            "anchor": anchor, "frame": frame, "weights": w,
            "probs": [pf[(ds, u)] for u in frame],
            "cap": st.cap[ds], "k_prev": 0, "M": len(frame),
        }

    out = {"note": "PUBLIC v2 full-enum weighted + planning; no labels/", "alpha": ALPHA, "C": C, "GAMMA": GAMMA}

    # Score families to compare at n=4 (full enum)
    results = {}
    pmax = {}
    meta_m = {}
    for ds, fr in frames.items():
        w = fr["weights"]
        M = fr["M"]
        ranks = (np.argsort(np.argsort(np.array(w))) + 1).astype(float)  # 1=lightest
        # normalize ranks to mean 1
        inv_rank = (M + 1 - ranks)  # heavy rank high
        score_sets = {
            "count": np.ones(M),
            "weight": np.array(w, dtype=float),
            "inv_rank": inv_rank,
            "weight_norm": np.array(w, dtype=float) / (np.mean(w) + 1e-15),
        }
        results[ds] = {}
        pmax[ds] = {}
        meta_m[ds] = {}
        for sname, scores in score_sets.items():
            print(f"FULL weighted {ds} {sname} n=4", flush=True)
            summary, pmax_fn, masks, p_mask, mask_idx, sc = full_weighted_analysis(
                w, scores, fr["k_prev"], fr["cap"], 4
            )
            results[ds][sname] = summary
            pmax[ds][sname] = pmax_fn
            meta_m[ds][sname] = (masks, p_mask, mask_idx, sc)
            print(f"  min_reject_t={summary['min_reject_t']} count_p={summary['count_equiv_p_by_f']} rej_f={summary['count_equiv_reject_f']}", flush=True)

    out["weighted_full_n4"] = results

    # Also n=5 count full for FD004 (smaller); FD002 n=5 full is heavy — use for FD004 only + heuristic note
    print("FULL count FD004 n=5", flush=True)
    out["count_full_FD004_n5"] = full_count_p_by_f(frames["FD004"]["weights"], 0, frames["FD004"]["cap"], 5)
    print(out["count_full_FD004_n5"], flush=True)
    print("FULL count FD002 n=5 (slow)", flush=True)
    out["count_full_FD002_n5"] = full_count_p_by_f(frames["FD002"]["weights"], 0, frames["FD002"]["cap"], 5)
    print(out["count_full_FD002_n5"], flush=True)

    # Planning simulation with weighted test at fixed n=4
    def draw_seq_pps(rng, weights, n):
        rem = list(range(len(weights)))
        drawn = []
        for _ in range(min(n, len(rem))):
            ws = np.array([max(0.0, weights[j]) for j in rem], dtype=float)
            tot = ws.sum()
            pick_i = int(rng.choice(len(rem), p=(ws / tot if tot > 0 else None))) if tot > 0 else int(rng.integers(0, len(rem)))
            if tot > 0:
                probs = ws / tot
                pick_i = int(rng.choice(len(rem), p=probs))
            drawn.append(rem.pop(pick_i))
        return drawn

    def reject_weighted(ds, sname, drawn_idx, Y):
        masks, p_mask, mask_idx, sc = meta_m[ds][sname]
        # T_obs
        T = float(sum(sc[i] * float(Y[i]) for i in drawn_idx))
        return pmax[ds][sname](T) <= ALPHA, T

    planning = {}
    for sname in ["count", "weight", "inv_rank", "weight_norm"]:
        print("planning fixed44 weighted", sname, flush=True)
        hits = 0
        both_true = 0
        per = defaultdict(float)
        for _ in range(N_PLAN):
            ok_all = True
            truths = {}
            rejs = {}
            for ds, fr in frames.items():
                Y = RNG.random(fr["M"]) < np.array(fr["probs"])
                truths[ds] = int(Y.sum()) > fr["cap"]
                d = draw_seq_pps(RNG, fr["weights"], 4)
                r, T = reject_weighted(ds, sname, d, Y)
                rejs[ds] = r
            if truths["FD002"] and truths["FD004"]:
                both_true += 1
                if rejs["FD002"] and rejs["FD004"]:
                    hits += 1
                per["p2"] += float(rejs["FD002"])
                per["p4"] += float(rejs["FD004"])
        planning[f"fixed44|{sname}"] = {
            "P_both": hits / max(both_true, 1),
            "P_FD002": per["p2"] / max(both_true, 1),
            "P_FD004": per["p4"] / max(both_true, 1),
            "n_both_true": both_true,
        }
        print(planning[f"fixed44|{sname}"], flush=True)

    # Sequential: first dataset count with futility/efficacy; second uses WEIGHTED test at realized n
    # For second at n!=4 we need pmax at that n — compute on the fly for n=5 weight score (expensive).
    # Simpler sequential variant: both still n_max targets but first may stop early; second gets extra draws
    # and uses COUNT test at final n (already seen this hurts). Try second with weight score at n=4 only:
    # i.e. transfer only helps if we can use a test that benefits from n=5.
    #
    # Compute weight-score pmax for n=5 FD004 (full) — if f=3 can reject under weight, seq helps.

    print("FULL weighted FD004 weight n=5", flush=True)
    sum5, pmax5, masks5, pm5, mi5, sc5 = full_weighted_analysis(
        frames["FD004"]["weights"], np.array(frames["FD004"]["weights"], dtype=float),
        0, frames["FD004"]["cap"], 5
    )
    out["weighted_FD004_weight_n5"] = sum5
    print(sum5, flush=True)

    print("FULL weighted FD002 weight n=5 (may be slow)", flush=True)
    sum5b, pmax5b, _, _, _, _ = full_weighted_analysis(
        frames["FD002"]["weights"], np.array(frames["FD002"]["weights"], dtype=float),
        0, frames["FD002"]["cap"], 5
    )
    out["weighted_FD002_weight_n5"] = sum5b
    print(sum5b, flush=True)

    # Check: can weight score reject some f=3 at n=5? Probe T values corresponding to top-3 weights sum etc.
    fr4 = frames["FD004"]
    w4 = np.array(fr4["weights"])
    # T when 3 heaviest in a 5-sample fail
    top3 = float(np.sort(w4)[-3:].sum())
    top4 = float(np.sort(w4)[-4:].sum())
    mid3 = float(np.sort(w4)[len(w4)//2:len(w4)//2+3].sum()) if False else float(np.sort(w4)[-5:-2].sum())
    for label, t in [("top3", top3), ("top4", top4), ("next3", mid3), ("all5top", float(np.sort(w4)[-5:].sum()))]:
        p = pmax5(t)
        print(f"FD004 n=5 weight T={label}={t:.6f} p_max={p:.6f} reject={p<=ALPHA}", flush=True)

    out["planning_fixed44_weighted"] = planning
    out["elapsed_sec"] = round(time.time() - t0, 1)
    outp = Path(__file__).with_name("design_public_14b_v2.json")
    # remove non-serializable
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("WROTE", outp, "elapsed", out["elapsed_sec"], flush=True)


if __name__ == "__main__":
    main()
