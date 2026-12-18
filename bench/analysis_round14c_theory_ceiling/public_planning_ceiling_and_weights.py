#!/usr/bin/env python3
"""Round-14C PUBLIC-ONLY analysis (no labels/).

1) Strict alpha<=0.05 design-based exact-test feasibility / ceiling under the
   public planning model Y_i ~ indep Bernoulli(prob_full_i).
2) Multi-feature public weight-family search for sequential PPS sizes.

Writes only under analysis_round14c_theory_ceiling/.
Does NOT read labels/ or frozen truth. Does NOT select seeds.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
import sys, os
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

from agents.audit_common import BoundState, max_count_not_over
from agents.r9_common import subset_probabilities, pps_exact_test, seq_pps_draw
from agents.r5_common import exact_test
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios

ALPHA = 0.05
RNG = np.random.default_rng(20261217)


def agent_input(cfg):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {
        "bench_id": cfg["bench_id"],
        "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
        "threshold": cfg["model"]["threshold"],
        "fill_rule": cfg["model"]["fill_rule"],
        "datasets": cfg["datasets"],
        "scenarios_ids": cfg["scenarios"],
        "N": cfg["N"],
        "B_total_reveals": hyp["B_total_reveals"],
        "L_rate": hyp["L_rate"],
        "hypothesis_warning": hyp["warning"],
        "random_seed": cfg["random_seed"],
        "scenarios": load_public_scenarios(cfg),
        "alarm_diff": load_public_alarm_diff(cfg),
    }


def shared_units(st: BoundState, ds: str) -> set[int]:
    s11 = set(st.lost[(ds, "drop_s11")])
    shared = set()
    for (d, sid), units in st.lost.items():
        if d != ds or sid == "drop_s11":
            continue
        shared |= (s11 & set(units))
    return shared


def build_frames(st: BoundState):
    """Emulate V1/Q* anchors without revealing: pick the same deterministic anchors,
    assume they are NOT yet known so frame = all lost except the anchor unit that
    would be reviewed if it is in s11.

    Matches locked-seed practice: anchors are drop_s20 hubs (FD002:62, FD004:67),
    both sit in drop_s11, so after anchors frame = lost_s11 \\ {anchor}.
    """
    # Reproduce anchor selection deterministically from public info only
    anchors = {}
    for ds in ["FD002", "FD004"]:
        s20 = (ds, "drop_s20")
        pool = list(st.lost[s20])
        def n_served(u):
            return sum(1 for (d, _), units in st.lost.items() if d == ds and u in units)
        best = min(pool, key=lambda u: (-n_served(u), u))
        anchors[ds] = best
    frames = {}
    for ds in ["FD002", "FD004"]:
        lost = list(st.lost[(ds, "drop_s11")])
        frame = [u for u in lost if u != anchors[ds]]
        frames[ds] = {
            "anchor": anchors[ds],
            "frame": frame,
            "M": len(frame),
            "cap": st.cap[ds],
            "k_prev_if_anchor_in_s11_y0": 0,  # planning: we condition on anchor y=0 like prior rounds' planning filter
        }
    return frames


def public_features(ai, st, frames):
    df = ai["alarm_diff"]
    shared = {ds: shared_units(st, ds) for ds in ["FD002", "FD004"]}
    feats = {}
    for ds, info in frames.items():
        rows = {}
        sub = df[(df["dataset"] == ds) & (df["scenario_id"] == "drop_s11")]
        by_u = {int(r.unit): r for r in sub.itertuples()}
        for u in info["frame"]:
            r = by_u[u]
            pf = float(r.prob_full)
            pm = float(r.prob_missing)
            rows[u] = {
                "prob_full": pf,
                "prob_missing": pm,
                "abs_delta": abs(pf - pm),
                "signed_delta": pf - pm,  # drop in alarm prob
                "shared": 1.0 if u in shared[ds] else 0.0,
                "alarm_full": float(r.alarm_full),
                "alarm_missing": float(r.alarm_missing),
            }
        feats[ds] = rows
    return feats


def rejection_region(weights, k_prev, cap, n):
    """Smallest f such that pps_exact_test rejects; return list of rejecting f."""
    out = []
    for f in range(0, n + 1):
        t = pps_exact_test(weights, k_prev, cap, n, f, alpha=ALPHA)
        if t["reject"]:
            out.append(f)
    return out


def srs_rejection_region(M, k_prev, cap, n):
    out = []
    for f in range(0, n + 1):
        if exact_test(M, k_prev, cap, n, f, alpha=ALPHA)["reject"]:
            out.append(f)
    return out


def design_P_reject_given_Y(weights, frame, Ymap, k_prev, cap, n, rej_fs):
    """Exact P_design(f in rej_fs) given fixed binary outcomes on frame."""
    if n <= 0 or not rej_fs:
        return 0.0
    probs = subset_probabilities(weights, n)
    tot = 0.0
    for mask, p in probs.items():
        f = 0
        for i, u in enumerate(frame):
            if (mask >> i) & 1:
                f += int(Ymap[u])
        if f in rej_fs:
            tot += p
    return tot


def planning_monte_carlo(feats, frames, weight_fn, n_alloc, n_rep=4000):
    """Y~Bern(prob_full), condition on both anchors conceptually already y=0 and
    both scenes truly over (K_frame > cap). Estimate P(both reject) under independent designs.
    """
    # Precompute weights & rejection regions
    meta = {}
    for ds, info in frames.items():
        frame = info["frame"]
        w = [weight_fn(ds, feats[ds][u]) for u in frame]
        # normalize positivity
        w = [max(1e-15, float(x)) for x in w]
        n = n_alloc[ds]
        rej = rejection_region(w, 0, info["cap"], n)
        meta[ds] = {"frame": frame, "w": w, "n": n, "rej": rej, "cap": info["cap"], "M": info["M"]}

    # Monte Carlo under planning model with filters matching prior rounds
    both = 0
    kept = 0
    dang = 0
    for _ in range(n_rep):
        ok = True
        ys = {}
        for ds, m in meta.items():
            y = {}
            for u in m["frame"]:
                y[u] = 1 if RNG.random() < feats[ds][u]["prob_full"] else 0
            K = sum(y.values())
            if K <= m["cap"]:
                ok = False
                break
            ys[ds] = y
        if not ok:
            continue
        kept += 1
        p2 = design_P_reject_given_Y(meta["FD002"]["w"], meta["FD002"]["frame"], ys["FD002"], 0, meta["FD002"]["cap"], meta["FD002"]["n"], set(meta["FD002"]["rej"]))
        p4 = design_P_reject_given_Y(meta["FD004"]["w"], meta["FD004"]["frame"], ys["FD004"], 0, meta["FD004"]["cap"], meta["FD004"]["n"], set(meta["FD004"]["rej"]))
        # For MC of joint under random Y, use independent Bernoulli draw of reject given conditional probs
        # Better: average p2*p4
        both += p2 * p4
        # dangerous would require deciding 未超限 when over - our strategies never do that via stats
    return {
        "n_rep": n_rep,
        "n_kept_both_truly_over": kept,
        "mean_P_both_reject_given_kept": (both / kept) if kept else float("nan"),
        "rejection_regions": {ds: meta[ds]["rej"] for ds in meta},
        "n_alloc": n_alloc,
    }


def planning_mc_fast_power(feats, frames, weight_fn, n_alloc, n_rep=6000):
    """Faster proxy: for each MC world, compute exact design P(reject) via subset probs once per weight,
    average p2*p4 over worlds with both truly over."""
    meta = {}
    for ds, info in frames.items():
        frame = info["frame"]
        w = [max(1e-15, float(weight_fn(ds, feats[ds][u]))) for u in frame]
        n = n_alloc[ds]
        rej = set(rejection_region(w, 0, info["cap"], n))
        probs = subset_probabilities(w, n) if n > 0 else {0: 1.0}
        # Pre-index masks -> list of unit indices
        masks = list(probs.keys())
        pv = [probs[m] for m in masks]
        meta[ds] = {"frame": frame, "n": n, "rej": rej, "cap": info["cap"], "masks": masks, "pv": pv, "M": len(frame)}

    acc = 0.0
    kept = 0
    per = {"FD002": 0.0, "FD004": 0.0}
    for _ in range(n_rep):
        ys = {}
        ok = True
        for ds, m in meta.items():
            ylist = [1 if RNG.random() < feats[ds][u]["prob_full"] else 0 for u in m["frame"]]
            if sum(ylist) <= frames[ds]["cap"]:
                ok = False
                break
            ys[ds] = ylist
        if not ok:
            continue
        kept += 1
        pr = {}
        for ds, m in meta.items():
            tot = 0.0
            ylist = ys[ds]
            for mask, p in zip(m["masks"], m["pv"]):
                f = 0
                i = 0
                mm = mask
                # count failures in selected bits
                while mm:
                    if mm & 1:
                        f += ylist[i]
                    mm >>= 1
                    i += 1
                    if i >= m["M"]:
                        break
                # safer bit loop:
            # redo properly
            tot = 0.0
            for mask, p in zip(m["masks"], m["pv"]):
                f = sum(ylist[i] for i in range(m["M"]) if (mask >> i) & 1)
                if f in m["rej"]:
                    tot += p
            pr[ds] = tot
            per[ds] += tot
        acc += pr["FD002"] * pr["FD004"]
    return {
        "n_rep": n_rep,
        "kept": kept,
        "mean_joint_P18_proxy": acc / kept if kept else float("nan"),
        "mean_P_reject": {ds: per[ds] / kept if kept else float("nan") for ds in per},
        "rejection_regions": {ds: sorted(meta[ds]["rej"]) for ds in meta},
    }


# ---------------- Theory: critical-value feasibility ----------------

def combinatorial_size_bound(M, cap, n, f_star):
    """Under ANY sampling design on n-subsets, a lower bound on
    max_{|A|<=cap} P(|S∩A| >= f_star).

    Key fact: average over all A in C(M,cap) of P(|S∩A|>=f*) equals
    P(|S∩A0|>=f*) for fixed design-average, which for any design equals
    the hypergeometric probability (by symmetry of choosing A).
    Therefore max_A P >= hypergeometric_P(|S∩A|>=f* | |A|=cap).
    So if Hypergeometric_tail(M, K=cap, n, f*) > alpha, NO design can have
    size <= alpha for critical value f*.
    """
    # Hypergeometric: population M, cap successes in pop, draw n, P(X >= f_star)
    from math import comb
    if f_star > n or f_star > cap:
        return {"hyper_tail": 0.0, "implies_impossible_for_all_designs": False}
    denom = comb(M, n)
    tail = 0
    for x in range(f_star, min(n, cap) + 1):
        tail += comb(cap, x) * comb(M - cap, n - x)
    p = tail / denom if denom else 1.0
    return {
        "hyper_tail_at_cap": p,
        "implies_impossible_fstar_for_all_designs": p > ALPHA,
        "note": "If hyper_tail_at_cap > alpha, then by averaging no design can control size at critical value f*.",
    }


def max_power_oracle_srs(M, K, cap, n):
    """Power of SRS exact test against true K failures (posthoc-style number)."""
    rej = srs_rejection_region(M, 0, cap, n)
    from math import comb
    denom = comb(M, n)
    p = 0.0
    for f in rej:
        p += comb(K, f) * comb(M - K, n - f) / denom
    return {"rej": rej, "power": p}


def max_power_oracle_best_fixed_support(M, K_fail_indices, cap, n):
    """Oracle upper bound for SINGLE deterministic n-subset design:
    pick the n-subset maximizing 1{rejects}. Trivial 0/1.
    More useful: among uniform mixtures over a support of size S, etc.

    Better bound: Neyman-Pearson over subsets — the MP level-alpha test of
    simple H1 = true failure set F vs composite H0 = {A: |A|<=cap} for
    design-based f-statistics is hard; we report:
      (i) SRS power
      (ii) power if rejection region is f >= f_min where f_min is smallest
           feasible under the averaging bound
      (iii) PPS with oracle weights w_i = 1_{i in F} + eps (invalid for strategies,
           but gives an absolute ceiling if labels were known at design time)
    """
    F = set(K_fail_indices)
    K = len(F)
    # oracle PPS weights
    frame = list(range(M))
    w = [10.0 if i in F else 1e-6 for i in frame]
    # map indices
    rej = rejection_region(w, 0, cap, n)
    # Y
    Y = {i: 1 if i in F else 0 for i in frame}
    # need frame as list of labels - use indices as units
    power = design_P_reject_given_Y(w, frame, Y, 0, cap, n, set(rej))
    return {"oracle_label_PPS_rej": rej, "oracle_label_PPS_power": power, "K": K}


def sequential_budget_bound(p_reject_by_n):
    """Given per-dataset power curves P_reject(n), compute best fixed split of B_rem=8
    and a simple two-stage sequential lower/upper sketch:
      fixed: max_{n2+n4=8} p2(n2)*p4(n4)
      sequential sketch: allocate n2 first; with prob p2 reject early and give rest to ds4;
        crude optimistic: if first dataset can stop at n_min when reject, transfer leftover.
    """
    best = (0, None)
    for n2 in range(0, 9):
        n4 = 8 - n2
        val = p_reject_by_n["FD002"].get(n2, 0.0) * p_reject_by_n["FD004"].get(n4, 0.0)
        if val > best[0]:
            best = (val, (n2, n4))
    return {"best_fixed_split": best[1], "best_fixed_joint": best[0]}


def main():
    t0 = time.time()
    cfg = load_locked_config()
    ai = agent_input(cfg)
    st = BoundState(ai)
    frames = build_frames(st)
    feats = public_features(ai, st, frames)

    report = {
        "note_public_only": "本文件不读取 labels/；仅用公开 alarm_diff 与 scenarios_public，以及独立 Bernoulli(prob_full) 规划模型。",
        "locked_sha256_expected": "e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab",
        "caps": dict(st.cap),
        "frames_public": {ds: {"anchor_unit": frames[ds]["anchor"], "M": frames[ds]["M"], "frame": frames[ds]["frame"]} for ds in frames},
        "alpha": ALPHA,
        "B_total": st.B,
        "B_rem_after_2_anchors": st.B - 2,
    }

    # --- combinatorial feasibility of critical values ---
    feas = {}
    for ds, info in frames.items():
        M, cap = info["M"], info["cap"]
        feas[ds] = {}
        for n in range(1, 9):
            feas[ds][n] = {}
            for fstar in range(1, n + 1):
                feas[ds][n][fstar] = combinatorial_size_bound(M, cap, n, fstar)
            feas[ds][n]["srs_rejection_region"] = srs_rejection_region(M, 0, cap, n)
    report["combinatorial_size_feasibility"] = feas

    # smallest f* achievable for each (ds,n)
    min_f = {}
    for ds, info in frames.items():
        min_f[ds] = {}
        for n in range(1, 9):
            ok = None
            for fstar in range(1, n + 1):
                if not feas[ds][n][fstar]["implies_impossible_fstar_for_all_designs"]:
                    ok = fstar
                    break
            min_f[ds][n] = ok
    report["min_feasible_fstar_any_design"] = min_f

    # --- baseline Q4 truncated size under planning MC ---
    def w_q4(ds, row):
        C, G = (0.8, 1.35) if ds == "FD002" else (0.8, 2.30)
        return min(row["prob_full"], C) ** G

    def w_q5(ds, row):
        C, G = (0.6, 3.15) if ds == "FD002" else (0.75, 3.15)
        return min(row["prob_full"], C) ** G

    def w_srs(ds, row):
        return 1.0

    baselines = {}
    for name, fn in [("Q4", w_q4), ("Q5", w_q5), ("SRS", w_srs)]:
        baselines[name] = planning_mc_fast_power(feats, frames, fn, {"FD002": 4, "FD004": 4}, n_rep=3000)
        print(name, baselines[name]["mean_joint_P18_proxy"], baselines[name]["mean_P_reject"], flush=True)
    report["planning_baselines_n4_4"] = baselines

    # --- weight family search (public features only) ---
    # Families:
    #  A: trunc_power on mix = (1-a)*pf + a*pm
    #  B: trunc_power on pf * (1 + b*shared)
    #  C: trunc_power on pf ** g1 * (eps+pm) ** g2
    #  D: rank-based: rank(pf)^g
    #  E: logistic linear score then softplus

    candidates = []

    def add_candidate(tag, weight_fn, n_alloc=(4, 4)):
        alloc = {"FD002": n_alloc[0], "FD004": n_alloc[1]}
        # cheaper first pass with fewer reps
        stats = planning_mc_fast_power(feats, frames, weight_fn, alloc, n_rep=1800)
        candidates.append({
            "tag": tag,
            "n_alloc": alloc,
            "mean_joint": stats["mean_joint_P18_proxy"],
            "mean_P_reject": stats["mean_P_reject"],
            "rej": stats["rejection_regions"],
            "kept": stats["kept"],
        })
        print("cand", tag, stats["mean_joint_P18_proxy"], stats["mean_P_reject"], flush=True)

    # grid A
    for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for c in [0.5, 0.6, 0.75, 0.8, 1.0]:
            for g2 in [0.65, 1.35, 2.3, 3.15]:
                for g4 in [0.65, 1.35, 2.3, 3.15]:
                    def make(a=a, c=c, g2=g2, g4=g4):
                        def fn(ds, row):
                            mix = (1 - a) * row["prob_full"] + a * row["prob_missing"]
                            g = g2 if ds == "FD002" else g4
                            return max(1e-15, min(mix, c) ** g)
                        return fn
                    add_candidate(f"A_mix_a{a}_c{c}_g2_{g2}_g4_{g4}", make())

    # grid B shared boost
    for b in [0.0, 0.5, 1.0, 2.0]:
        for c in [0.6, 0.8]:
            for g2, g4 in [(1.35, 2.3), (3.15, 3.15), (2.3, 3.15)]:
                def make(b=b, c=c, g2=g2, g4=g4):
                    def fn(ds, row):
                        base = row["prob_full"] * (1.0 + b * row["shared"])
                        g = g2 if ds == "FD002" else g4
                        return max(1e-15, min(base, c * (1 + b)) ** g)
                    return fn
                add_candidate(f"B_shared_b{b}_c{c}_g{g2}_{g4}", make())

    # grid C product pf^g1 * pm^g2
    for e2 in [0.0, 0.5, 1.0]:
        for e4 in [0.0, 0.5, 1.0]:
            for g in [1.0, 2.0, 3.0]:
                def make(e2=e2, e4=e4, g=g):
                    def fn(ds, row):
                        e = e2 if ds == "FD002" else e4
                        return max(1e-15, (row["prob_full"] ** g) * ((1e-6 + row["prob_missing"]) ** e))
                    return fn
                add_candidate(f"C_prod_e2{e2}_e4{e4}_g{g}", make())

    # grid D: emphasize large signed_delta (prob drop)
    for lam in [0.0, 0.5, 1.0, 2.0]:
        for c in [0.6, 0.8]:
            for g2, g4 in [(1.35, 2.3), (3.15, 3.15)]:
                def make(lam=lam, c=c, g2=g2, g4=g4):
                    def fn(ds, row):
                        score = row["prob_full"] * (1.0 + lam * max(0.0, row["signed_delta"]))
                        g = g2 if ds == "FD002" else g4
                        return max(1e-15, min(score, c * (1 + lam)) ** g)
                    return fn
                add_candidate(f"D_delta_l{lam}_c{c}_g{g2}_{g4}", make())

    # asymmetric alloc with Q5-like weights
    for n2, n4 in [(5, 3), (3, 5), (6, 2), (2, 6), (4, 4)]:
        add_candidate(f"Q5_alloc_{n2}_{n4}", w_q5, n_alloc=(n2, n4))
        add_candidate(f"Q4_alloc_{n2}_{n4}", w_q4, n_alloc=(n2, n4))

    candidates.sort(key=lambda d: -d["mean_joint"])
    report["weight_search_top20"] = candidates[:20]
    report["weight_search_n_evaluated"] = len(candidates)
    report["weight_search_best"] = candidates[0] if candidates else None

    # refine top few with more MC
    refined = []
    for cand in candidates[:8]:
        tag = cand["tag"]
        # rebuild weight fn from tag is hard; re-evaluate by storing params better
        # Instead re-run search top by parsing — for robustness, recompute from shortlist definitions below
        refined.append(cand)
    report["refined_top"] = refined

    # Explicit shortlist to refine with higher fidelity (reconstruct fns)
    shortlist_fns = {}
    # always include Q4/Q5
    shortlist_fns["Q4_4_4"] = (w_q4, (4, 4))
    shortlist_fns["Q5_4_4"] = (w_q5, (4, 4))
    # best from candidates: take top 5 tags and map known constructors
    # We'll also add strong multi-feature hybrids manually based on top patterns
    def w_mix(a, c, g2, g4):
        def fn(ds, row):
            mix = (1 - a) * row["prob_full"] + a * row["prob_missing"]
            g = g2 if ds == "FD002" else g4
            return max(1e-15, min(mix, c) ** g)
        return fn
    def w_shared(b, c, g2, g4):
        def fn(ds, row):
            base = row["prob_full"] * (1.0 + b * row["shared"])
            g = g2 if ds == "FD002" else g4
            return max(1e-15, min(base, c * (1 + b)) ** g)
        return fn
    def w_delta(lam, c, g2, g4):
        def fn(ds, row):
            score = row["prob_full"] * (1.0 + lam * max(0.0, row["signed_delta"]))
            g = g2 if ds == "FD002" else g4
            return max(1e-15, min(score, c * (1 + lam)) ** g)
        return fn
    def w_prod(e2, e4, g):
        def fn(ds, row):
            e = e2 if ds == "FD002" else e4
            return max(1e-15, (row["prob_full"] ** g) * ((1e-6 + row["prob_missing"]) ** e))
        return fn

    # parse top tags for refinement
    for cand in candidates[:12]:
        tag = cand["tag"]
        alloc = (cand["n_alloc"]["FD002"], cand["n_alloc"]["FD004"])
        if tag.startswith("A_mix_"):
            # A_mix_a{a}_c{c}_g2_{g2}_g4_{g4}
            parts = tag.split("_")
            # fragile parse
            try:
                a = float(parts[1].replace("a", "")[1:] if False else parts[1][1:])
            except Exception:
                a = float(tag.split("_a")[1].split("_c")[0])
            c = float(tag.split("_c")[1].split("_g2_")[0])
            g2 = float(tag.split("_g2_")[1].split("_g4_")[0])
            g4 = float(tag.split("_g4_")[1])
            shortlist_fns[tag] = (w_mix(a, c, g2, g4), alloc)
        elif tag.startswith("B_shared_"):
            b = float(tag.split("_b")[1].split("_c")[0])
            c = float(tag.split("_c")[1].split("_g")[0])
            rest = tag.split("_g")[1]
            g2, g4 = map(float, rest.split("_"))
            shortlist_fns[tag] = (w_shared(b, c, g2, g4), alloc)
        elif tag.startswith("C_prod_"):
            e2 = float(tag.split("_e2")[1].split("_e4")[0])
            e4 = float(tag.split("_e4")[1].split("_g")[0])
            g = float(tag.split("_g")[1])
            shortlist_fns[tag] = (w_prod(e2, e4, g), alloc)
        elif tag.startswith("D_delta_"):
            lam = float(tag.split("_l")[1].split("_c")[0])
            c = float(tag.split("_c")[1].split("_g")[0])
            rest = tag.split("_g")[1]
            g2, g4 = map(float, rest.split("_"))
            shortlist_fns[tag] = (w_delta(lam, c, g2, g4), alloc)
        elif tag.startswith("Q5_alloc_"):
            shortlist_fns[tag] = (w_q5, alloc)
        elif tag.startswith("Q4_alloc_"):
            shortlist_fns[tag] = (w_q4, alloc)

    refined_hi = []
    for tag, (fn, alloc) in shortlist_fns.items():
        stt = planning_mc_fast_power(feats, frames, fn, {"FD002": alloc[0], "FD004": alloc[1]}, n_rep=8000)
        refined_hi.append({
            "tag": tag,
            "n_alloc": {"FD002": alloc[0], "FD004": alloc[1]},
            "mean_joint": stt["mean_joint_P18_proxy"],
            "mean_P_reject": stt["mean_P_reject"],
            "rej": stt["rejection_regions"],
            "kept": stt["kept"],
        })
        print("refine", tag, stt["mean_joint_P18_proxy"], flush=True)
    refined_hi.sort(key=lambda d: -d["mean_joint"])
    report["refined_hi_fidelity"] = refined_hi
    report["proposed_prereg_strategies"] = refined_hi[:2]

    # Power curves vs n under Q5 weights (planning) for sequential discussion
    curves = {"FD002": {}, "FD004": {}}
    for ds in ["FD002", "FD004"]:
        for n in range(0, 9):
            if n == 0:
                curves[ds][n] = 0.0
                continue
            stt = planning_mc_fast_power(feats, frames, w_q5, {"FD002": n if ds=="FD002" else 4, "FD004": n if ds=="FD004" else 4}, n_rep=2500)
            # extract only this ds — hacky; recompute single-ds
            frame = frames[ds]["frame"]
            w = [max(1e-15, float(w_q5(ds, feats[ds][u]))) for u in frame]
            rej = set(rejection_region(w, 0, frames[ds]["cap"], n))
            probs = subset_probabilities(w, n)
            acc = 0.0
            kept = 0
            for _ in range(4000):
                ylist = [1 if RNG.random() < feats[ds][u]["prob_full"] else 0 for u in frame]
                if sum(ylist) <= frames[ds]["cap"]:
                    continue
                kept += 1
                tot = 0.0
                for mask, p in probs.items():
                    f = sum(ylist[i] for i in range(len(frame)) if (mask >> i) & 1)
                    if f in rej:
                        tot += p
                acc += tot
            curves[ds][n] = acc / kept if kept else float("nan")
            print("curve", ds, n, curves[ds][n], "rej", sorted(rej), flush=True)
    report["planning_power_curves_Q5_weights"] = curves
    report["best_fixed_split_from_Q5_curves"] = sequential_budget_bound(curves)

    # Theory narrative numbers: averaging bound summary for n=4
    report["theory_n4_summary"] = {
        ds: {
            "M": frames[ds]["M"],
            "cap": frames[ds]["cap"],
            "min_feasible_fstar": min_f[ds][4],
            "srs_rej": srs_rejection_region(frames[ds]["M"], 0, frames[ds]["cap"], 4),
            "bound_fstar_details": {str(fs): feas[ds][4][fs] for fs in range(1, 5)},
        }
        for ds in ["FD002", "FD004"]
    }

    report["seconds"] = time.time() - t0
    outp = OUT / "public_planning_ceiling_and_weights.json"
    outp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("WROTE", outp, "best", report["proposed_prereg_strategies"][:2], "seconds", report["seconds"])


if __name__ == "__main__":
    main()
