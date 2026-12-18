#!/usr/bin/env python3
"""Round-14A PUBLIC-ONLY design search (analysis_round14a_budget_strat/).
Reads only public/ via round-9/13 helpers. No labels/, no frozen truth.

Explores:
  A) Fixed asymmetric allocations (n2,n4) with per-(ds,n) best trunc/logistic/Q4 sizes
     (reuses round-13 fast parts when present; recomputes probe/strat designs here).
  B) Deterministic high-prob probe + remaining sequential PPS (exact design test with updated k_prev).
  C) Public-probability stratified PPS (High/Low by threshold tau) + conservative stratified exact test.
  D) Soft-exclusive: PPS on units with prob_full >= tau only, with valid lower-bound PPS exact test
     (H0 on that sub-frame: K_sub <= cap - k_prev).

Planning model: Y_i ~ indep Bernoulli(public prob_full); conditional on V1 anchors returning 0.
Planning power is NOT a guarantee. Selection uses planning joint P(both drop_s11 correct).
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis_round9"))
sys.path.insert(0, "/workspace/turbofan-audit-r13")

from agents.r9_common import subset_probabilities, pps_exact_test  # noqa: E402
from pps_enum_public_round9 import pf, frame_after_anchor  # noqa: E402
import fast_eval_round13 as FE  # noqa: E402
import design_vec3c_public_round13 as D  # noqa: E402

ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}
Q4 = {"FD002": (0.8, 1.35), "FD004": (0.8, 2.30)}


def trunc_w(ds, fr, c, g):
    return [min(pf[(ds, u)], c) ** g for u in fr]


def logistic_w(ds, fr, a, b):
    # same as round13: w = sigmoid(a*(p-b))
    out = []
    for u in fr:
        p = pf[(ds, u)]
        out.append(1.0 / (1.0 + math.exp(-a * (p - b))))
    return out


def power_w(ds, fr, g):
    return [pf[(ds, u)] ** g for u in fr]


def eval_plain(ds, n, w, k_prev=0):
    return FE.evaluate_w(ds, n, w, k_prev=k_prev)


def eval_probe_then_pps(ds, n_total, w_fn, probe_chooser="max_prob"):
    """Deterministic probe of one frame unit, then PPS of size n_total-1 on the remainder.
    Exact test uses k_prev = Y_probe (anchors assumed 0 and already removed from frame).
    """
    fr0 = list(frame_after_anchor(ds))
    if n_total < 2 or len(fr0) < 2:
        return {"plan_P_correct": 0.0, "note": "too_small"}
    if probe_chooser == "max_prob":
        probe = max(fr0, key=lambda u: (pf[(ds, u)], -u))
    elif probe_chooser == "min_prob":
        probe = min(fr0, key=lambda u: (pf[(ds, u)], u))
    else:
        raise ValueError(probe_chooser)
    p_pr = pf[(ds, probe)]
    fr1 = [u for u in fr0 if u != probe]
    n = n_total - 1
    # For each probe outcome y in {0,1}, evaluate PPS on fr1 with k_prev=y.
    # FE.evaluate_w uses frame_after_anchor(ds) internally — cannot pass custom frame.
    # So implement local evaluation with custom frame.
    plan = 0.0
    detail = {}
    for y, py in [(1, p_pr), (0, 1 - p_pr)]:
        if py <= 0:
            continue
        w = w_fn(ds, fr1)
        r = evaluate_custom_frame(ds, fr1, n, w, k_prev=y)
        # Also need planning correctness accounting for probe contribution to K:
        # evaluate_custom_frame already uses k_prev and CAP[ds] for total K = k_prev + K_rem.
        # When probe y=1, k_prev=1 means total known failures before PPS include the probe — correct.
        # When probe y=0, probe is a known non-failure; it is NOT in fr1, and k_prev=0 — correct
        # (total K = 0 + K_in_fr1; probe doesn't add to K).
        plan += py * r["plan_P_correct"]
        detail[f"probe_y{y}"] = {
            "py": py,
            "plan_P_correct": r["plan_P_correct"],
            "rejection_region_f": r["rejection_region_f"],
            "max_p_by_f": r["max_p_by_f"],
        }
    return {
        "plan_P_correct": float(plan),
        "probe": probe,
        "probe_prob": p_pr,
        "n_pps": n,
        "frame_M0": len(fr0),
        "frame_M1": len(fr1),
        "by_probe": detail,
    }


def evaluate_custom_frame(ds, fr, n, w, k_prev=0):
    """Same as FE.evaluate_w but on an explicit frame list (not frame_after_anchor)."""
    import ctypes

    M = len(fr)
    n = min(n, M)
    c = CAP[ds] - k_prev
    pr = subset_probabilities(list(w), n)
    masks = np.array(list(pr), dtype=np.uint32)
    probs = np.ascontiguousarray([pr[int(m)] for m in masks], dtype=np.float64)
    S = len(masks)
    h0 = np.array(
        [sum(1 << i for i in s) for k in range(0, max(c, -1) + 1) for s in itertools.combinations(range(M), k)],
        dtype=np.uint32,
    )
    mp = np.zeros(n + 1)
    FE.lib.maxp(S, len(h0), masks.ctypes.data, probs.ctypes.data, h0.ctypes.data, n, mp.ctypes.data)
    maxp = {f: float(min(1.0, mp[f])) for f in range(n + 1)}
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    bits = np.ascontiguousarray(((masks[:, None].astype(np.int64) >> np.arange(M)[None, :]) & 1).astype(np.uint8))
    pfr = np.ascontiguousarray([pf[(ds, u)] for u in fr], dtype=np.float64)
    Din = np.zeros((S, n + 1))
    FE.lib.pb_hist(S, M, bits.ctypes.data, pfr.ctypes.data, n, 0, Din.ctypes.data)
    R = M - n
    Drest = np.zeros((S, R + 1))
    FE.lib.pb_hist(S, M, bits.ctypes.data, pfr.ctypes.data, R, 1, Drest.ctypes.data)
    coef = np.zeros((S, n + 1))
    for f in range(n + 1):
        k11 = k_prev + f
        if k11 > CAP[ds] or f in rej:
            m = CAP[ds] - k11 + 1
            if m <= 0:
                coef[:, f] = 1.0
            elif m <= R:
                coef[:, f] = Drest[:, m:].sum(axis=1)
    p_correct = float((probs * (Din * coef).sum(axis=1)).sum())
    return {
        "rejection_region_f": rej,
        "max_p_by_f": {str(f): maxp[f] for f in range(n + 1)},
        "plan_P_correct": p_correct,
        "M": M,
        "n": n,
        "k_prev": k_prev,
    }


def stratified_exact_pps_plan(ds, n_H, n_L, tau, gamma=1.0, c_trunc=None):
    """Split frame by pf>=tau (High) vs rest (Low). Sequential PPS within each stratum (size p**gamma or trunc).
    Test statistic T = f_H + f_L. p-value = max over H0 compositions K_H+K_L <= cap of P(T>=T_obs).
    (This is a valid exact level-alpha test; slightly different from r7's M*f/n statistic.)
    Planning under Bern(p).
    """
    fr = list(frame_after_anchor(ds))
    H = [u for u in fr if pf[(ds, u)] >= tau]
    L = [u for u in fr if pf[(ds, u)] < tau]
    n_H = min(n_H, len(H))
    n_L = min(n_L, len(L))
    if n_H + n_L == 0:
        return {"plan_P_correct": 0.0, "note": "empty"}
    if len(H) == 0 or (n_H > 0 and len(H) < n_H):
        return {"plan_P_correct": 0.0, "note": "H_too_small", "M_H": len(H), "M_L": len(L)}
    if n_L > 0 and len(L) < n_L:
        return {"plan_P_correct": 0.0, "note": "L_too_small", "M_H": len(H), "M_L": len(L)}

    def w_of(units):
        if c_trunc is None:
            return [pf[(ds, u)] ** gamma for u in units]
        return [min(pf[(ds, u)], c_trunc) ** gamma for u in units]

    # Design probs for subsets in each stratum
    def subset_list(units, n, weights):
        if n == 0:
            return [(frozenset(), 1.0)]
        pr = subset_probabilities(weights, n)
        # map bitmasks to frozensets of units
        out = []
        for m, p in pr.items():
            idx = [i for i in range(len(units)) if (m >> i) & 1]
            out.append((frozenset(units[i] for i in idx), p))
        return out

    wH = w_of(H) if H else []
    wL = w_of(L) if L else []
    subH = subset_list(H, n_H, wH) if n_H > 0 else [(frozenset(), 1.0)]
    subL = subset_list(L, n_L, wL) if n_L > 0 else [(frozenset(), 1.0)]

    # Precompute for each (SH, SL) the design prob and then planning over Y
    # H0: enumerate compositions
    cap = CAP[ds]
    MH, ML = len(H), len(L)

    # For size check / rejection region on T=fH+fL:
    # For each possible (fH, fL), compute max_{KH+KL<=cap} P(T* >= fH+fL | KH, KL)
    # Under independent hypergeometric-like PPS: need P(fH>=? ) convolved — actually for each composition,
    # fH ~ design given failure set in H, etc. Worst case over failure SETS not just counts for PPS!
    # Full exact PPS stratified test over all failure sets is expensive.
    # VALID conservative shortcut used here: treat within-stratum sampling design-probs,
    # and for H0 take max over all failure sets with |A_H|+|A_L|<=cap of P(fH(SH)+fL(SL) >= T_obs | A).
    # Enumerating all failure sets: sum_k C(MH+ML, k) for k<=cap — for MH=15,ML=5,cap=5 ~ C(20,5) same order.
    # We'll do it with bit masks on combined indexing.

    units = H + L
    M = len(units)
    # Build all sample pairs with probs
    samples = []  # (set_indices_in_units, prob, nH_draw_mask stuff)
    index = {u: i for i, u in enumerate(units)}
    for sH, pH in subH:
        for sL, pL in subL:
            chosen = [index[u] for u in sH] + [index[u] for u in sL]
            samples.append((chosen, pH * pL))

    # H0 failure sets as bitmasks on units
    h0_masks = []
    for k in range(0, cap + 1):
        for comb in itertools.combinations(range(M), k):
            m = 0
            for i in comb:
                m |= 1 << i
            h0_masks.append(m)

    # For each sample, f under each H0 = popcount(sample_mask & h0)
    # rejection region on T
    maxp_by_T = {t: 0.0 for t in range(n_H + n_L + 1)}
    # Convert samples to masks
    smasks = []
    sprobs = []
    for ch, p in samples:
        m = 0
        for i in ch:
            m |= 1 << i
        smasks.append(m)
        sprobs.append(p)
    for h0 in h0_masks:
        # distribution of T under this h0
        dist = {}
        for sm, p in zip(smasks, sprobs):
            t = bin(sm & h0).count("1")
            dist[t] = dist.get(t, 0.0) + p
        # tails
        surv = 0.0
        for t in range(n_H + n_L, -1, -1):
            surv += dist.get(t, 0.0)
            if surv > maxp_by_T[t]:
                maxp_by_T[t] = surv
    rej_T = [t for t in range(n_H + n_L + 1) if maxp_by_T[t] <= ALPHA + 1e-12]

    # Planning P(correct)
    # For each sample and each Y on sampled units, weight by Bern; rest Poisson-binomial
    p_correct = 0.0
    pfr = [pf[(ds, u)] for u in units]
    for sm, pdes in zip(smasks, sprobs):
        chosen_idx = [i for i in range(M) if (sm >> i) & 1]
        rest_idx = [i for i in range(M) if not ((sm >> i) & 1)]
        n = len(chosen_idx)
        # enumerate 2^n outcomes on chosen — n<=6 typically
        for bits in range(1 << n):
            wt = pdes
            f = 0
            k_samp = 0
            for j, i in enumerate(chosen_idx):
                y = (bits >> j) & 1
                wt *= pfr[i] if y else (1 - pfr[i])
                f += y
                k_samp += y
            # rest failures dist
            drest = np.array([1.0])
            for i in rest_idx:
                p = pfr[i]
                nd = np.zeros(len(drest) + 1)
                nd[:-1] += drest * (1 - p)
                nd[1:] += drest * p
                drest = nd
            # correct if (k_samp > cap) or (f in rej via T=f) AND truth K>cap
            # truth K = k_samp + K_rest; P(K>cap) = P(K_rest >= cap - k_samp + 1)
            thr = cap - k_samp + 1
            if thr <= 0:
                pt = 1.0
            elif thr >= len(drest):
                pt = 0.0
            else:
                pt = float(drest[thr:].sum())
            reject = (k_samp > cap) or (f in rej_T)
            if reject:
                p_correct += wt * pt

    return {
        "plan_P_correct": float(p_correct),
        "M_H": MH,
        "M_L": ML,
        "n_H": n_H,
        "n_L": n_L,
        "tau": tau,
        "rejection_region_T": rej_T,
        "max_p_by_T": {str(k): float(v) for k, v in maxp_by_T.items()},
        "H_units": H,
        "L_units": L,
    }


def soft_exclusive_pps_plan(ds, n, tau, gamma=1.0, c_trunc=0.8):
    """PPS only within {u in frame: pf>=tau}. Valid test: lower-bound K >= k_sub, so
    reject H0: K<=cap if exact PPS test rejects H0: K_sub <= cap (k_prev=0).
    """
    fr0 = list(frame_after_anchor(ds))
    sub = [u for u in fr0 if pf[(ds, u)] >= tau]
    if len(sub) < n or n <= 0:
        return {"plan_P_correct": 0.0, "note": "sub_too_small", "M_sub": len(sub)}
    if c_trunc is None:
        w = [pf[(ds, u)] ** gamma for u in sub]
    else:
        w = [min(pf[(ds, u)], c_trunc) ** gamma for u in sub]
    # evaluate on sub-frame with CAP[ds] (valid conservative)
    r = evaluate_custom_frame(ds, sub, n, w, k_prev=0)
    # BUT plan_P_correct from evaluate_custom_frame treats sub as the whole population for truth K.
    # Truth K_total = K_sub + K_out. Correct decision requires K_total > cap.
    # Our reject only proves K_sub > cap, which implies K_total > cap — so when we reject, we are correct
    # whenever K_sub > cap. When K_sub <= cap < K_total we may fail to reject (conservative miss) —
    # planning should use P(reject and K_total > cap). Since reject => K_sub > cap => K_total > cap,
    # plan_P_correct = P(reject) under the model restricted... actually evaluate_custom_frame's
    # plan_P_correct = P(reject and K_sub > cap). Since reject=>K_sub>cap almost by test validity
    # (plus conservative path), and K_sub>cap => K_total>cap, this equals P(reject and K_total>cap)
    # when outside units don't matter. Good — but it UNDERSTATES power when K_sub<=cap<K_total and
    # we somehow reject (shouldn't under validity). So plan_P_correct is a lower bound on true planning
    # correctness for this conservative test. OK for selection.
    r = dict(r)
    r["M_sub"] = len(sub)
    r["tau"] = tau
    r["sub_units"] = sub
    return r


def load_r13_best():
    root = Path("/workspace/turbofan-audit-r13/parts_fast_round13")
    best = {}
    for ds in ("FD002", "FD004"):
        for n in range(2, 7):
            p = root / f"{ds}_n{n}.json"
            d = json.loads(p.read_text())
            # find max plan
            top = None
            for k, v in d.items():
                if not isinstance(v, dict) or "plan_P_correct" not in v:
                    continue
                if top is None or v["plan_P_correct"] > top[1]["plan_P_correct"]:
                    top = (k, v)
            best[(ds, n)] = {"key": top[0], **top[1]}
    return best


def main():
    t0 = time.time()
    out = {
        "note": "public-only round14a design; conditional on V1 anchors returning 0; planning Bernoulli(prob_full)",
        "locked_sha256_expected": "e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab",
        "alpha": ALPHA,
        "cap": CAP,
    }

    # --- A) asymmetric from r13 parts ---
    best13 = load_r13_best()
    asym = {}
    for n2, n4 in [(2, 6), (3, 5), (4, 4), (5, 3), (6, 2)]:
        b2 = best13[("FD002", n2)]
        b4 = best13[("FD004", n4)]
        joint = b2["plan_P_correct"] * b4["plan_P_correct"]
        asym[f"({n2},{n4})"] = {
            "FD002": {"n": n2, "plan": b2["plan_P_correct"], "key": b2["key"], "rej": b2.get("rejection_region_f")},
            "FD004": {"n": n4, "plan": b4["plan_P_correct"], "key": b4["key"], "rej": b4.get("rejection_region_f")},
            "plan_joint": joint,
        }
        print("asym", n2, n4, "joint", round(joint, 6), flush=True)
    out["asymmetric_from_r13"] = asym

    # Q4 reference at (4,4)
    q4_joint = None
    q4_ref = {}
    for ds, n in (("FD002", 4), ("FD004", 4)):
        c, g = Q4[ds]
        fr = frame_after_anchor(ds)
        r = eval_plain(ds, n, trunc_w(ds, fr, c, g))
        q4_ref[ds] = r
        print("Q4", ds, r["plan_P_correct"], r["rejection_region_f"], flush=True)
    q4_joint = q4_ref["FD002"]["plan_P_correct"] * q4_ref["FD004"]["plan_P_correct"]
    out["Q4_ref_4_4"] = {"per": q4_ref, "plan_joint": q4_joint}

    # --- B) probe + PPS ---
    probe_rows = []
    # weight families for remaining PPS
    weight_grid = []
    for c in (0.6, 0.75, 0.8, 0.9, 1.0):
        for g in (0.5, 1.0, 1.35, 1.5, 2.0, 2.3, 3.0, 3.15):
            weight_grid.append(("trunc", {"c": c, "gamma": g},
                                (lambda c=c, g=g: (lambda ds, fr: trunc_w(ds, fr, c, g)))()))
    for g in (0.0, 0.65, 1.0, 1.25, 2.0):
        weight_grid.append(("power", {"gamma": g},
                            (lambda g=g: (lambda ds, fr: power_w(ds, fr, g)))()))
    for a, b in ((10, 0.7), (20, 0.7), (20, 0.8), (30, 0.75)):
        weight_grid.append(("logistic", {"a": a, "b": b},
                            (lambda a=a, b=b: (lambda ds, fr: logistic_w(ds, fr, a, b)))()))

    # For each dataset and n_total in 3,4,5,6 pick best probe design
    probe_best = {}
    for ds in ("FD002", "FD004"):
        for n_total in (3, 4, 5, 6):
            best = None
            for fam, par, wfn in weight_grid:
                r = eval_probe_then_pps(ds, n_total, wfn, "max_prob")
                row = {"ds": ds, "n_total": n_total, "family": fam, "params": par, **r}
                probe_rows.append({k: v for k, v in row.items() if k != "by_probe"})
                if best is None or r["plan_P_correct"] > best["plan_P_correct"]:
                    best = row
            probe_best[(ds, n_total)] = {
                "family": best["family"],
                "params": best["params"],
                "plan_P_correct": best["plan_P_correct"],
                "probe": best["probe"],
                "probe_prob": best["probe_prob"],
                "by_probe": best["by_probe"],
                "rejection_hint": {k: v.get("rejection_region_f") for k, v in best["by_probe"].items()},
            }
            print("probe", ds, "n", n_total, "plan", round(best["plan_P_correct"], 6),
                  best["family"], best["params"], "probe", best["probe"], flush=True)

    probe_asym = {}
    for n2, n4 in [(3, 5), (4, 4), (5, 3), (4, 5), (5, 4), (3, 4), (6, 2), (2, 6)]:
        # n2+n4 must be 8 for remaining budget after 2 anchors
        if n2 + n4 != 8:
            continue
        if ( "FD002", n2) not in probe_best or ("FD004", n4) not in probe_best:
            continue
        j = probe_best[("FD002", n2)]["plan_P_correct"] * probe_best[("FD004", n4)]["plan_P_correct"]
        probe_asym[f"probe({n2},{n4})"] = {
            "FD002": probe_best[("FD002", n2)],
            "FD004": probe_best[("FD004", n4)],
            "plan_joint": j,
        }
        print("probe_asym", n2, n4, "joint", round(j, 6), flush=True)
    out["probe_best_per_ds_n"] = {f"{ds}|n={n}": v for (ds, n), v in probe_best.items()}
    out["probe_asymmetric"] = probe_asym

    # --- C) stratified PPS (coarser grid for speed) ---
    strat_best = {}
    strat_rows = []
    taus = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9]
    for ds in ("FD002", "FD004"):
        for n in (4, 5):
            best = None
            for tau in taus:
                fr = frame_after_anchor(ds)
                MH = sum(1 for u in fr if pf[(ds, u)] >= tau)
                ML = len(fr) - MH
                # allocate mostly to High
                allocs = []
                for nH in range(0, n + 1):
                    nL = n - nH
                    if nH <= MH and nL <= ML:
                        allocs.append((nH, nL))
                for nH, nL in allocs:
                    for gamma in (0.5, 1.0, 2.0):
                        for c_trunc in (None, 0.8):
                            try:
                                r = stratified_exact_pps_plan(ds, nH, nL, tau, gamma=gamma, c_trunc=c_trunc)
                            except Exception as e:
                                r = {"plan_P_correct": 0.0, "error": str(e)}
                            row = {"ds": ds, "n": n, "tau": tau, "nH": nH, "nL": nL, "gamma": gamma,
                                   "c_trunc": c_trunc, "plan": r.get("plan_P_correct", 0.0),
                                   "rej": r.get("rejection_region_T"), "MH": r.get("M_H"), "ML": r.get("M_L")}
                            strat_rows.append(row)
                            if best is None or row["plan"] > best["plan"]:
                                best = row
            strat_best[(ds, n)] = best
            print("strat", ds, n, best, flush=True)
    out["strat_best"] = {f"{ds}|n={n}": v for (ds, n), v in strat_best.items()}
    # joint for strat at (4,4) and (5,3)/(3,5)
    strat_joint = {}
    for n2, n4 in [(4, 4), (5, 3), (3, 5)]:
        if ("FD002", n2) in strat_best and ("FD004", n4) in strat_best:
            j = strat_best[("FD002", n2)]["plan"] * strat_best[("FD004", n4)]["plan"]
            strat_joint[f"({n2},{n4})"] = j
            print("strat_joint", n2, n4, round(j, 6), flush=True)
    out["strat_joint"] = strat_joint

    # --- D) soft-exclusive PPS ---
    excl_best = {}
    for ds in ("FD002", "FD004"):
        for n in (4, 5):
            best = None
            for tau in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85):
                for g in (0.5, 1.0, 1.5, 2.0, 3.0):
                    for c in (0.6, 0.8, None):
                        r = soft_exclusive_pps_plan(ds, n, tau, gamma=g, c_trunc=c)
                        row = {"ds": ds, "n": n, "tau": tau, "gamma": g, "c": c,
                               "plan": r.get("plan_P_correct", 0.0), "M_sub": r.get("M_sub"),
                               "rej": r.get("rejection_region_f")}
                        if best is None or row["plan"] > best["plan"]:
                            best = row
            excl_best[(ds, n)] = best
            print("excl", ds, n, best, flush=True)
    out["excl_best"] = {f"{ds}|n={n}": v for (ds, n), v in excl_best.items()}
    excl_joint = {}
    for n2, n4 in [(4, 4), (5, 3), (3, 5)]:
        j = excl_best[("FD002", n2)]["plan"] * excl_best[("FD004", n4)]["plan"]
        excl_joint[f"({n2},{n4})"] = j
        print("excl_joint", n2, n4, round(j, 6), flush=True)
    out["excl_joint"] = excl_joint

    # --- Selection ---
    candidates = []
    # plain asymmetric best
    for k, v in asym.items():
        candidates.append(("asym_r13best_" + k, v["plan_joint"], v))
    for k, v in probe_asym.items():
        candidates.append((k, v["plan_joint"], v))
    for k, j in strat_joint.items():
        candidates.append(("strat_" + k, j, {"plan_joint": j, "detail": {str(a): strat_best[a] for a in strat_best}}))
    for k, j in excl_joint.items():
        candidates.append(("excl_" + k, j, {"plan_joint": j}))
    candidates.append(("Q4_4_4", q4_joint, out["Q4_ref_4_4"]))

    candidates.sort(key=lambda x: -x[1])
    out["ranked_candidates"] = [{"name": n, "plan_joint": j} for n, j, _ in candidates[:20]]
    # pick top 3 DISTINCT families
    picked = []
    seen_fam = set()
    for n, j, det in candidates:
        fam = n.split("(")[0].split("_4")[0].split("_3")[0].split("_5")[0]
        # simplify family tag
        if n.startswith("probe"):
            tag = "probe"
        elif n.startswith("strat"):
            tag = "strat"
        elif n.startswith("excl"):
            tag = "excl"
        elif n.startswith("asym"):
            tag = "asym"
        elif n.startswith("Q4"):
            tag = "Q4"
        else:
            tag = n
        if tag in seen_fam and tag != "probe":
            # allow multiple probe allocs only if among top
            if tag != "probe":
                continue
        if tag == "Q4":
            continue  # reference only
        picked.append({"name": n, "plan_joint": j, "family": tag, "detail": det})
        seen_fam.add(tag)
        if len(picked) >= 3:
            break
    # ensure we always keep the single best overall and up to 3
    if not picked and candidates:
        picked = [{"name": candidates[0][0], "plan_joint": candidates[0][1], "family": "best", "detail": candidates[0][2]}]
    out["selected_top"] = picked
    out["elapsed_sec"] = time.time() - t0
    outp = HERE / "design_public_round14a.json"
    assert not outp.exists()
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print("WROTE", outp)
    print("TOP", json.dumps(out["ranked_candidates"][:10], indent=2))
    print("SELECTED", json.dumps([{k: v for k, v in p.items() if k != "detail"} for p in picked], indent=2))
    print("elapsed", out["elapsed_sec"])


if __name__ == "__main__":
    main()
