#!/usr/bin/env python3
"""Round-16A shared helpers: vectorized TypeI, planning power, ordered-path seq probs."""
from __future__ import annotations
import itertools
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple
import numpy as np
from agents.r9_common import subset_probabilities

ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}


def size_trunc(p: float, gamma: float, c: float = 0.8) -> float:
    return min(float(p), c) ** gamma


def build_table(weights: Sequence[float], n: int):
    w = [float(x) for x in weights]
    probs = subset_probabilities(w, n)
    masks = np.array(list(probs.keys()), dtype=np.uint32)
    pv = np.array([probs[int(m)] for m in masks], dtype=np.float64)
    M = len(w)
    contains = np.zeros((M, len(masks)), dtype=np.float64)
    for j, m in enumerate(masks):
        mm = int(m)
        for i in range(M):
            if (mm >> i) & 1:
                contains[i, j] = 1.0
    return {"masks": masks, "pv": pv, "contains": contains, "M": M, "n": n, "w": w}


def max_typeI_count(tab, K0: int, fmin: int) -> float:
    pv, contains, M, n = tab["pv"], tab["contains"], tab["M"], tab["n"]
    best = 0.0
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            if kk == 0:
                fs = np.zeros(len(pv), dtype=np.int16)
            else:
                fs = np.rint(contains[list(A)].sum(axis=0)).astype(np.int16)
            best = max(best, float(pv[fs >= fmin].sum()))
    return best


def min_fmin_ok(tab, K0: int) -> Tuple[int | None, float | None]:
    n = tab["n"]
    # compute full curve once
    pv, contains, M = tab["pv"], tab["contains"], tab["M"]
    best = np.zeros(n + 1, dtype=np.float64)
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            if kk == 0:
                fs = np.zeros(len(pv), dtype=np.int16)
            else:
                fs = np.rint(contains[list(A)].sum(axis=0)).astype(np.int16)
            for f in range(n + 1):
                s = float(pv[fs >= f].sum())
                if s > best[f]:
                    best[f] = s
    for f in range(n + 1):
        if best[f] <= ALPHA + 1e-12:
            return int(f), float(best[f])
    return None, None


def plan_power_count(tab, pf: np.ndarray, fmin: int) -> float:
    """Planning P(reject) under Y~indep Bern(pf), count test f>=fmin."""
    contains, pv, M, n = tab["contains"], tab["pv"], tab["M"], tab["n"]
    # Poisson-binomial P(f>=fmin) per subset via DP
    total = 0.0
    for j in range(len(pv)):
        idx = np.where(contains[:, j] > 0.5)[0]
        # DP over n bits
        dp = np.zeros(n + 1); dp[0] = 1.0
        for i in idx:
            p = float(pf[i]); q = 1.0 - p
            ndp = np.zeros(n + 1)
            for k in range(n + 1):
                if dp[k] == 0:
                    continue
                ndp[k] += dp[k] * q
                if k + 1 <= n:
                    ndp[k + 1] += dp[k] * p
            dp = ndp
        total += pv[j] * float(dp[fmin:].sum())
    return total


def posthoc_power_count(tab, yt: np.ndarray, fmin: int) -> float:
    contains, pv, M = tab["contains"], tab["pv"], tab["M"]
    pr = 0.0
    for j in range(len(pv)):
        f = int(np.dot(contains[:, j], yt))
        if f >= fmin:
            pr += pv[j]
    return float(pr)


def ordered_paths_probs(weights: Sequence[float], n: int):
    """All ordered PPS paths length n: list of (tuple idxs, prob). Vectorized-ish."""
    M = len(weights)
    w = np.asarray(weights, float)
    # iterative build
    # state: list of (drawn_tuple, rem_mask_or_set, p)
    cur = [((), set(range(M)), 1.0)]
    for _ in range(n):
        nxt = []
        for pref, rem, p in cur:
            ws = [(i, w[i]) for i in rem]
            tot = sum(x[1] for x in ws)
            for i, wi in ws:
                pi = (wi / tot) if tot > 0 else 1.0 / len(rem)
                rem2 = rem - {i}
                nxt.append((pref + (i,), rem2, p * pi))
        cur = nxt
    return [(pref, p) for pref, _, p in cur]


def seq_plan_masses(weights: Sequence[float], pf: np.ndarray):
    """Under planning Bern(pf): P(f3=3), P(f3=2 & y4=1), P(early_stop_eff), P(terminal_f>=3 count)."""
    paths = ordered_paths_probs(weights, 4)
    p_f3_3 = 0.0
    p_f3_2_y4_1 = 0.0
    p_reject_count = 0.0  # includes early f3=3 and terminal f>=3
    p_n5 = 0.0  # mass of paths that free 1 budget (early efficacy) among reject-relevant; actually all early stops
    # Also track path masses for posthoc-style decomposition under planning
    for order, pdes in paths:
        i1, i2, i3, i4 = order
        p1, p2, p3, p4 = float(pf[i1]), float(pf[i2]), float(pf[i3]), float(pf[i4])
        # P(f3=3) = p1*p2*p3
        m33 = pdes * p1 * p2 * p3
        p_f3_3 += m33
        p_reject_count += m33
        # P(f3=2, y4=1): exactly 2 of first 3 fail, and i4 fails
        # combinations: fail {1,2}, {1,3}, {2,3}
        m221 = pdes * (
            p1 * p2 * (1 - p3) * p4 +
            p1 * (1 - p2) * p3 * p4 +
            (1 - p1) * p2 * p3 * p4
        )
        p_f3_2_y4_1 += m221
        p_reject_count += m221
        # also terminal f=4 impossible after early stop; f=3 only via f3=2,y4=1 under this stop rule
        # futility paths don't reject
    return {"P_f3_3": p_f3_3, "P_f3_2_y4_1": p_f3_2_y4_1, "P_reject_count_plan": p_reject_count}


def seq_posthoc_joint(weights2, yt2, w4_n5, yt4, w4_n4, fmin2=3, fmin45=3, fmin44=3,
                      enrich_scores2=None, tstar2=None, enrich_scores4=None, tstar4=None):
    """Exact design-layer P(both drop_s11 reject) under S1-style early stop; TRUE labels."""
    tab5 = build_table(w4_n5, 5)
    tab4 = build_table(w4_n4, 4)
    p4m = posthoc_power_count(tab5, yt4, fmin45)
    if enrich_scores4 is None:
        p4n = posthoc_power_count(tab4, yt4, fmin44)
    else:
        # enrich on n=4
        contains, pv, M = tab4["contains"], tab4["pv"], tab4["M"]
        p4n = 0.0
        for j in range(len(pv)):
            fail = [i for i in range(M) if contains[i, j] > 0.5 and yt4[i]]
            f = len(fail)
            T = float(sum(enrich_scores4[i] for i in fail))
            if f >= 3 or (tstar4 is not None and f == 2 and T >= tstar4 - 1e-12):
                p4n += pv[j]
    paths = ordered_paths_probs(weights2, 4)
    p_both = p_r1 = 0.0
    hist = {}
    for order, p in paths:
        f = 0; used = 0; r1 = False; fail_idx = []
        for m, i in enumerate(order, 1):
            if yt2[i]:
                fail_idx.append(i)
            f += int(yt2[i]); used = m
            if m == 2 and f == 0:
                break
            if m == 3 and f == 3:
                r1 = True; break
            if m == 3 and f <= 1:
                break
            if m == 4:
                if enrich_scores2 is None:
                    r1 = (f >= fmin2)
                else:
                    T = float(sum(enrich_scores2[i] for i in fail_idx))
                    r1 = (f >= 3) or (tstar2 is not None and f == 2 and T >= tstar2 - 1e-12)
        n2 = 4 + (4 - used)  # leftover for FD004 if B_rem=8: used on FD002, rem=8-used -> n_fd004
        # Wait: anchors take 2, B=10, B_rem=8. FD002 uses `used`, FD004 gets 8-used.
        # When used=3 (early), n4=5; when used=4, n4=4; when used=2 futility, n4=6.
        hist[n2] = hist.get(n2, 0.0) + p
        if r1:
            p_r1 += p
            n_fd004 = 8 - used  # for B=10
            if n_fd004 >= 5:
                p_both += p * p4m
            elif n_fd004 == 4:
                p_both += p * p4n
            else:
                # n=3 or other: compute on the fly with w4_n4 at that n — rare for reject paths
                # early efficacy used=3 -> 5; terminal used=4 -> 4. Futility doesn't reject.
                pass
    return {"P_FD002_reject": p_r1, "P18": p_both, "n_fd004_hist": {str(k): v for k, v in sorted(hist.items())},
            "p4_n5": p4m, "p4_n4": p4n}


def max_typeI_enrich(tab, K0, scores, tstar):
    """R={f>=3} U {f==2, T>=tstar}."""
    pv, contains, M = tab["pv"], tab["contains"], tab["M"]
    sc = np.asarray(scores, float)
    best = 0.0
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            if kk == 0:
                fs = np.zeros(len(pv), dtype=np.int16)
                T = np.zeros(len(pv))
            else:
                Al = list(A)
                fs = np.rint(contains[Al].sum(0)).astype(np.int16)
                T = contains[Al].T @ sc[Al]
            rej = (fs >= 3) | ((fs == 2) & (T >= tstar - 1e-12))
            best = max(best, float(pv[rej].sum()))
    return best


def find_tstar_enrich(tab, K0, scores, slack_target=ALPHA):
    """Smallest t* such that max TypeI of enrich-R <= alpha; None if even count-only fails.
    Among f=2 pairs, raise t* until TypeI ok. Binary search on threshold over unique T values under worst K.
    Simpler: start from count-only TypeI; if <alpha, find minimal t* admitting as many f=2 as possible
    while TypeI<=alpha — use descending unique T from all 2-subsets.
    """
    # Get all 2-subset score sums
    M = tab["M"]
    sc = np.asarray(scores, float)
    pair_T = sorted({float(sc[i] + sc[j]) for i in range(M) for j in range(i + 1, M)}, reverse=True)
    # Also include +inf (count only)
    lo_ok = None  # lowest t* that still passes (most inclusive that passes)
    # Check count-only first
    ti0 = max_typeI_count(tab, K0, 3)
    if ti0 > ALPHA + 1e-12:
        return None, ti0
    # Try progressively including pairs with T >= t
    # We want the smallest t* such that TypeI<=alpha (most inclusive feasible)
    best_t = None
    best_ti = ti0
    # binary search on index into sorted unique T descending
    # Actually: lower t* => more pairs included => higher TypeI
    # Find minimal t* with TypeI<=alpha
    left, right = 0, len(pair_T)  # index meaning t*=pair_T[idx], idx=len means +inf (count only)
    # We'll scan from most inclusive (smallest t) upward
    # Start with t* just below max pair — try each candidate sparsely
    candidates = pair_T[:: max(1, len(pair_T) // 40)] + [pair_T[-1]] if pair_T else []
    candidates = sorted(set(candidates))
    feasible = []
    for t in candidates:
        ti = max_typeI_enrich(tab, K0, sc, t)
        if ti <= ALPHA + 1e-12:
            feasible.append((t, ti))
    if not feasible:
        return None, ti0  # cannot add any f=2; return None meaning count-only
    # most inclusive = minimal t
    t_star, ti = min(feasible, key=lambda x: x[0])
    # refine locally
    # get all pair_T in neighborhood
    refined = [t for t in pair_T if t <= t_star + 1e-9]
    refined = sorted(refined)
    # find true minimal t among all pair thresholds
    lo, hi = 0, len(refined) - 1
    ans = t_star
    ansi = ti
    while lo <= hi:
        mid = (lo + hi) // 2
        t = refined[mid]
        ti = max_typeI_enrich(tab, K0, sc, t)
        if ti <= ALPHA + 1e-12:
            ans, ansi = t, ti
            hi = mid - 1  # try more inclusive (smaller t, lower index if ascending)
        else:
            lo = mid + 1
    return ans, ansi


def h0_matrix(M, K0):
    import itertools
    import numpy as np
    rows = []
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            v = np.zeros(M, dtype=np.float32)
            if kk:
                v[list(A)] = 1.0
            rows.append(v)
    return np.asarray(rows, dtype=np.float32)


def max_typeI_count_vec(tab, K0, fmin, H=None, chunk=1500):
    """Chunked float32 max TypeI to avoid huge F matrices."""
    import numpy as np
    if H is None:
        H = h0_matrix(tab["M"], K0)
    contains = tab["contains"].astype(np.float32, copy=False)
    pv = tab["pv"].astype(np.float64, copy=False)
    best = 0.0
    for a in range(0, H.shape[0], chunk):
        F = H[a:a + chunk] @ contains
        best = max(best, float(((F >= fmin) @ pv).max()))
        del F
    return best


def min_fmin_ok_vec(tab, K0, H=None, chunk=1500):
    import numpy as np
    if H is None:
        H = h0_matrix(tab["M"], K0)
    contains = tab["contains"].astype(np.float32, copy=False)
    pv = tab["pv"].astype(np.float64, copy=False)
    n = tab["n"]
    best = np.zeros(n + 1, dtype=np.float64)
    for a in range(0, H.shape[0], chunk):
        F = H[a:a + chunk] @ contains
        for f in range(n + 1):
            best[f] = max(best[f], float(((F >= f) @ pv).max()))
        del F
    for f in range(n + 1):
        if best[f] <= ALPHA + 1e-12:
            return int(f), float(best[f])
    return None, None
