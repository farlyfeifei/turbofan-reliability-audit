#!/usr/bin/env python3
"""Round-7 helpers (new file). Implements analysis_round7/预登记_轮7.md.

Only uses agent_input (public) and values returned by session.reveal().
Never reads labels/, frozen truth statistics, or session private fields.
"""
from __future__ import annotations

import itertools
import random
from functools import lru_cache
from math import comb
from typing import Dict, List, Tuple

from agents.audit_common import BoundState

Key = Tuple[str, int]
SKey = Tuple[str, str]
ALPHA = 0.05


@lru_cache(None)
def hg(M: int, K: int, n: int) -> tuple:
    return tuple(comb(K, x) * comb(M - K, n - x) / comb(M, n) if 0 <= x <= K and 0 <= n - x <= M - K else 0.0
                 for x in range(n + 1))


def hyper_tail_ge(M: int, K: int, n: int, f: int) -> float:
    if K < 0:
        return 0.0
    if K > M:
        K = M
    return min(1.0, sum(hg(M, K, n)[x] for x in range(f, n + 1)))


def comps(total: int, Ms: List[int]):
    if len(Ms) == 1:
        if 0 <= total <= Ms[0]:
            yield (total,)
        return
    for k in range(0, min(total, Ms[0]) + 1):
        for rest in comps(total - k, Ms[1:]):
            yield (k,) + rest


def strat_stat_dist(strata: List[Tuple[int, int]], Ks) -> Dict[float, float]:
    """Distribution of T = sum_h M_h f_h / n_h over strata with n_h > 0."""
    dist = {0.0: 1.0}
    for (M, n), K in zip(strata, Ks):
        if n == 0:
            continue
        nd: Dict[float, float] = {}
        for x, px in enumerate(hg(M, K, n)):
            if px == 0:
                continue
            add = M * x / n
            for t, pt in dist.items():
                k = round(t + add, 9)
                nd[k] = nd.get(k, 0.0) + pt * px
        dist = nd
    return dist


def stratified_exact_test(strata: List[Tuple[int, int]], fs: List[int], cap: int, k_fix: int, alpha: float = ALPHA) -> dict:
    """Conservative exact test for stratified sampling: p = max over H0 compositions (k_fix + sum K_h <= cap)
    of P(T* >= T_obs). strata = [(M_h, n_h)], fs = [f_h]."""
    T = round(sum(M * x / n for (M, n), x in zip(strata, fs) if n > 0), 9)
    Ms = [M for M, n in strata]
    best = 0.0
    arg = None
    if cap - k_fix < 0:
        best = 0.0
    else:
        for Kt in range(0, cap - k_fix + 1):
            for Ks in comps(Kt, Ms):
                d = strat_stat_dist(strata, Ks)
                p = sum(v for t, v in d.items() if t >= T - 1e-9)
                if p > best:
                    best, arg = p, Ks
    return {"T_obs": T, "p_value": min(1.0, best), "worst_composition": list(arg) if arg else None, "reject": best <= alpha}


def shuffled(seed_str: str, units: List[int]) -> List[int]:
    rng = random.Random(seed_str)
    lst = sorted(units)
    rng.shuffle(lst)
    return lst


def strata_of(st: BoundState, ds: str) -> Tuple[List[int], List[int]]:
    s11 = st.lost[(ds, "drop_s11")]
    ids = {s[1] for s in st.lost if s[0] == ds and s[1] != "drop_s11"}
    A = [u for u in s11 if any(u in st.lost[(ds, sid)] for sid in ids)]
    B = [u for u in s11 if u not in A]
    return A, B
