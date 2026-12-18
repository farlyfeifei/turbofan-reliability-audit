#!/usr/bin/env python3
"""Round-9 helpers (new file). Implements analysis_round9/预登记_轮9.md.

Sequential probability-proportional-to-size (PPS) sampling without replacement, size w_i = prob_full_i ** gamma,
and the exact design-based test  p = max over failure sets A in the frame with |A| <= cap - k_prev of
P_design(f(S*) >= f_obs | A).

Only uses agent_input (public) and values returned by session.reveal().
Never reads labels/, frozen truth statistics, or session private fields.
"""
from __future__ import annotations

import random
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

ALPHA = 0.05


def prob_full_lookup(agent_input: dict) -> Dict[Tuple[str, int], float]:
    out = {}
    df = agent_input["alarm_diff"]  # pandas DataFrame of the public alarm-diff table
    for ds, u, a in zip(df["dataset"], df["unit"], df["prob_full"]):
        out.setdefault((str(ds), int(u)), float(a))
    return out


def seq_pps_draw(seed_str: str, candidates: Sequence[int], weights: Dict[int, float], n: int) -> List[int]:
    """Sequential PPS without replacement; returns the drawn units in draw order."""
    rng = random.Random(seed_str)
    remaining = sorted(candidates)
    drawn: List[int] = []
    for _ in range(min(n, len(remaining))):
        ws = [max(0.0, float(weights[u])) for u in remaining]
        tot = sum(ws)
        if tot <= 0:
            pick = remaining[int(rng.random() * len(remaining)) % len(remaining)]
        else:
            x = rng.random() * tot
            acc = 0.0
            pick = remaining[-1]
            for u, w in zip(remaining, ws):
                acc += w
                if acc > x:
                    pick = u
                    break
        drawn.append(pick)
        remaining.remove(pick)
    return drawn


def subset_probabilities(weights: Sequence[float], n: int) -> Dict[int, float]:
    """Design probability of every n-subset (encoded as bitmask) under sequential PPS without replacement."""
    M = len(weights)
    n = min(n, M)
    dp: Dict[int, float] = {0: 1.0}
    for _ in range(n):
        nd: Dict[int, float] = {}
        for mask, p in dp.items():
            rem = sum(weights[i] for i in range(M) if not (mask >> i) & 1)
            for i in range(M):
                if (mask >> i) & 1:
                    continue
                q = weights[i] / rem if rem > 0 else 1.0 / (M - bin(mask).count("1"))
                m2 = mask | (1 << i)
                nd[m2] = nd.get(m2, 0.0) + p * q
        dp = nd
    return dp


def pps_exact_test(weights: Sequence[float], k_prev: int, cap: int, n: int, f_obs: int, alpha: float = ALPHA) -> dict:
    """Exact design-based test for sequential PPS. weights ordered as the frame."""
    M = len(weights)
    n = min(n, M)
    if n <= 0:
        return {"p_value": 1.0, "reject": False, "n_H0_sets": 0}
    if cap - k_prev < 0:
        return {"p_value": 0.0, "reject": True, "n_H0_sets": 0}
    probs = subset_probabilities(list(weights), n)
    masks = list(probs)
    pv = [probs[m] for m in masks]
    # f for each sample and each H0 failure set
    limit = min(cap - k_prev, M)
    best = 0.0
    count = 0
    for kk in range(0, limit + 1):
        from itertools import combinations
        for A in combinations(range(M), kk):
            am = 0
            for i in A:
                am |= 1 << i
            count += 1
            t = 0.0
            for m, p in zip(masks, pv):
                if bin(m & am).count("1") >= f_obs:
                    t += p
            if t > best:
                best = t
    best = min(1.0, best)
    return {"p_value": best, "reject": best <= alpha, "n_H0_sets": count}
