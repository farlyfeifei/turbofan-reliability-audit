#!/usr/bin/env python3
"""Round-8 helpers (new file). Implements analysis_round8/预登记_轮8.md.

Only uses agent_input (public) and values returned by session.reveal().
Never reads labels/, frozen truth statistics, or session private fields.
"""
from __future__ import annotations

import random
from math import comb
from typing import Dict, List, Tuple

ALPHA = 0.05


def shuffled(seed_str: str, units: List[int]) -> List[int]:
    rng = random.Random(seed_str)
    lst = sorted(units)
    rng.shuffle(lst)
    return lst


def exclusive_stratum(st, ds: str) -> List[int]:
    s11 = st.lost[(ds, "drop_s11")]
    ids = {s[1] for s in st.lost if s[0] == ds and s[1] != "drop_s11"}
    return [u for u in s11 if not any(u in st.lost[(ds, sid)] for sid in ids)]


def hyper_tail_ge(M: int, K: int, n: int, f: int) -> float:
    if K < 0:
        return 0.0
    K = min(K, M)
    tot = 0.0
    for x in range(f, n + 1):
        if 0 <= x <= K and 0 <= n - x <= M - K:
            tot += comb(K, x) * comb(M - K, n - x) / comb(M, n)
    return min(1.0, tot)


def exclusive_test(M_E: int, k_known: int, cap: int, n: int, f: int, alpha: float = ALPHA) -> Dict:
    """Valid conservative test: K >= k_known + K_E, so H0: K <= cap implies K_E <= cap - k_known."""
    K0 = cap - k_known
    if n <= 0:
        p = 1.0
    elif K0 < 0:
        p = 0.0
    else:
        p = hyper_tail_ge(M_E, min(M_E, K0), n, f)
    return {"p_value": p, "reject": p <= alpha, "K0": K0}
