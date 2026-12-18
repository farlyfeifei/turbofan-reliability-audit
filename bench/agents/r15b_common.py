#!/usr/bin/env python3
"""Round-15B helpers. Implements analysis_round15b_weighted_exact/预登记_15b.md.

Weighted/scored exact rejection regions on top of 14B S1 sequential transfer.
Only uses agent_input (public) and values returned by session.reveal().
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from agents.r9_common import ALPHA, subset_probabilities

C = 0.8
G_Q4 = {"FD002": 1.35, "FD004": 2.30}
G_MILD_FD004_N5 = 0.50

# Frozen from public design (analysis_round15b_weighted_exact/public_params_15b.json)
T_STAR_FD002_N4_INV_PIHAT = 18.585383257423533
T_STAR_FD004_N4_INV_W = 9.719299597213034
# W2 FD002 inv_w threshold (from design row g=1.35 inv_w)
T_STAR_FD002_N4_INV_W = 6.098410498816156


def size_trunc(p: float, gamma: float) -> float:
    return min(float(p), C) ** gamma


def size_q4(p: float, ds: str) -> float:
    return size_trunc(p, G_Q4[ds])


def first_order_inclusion(weights: Sequence[float], n: int) -> List[float]:
    probs = subset_probabilities(list(weights), n)
    M = len(weights)
    pi = [0.0] * M
    for m, p in probs.items():
        for i in range(M):
            if (m >> i) & 1:
                pi[i] += p
    return pi


def scores_inv_w(weights: Sequence[float]) -> List[float]:
    return [1.0 / max(float(w), 1e-15) for w in weights]


def scores_inv_pihat(weights: Sequence[float], n: int) -> List[float]:
    pi = first_order_inclusion(weights, n)
    return [1.0 / max(float(p), 1e-15) for p in pi]


def decide_enrich(f: int, T: float, t_star: float | None) -> bool:
    """R = {f>=3} U {f==2 and T>=t_star}. If t_star is None, count-only."""
    if f >= 3:
        return True
    if t_star is not None and f == 2 and T >= t_star:
        return True
    return False


def T_from_failures(scores: Sequence[float], fail_indices: Sequence[int]) -> float:
    return float(sum(scores[i] for i in fail_indices))
