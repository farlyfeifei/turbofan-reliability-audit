#!/usr/bin/env python3
"""Round-15A helpers. Implements analysis_round15a_twosided_seq/预登记_15a.md.

Only uses agent_input (public) and values returned by session.reveal().
"""
from __future__ import annotations

from typing import Dict, Sequence

from agents.r9_common import ALPHA, pps_exact_test

C = 0.8
G_Q4 = {"FD002": 1.35, "FD004": 2.30}
G_MILD_FD004 = 0.50
G_MILD_FD002_N5 = 0.0  # SRS-flat; n=5 still cannot use f>=3 (public TypeI)


def size_trunc(p: float, gamma: float) -> float:
    return min(float(p), C) ** gamma


def size_q4(p: float, ds: str) -> float:
    return size_trunc(p, G_Q4[ds])


def reject_count_pps(weights: Sequence[float], k_prev: int, cap: int, n: int, f: int) -> dict:
    return pps_exact_test(list(weights), k_prev, cap, n, f, alpha=ALPHA)
