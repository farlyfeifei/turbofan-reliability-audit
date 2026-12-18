#!/usr/bin/env python3
"""Round-16A helpers. Implements analysis_round16a_seq_opt_and_budget/预登记_16a.md.

Only uses agent_input (public) and values returned by session.reveal().
Params frozen from analysis_round16a_seq_opt_and_budget/params_frozen_16a.json (public design).
"""
from __future__ import annotations
from typing import Dict, List, Sequence
from agents.r9_common import ALPHA, pps_exact_test

# Frozen from public design_public_16a (no labels)
C2, G2 = 0.7, 2.0
C45, G45 = 0.7, 0.81
C44, G44 = 0.73, 3.688
T_STAR_FD002_N4_INV_W = 9.840007616644286
T_STAR_FD004_N4_INV_W = 20.280997698900116


def size_trunc(p: float, gamma: float, c: float) -> float:
    return min(float(p), c) ** gamma


def reject_count_pps(weights: Sequence[float], k_prev: int, cap: int, n: int, f: int) -> dict:
    return pps_exact_test(list(weights), k_prev, cap, n, f, alpha=ALPHA)


def decide_enrich(f: int, T: float, t_star: float | None) -> bool:
    if f >= 3:
        return True
    if t_star is not None and f == 2 and T >= t_star - 1e-12:
        return True
    return False
