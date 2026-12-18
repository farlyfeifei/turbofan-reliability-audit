#!/usr/bin/env python3
"""Round-6 helpers (new file). Implements analysis_round6/预登记_轮6.md.

Only uses agent_input (public) and values returned by session.reveal().
Never reads labels/, frozen truth statistics, or session private fields.

The consistency check is part of a MODEL-ASSISTED hint. It is not a guaranteed decision:
the checked set is produced by a deterministic, outcome-adaptive schedule, and engines may
be dependent, so the Poisson-binomial reference is descriptive only.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from agents.audit_common import BoundState
from agents.r3_common import prob_lookup, shared_phase
from agents.r3_d9_ppi_residual import MIN_N, Z

Key = Tuple[str, int]
SKey = Tuple[str, str]

BETA = 0.05     # preregistered
N_MIN = 3       # preregistered (= MIN_N of D9)


def poisson_binomial_lower_tail(probs: Sequence[float], t_obs: int) -> float:
    """P(T* <= t_obs), T* = sum of independent Bernoulli(probs). Exact DP."""
    dist = [1.0]
    for p in probs:
        p = min(1.0, max(0.0, float(p)))
        new = [0.0] * (len(dist) + 1)
        for k, v in enumerate(dist):
            new[k] += v * (1.0 - p)
            new[k + 1] += v * p
        dist = new
    t_obs = int(t_obs)
    if t_obs < 0:
        return 0.0
    return min(1.0, sum(dist[: t_obs + 1]))


def consistency_check(units: List[Key], st: BoundState, pf: Dict[Key, float]) -> dict:
    """Preregistered check (section 2): n < 3 -> 无法检查; p_low <= 0.05 -> 不一致; else 未发现不一致."""
    units = sorted(set(units))
    n = len(units)
    probs = [pf.get(k, 0.5) for k in units]
    ys = [st.known[k] for k in units]
    t_obs = int(sum(ys))
    res = {"r6_check_units": [f"{a}-{b}" for a, b in units], "r6_n": n,
           "r6_sum_prob_full": float(sum(probs)), "r6_T_observed": t_obs,
           "r6_beta": BETA, "r6_n_min": N_MIN}
    if n < N_MIN:
        res["r6_p_low"] = None
        res["r6_consistency"] = "无法检查"
        return res
    p_low = poisson_binomial_lower_tail(probs, t_obs)
    res["r6_p_low"] = p_low
    res["r6_consistency"] = "不一致" if p_low <= BETA else "未发现不一致"
    return res


def ppi_proposal(st: BoundState, pf: Dict[Key, float], skey: SKey) -> Tuple[str, dict]:
    """Identical PPI rule as r3_d9_ppi_more_labels. Returns (proposal, diagnostics)."""
    ds = skey[0]
    lost = st.lost[skey]
    M = len(lost)
    S = [u for u in lost if (ds, u) in st.known]
    n = len(S)
    k, _ = st.counts(skey)
    diag = {"d9_n_revealed_lost": n}
    if n >= MIN_N and n < M:
        res = [st.known[(ds, uu)] - pf.get((ds, uu), 0.5) for uu in S]
        mean_res = sum(res) / n
        var = sum((r - mean_res) ** 2 for r in res) / (n - 1)
        k_hat = sum(pf.get((ds, uu), 0.5) for uu in lost) + M * mean_res
        se = (M / math.sqrt(n)) * math.sqrt(var) * math.sqrt(max(0.0, 1 - n / M))
        k_lo = max(float(k), k_hat - Z * se)
        diag.update({"d9_K_hat": k_hat, "d9_se": se, "d9_K_lower95": k_lo, "cap": st.cap[ds]})
        return ("超限" if k_lo > st.cap[ds] else "证据不足"), diag
    return "证据不足", diag


def n_revealed(st: BoundState, skey: SKey) -> int:
    ds = skey[0]
    return sum(1 for u in st.lost[skey] if (ds, u) in st.known)


def d9_more_labels_schedule(st: BoundState, session, trace: list) -> None:
    """Identical schedule to r3_d9_ppi_more_labels."""
    shared_phase(st, session, trace)
    while len(st.order) < st.B:
        und = st.undecided()
        if not und:
            break
        target = None
        for s in sorted(und, key=lambda s: (n_revealed(st, s), s)):
            pool = st.unreviewed_candidates([s])
            if pool:
                target = min(pool)
                break
        if target is None:
            break
        if not st.review(session, target[0], target[1]):
            break
        trace.append({"dataset": target[0], "unit": target[1], "rule": "ppi_more_labels_unit_order", "y": st.known[target]})


def gated_decisions(st: BoundState, out: dict, pf: Dict[Key, float], mode: str) -> Dict[SKey, Tuple[str, dict]]:
    """For scenarios that are 证据不足 in `out` (conservative, or conservative+guaranteed decisions):
    model-assisted 超限 iff PPI proposes 超限 and the consistency check says 未发现不一致.
    mode: 'scene' (scenario-level set) or 'global' (all revealed engines)."""
    new: Dict[SKey, Tuple[str, dict]] = {}
    global_chk = None
    if mode == "global":
        global_chk = consistency_check(list(st.known.keys()), st, pf)
    for sc in out["scenarios"]:
        skey = (sc["dataset"], sc["scenario_id"])
        if sc["decision"] != "证据不足" or skey not in st.lost:
            continue
        prop, diag = ppi_proposal(st, pf, skey)
        ds = skey[0]
        if mode == "scene":
            chk = consistency_check([(ds, u) for u in st.lost[skey] if (ds, u) in st.known], st, pf)
        else:
            chk = dict(global_chk)
        diag.update(chk)
        diag["r6_check_mode"] = mode
        diag["r6_ppi_proposal"] = prop
        diag["r6_status"] = "模型辅助提示，不是有保证的判定"
        allow = prop == "超限" and chk["r6_consistency"] == "未发现不一致"
        diag["r6_model_assisted_over_allowed"] = bool(allow)
        new[skey] = ("超限" if allow else "证据不足", diag)
    return new
