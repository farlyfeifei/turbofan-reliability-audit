#!/usr/bin/env python3
"""Round-5 helpers (new file). Implements analysis_round5/预登记_轮5.md.

Only uses agent_input (public) and values returned by session.reveal().
Never reads labels/, frozen truth statistics, or session private fields.
"""
from __future__ import annotations

import random
from math import comb
from typing import Dict, List, Tuple

from agents.audit_common import BoundState

Key = Tuple[str, int]
SKey = Tuple[str, str]

ALPHA = 0.05


def hyper_tail_ge(M: int, K: int, n: int, f: int) -> float:
    """P(F >= f) for F ~ Hypergeometric(population M, K successes, draws n)."""
    if f <= max(0, n - (M - K)):
        return 1.0
    if f > min(n, K):
        return 0.0
    tot = 0.0
    for x in range(f, min(n, K) + 1):
        if n - x > M - K:
            continue
        tot += comb(K, x) * comb(M - K, n - x) / comb(M, n)
    return min(1.0, tot)


def exact_test(M_rem: int, k_prev: int, cap: int, n: int, f: int, alpha: float = ALPHA) -> dict:
    """Exact one-sided hypergeometric test of H0: K <= cap, using k_prev known failures among
    previously revealed engines plus f failures in an SRS of n from the M_rem unrevealed engines."""
    K0 = cap - k_prev
    if K0 < 0:
        p = 0.0
    elif K0 >= M_rem:
        p = 1.0
    else:
        p = hyper_tail_ge(M_rem, K0, n, f)
    # one-sided (1-alpha) lower bound for K' (failures among the M_rem): largest K' with
    # P(F >= f | K') <= alpha, plus one; at least f.
    lb_rem = f
    for Kp in range(f, M_rem - (n - f) + 1):
        if hyper_tail_ge(M_rem, Kp, n, f) <= alpha:
            lb_rem = Kp + 1
        else:
            break
    return {"p_value": p, "K_lower": k_prev + lb_rem, "reject": p <= alpha}


def srs_order(seed: int, ds: str, sid: str, candidates: List[int]) -> List[int]:
    rng = random.Random(f"{seed}|r5|{ds}|{sid}")
    lst = sorted(candidates)
    rng.shuffle(lst)
    return lst


def n_scenarios_served(st: BoundState, ds: str, unit: int) -> int:
    return sum(1 for s, lst in st.lost.items() if s[0] == ds and unit in lst)


def anchor_phase(st: BoundState, session, trace: list) -> Dict[str, dict]:
    """For each dataset FD002, FD004: if drop_s20 is conservative-undecided, review once the
    unreviewed lost-alarm engine of drop_s20 that belongs to most scenarios (tie: smallest unit)."""
    anchors: Dict[str, dict] = {}
    for ds in ["FD002", "FD004"]:
        s20 = (ds, "drop_s20")
        if s20 not in st.lost or st.decision(s20) != "证据不足":
            continue
        pool = [u for u in st.lost[s20] if (ds, u) not in st.known]
        if not pool or len(st.order) >= st.B:
            continue
        best = min(pool, key=lambda u: (-n_scenarios_served(st, ds, u), u))
        if not st.review(session, ds, best):
            break
        anchors[ds] = {"unit": best, "y": st.known[(ds, best)]}
        trace.append({"dataset": ds, "unit": best, "rule": "anchor_drop_s20", "y": st.known[(ds, best)]})
    return anchors


def statistical_decisions(st: BoundState, samples: Dict[SKey, dict], alpha_schedule=None) -> Dict[SKey, Tuple[str, dict]]:
    """samples[s] = {"pre_revealed": [...units revealed before sampling s...], "sample": [...units in SRS order...],
    "alpha_by_n": optional list indexed by prefix length}."""
    new: Dict[SKey, Tuple[str, dict]] = {}
    for skey, info in samples.items():
        cons = st.decision(skey)
        ds = skey[0]
        lost = st.lost[skey]
        pre = [u for u in info["pre_revealed"] if (ds, u) in st.known]
        samp = [u for u in info["sample"] if (ds, u) in st.known]
        M = len(lost)
        M_rem = M - len(pre)
        k_prev = sum(st.known[(ds, u)] for u in pre)
        diag = {"r5_M": M, "r5_pre_revealed": pre, "r5_k_prev": k_prev, "r5_M_remaining": M_rem,
                "r5_sample": samp, "r5_n": len(samp), "r5_f": int(sum(st.known[(ds, u)] for u in samp)),
                "cap": st.cap[ds], "conservative_decision": cons}
        if cons != "证据不足":
            new[skey] = (cons, diag)
            continue
        n = len(samp)
        f = int(sum(st.known[(ds, u)] for u in samp))
        if n == 0:
            new[skey] = ("证据不足", diag)
            continue
        if info.get("anytime"):
            # anytime-valid: reject if for some prefix length m, p_m <= ALPHA / 2^m
            hit = None
            for m in range(1, n + 1):
                fm = int(sum(st.known[(ds, u)] for u in samp[:m]))
                a_m = ALPHA / (2 ** m)
                t = exact_test(M_rem, k_prev, st.cap[ds], m, fm, alpha=a_m)
                if t["reject"]:
                    hit = {"m": m, "f_m": fm, "alpha_m": a_m, "p_value": t["p_value"], "K_lower": t["K_lower"]}
                    break
            diag["r5_anytime_hit"] = hit
            new[skey] = ("超限" if hit else "证据不足", diag)
        else:
            t = exact_test(M_rem, k_prev, st.cap[ds], n, f, alpha=ALPHA)
            diag.update({"r5_alpha": ALPHA, "r5_p_value": t["p_value"], "r5_K_lower95": t["K_lower"]})
            new[skey] = ("超限" if t["reject"] else "证据不足", diag)
    return new


def apply_stat(out: dict, new: Dict[SKey, Tuple[str, dict]]) -> dict:
    for sc in out["scenarios"]:
        key = (sc["dataset"], sc["scenario_id"])
        if key in new:
            dec, diag = new[key]
            sc["conservative_decision"] = sc["decision"]
            sc["decision"] = dec
            sc["diagnostics"].update(diag)
    return out
