#!/usr/bin/env python3
"""Round 3 / D7.2-style acceptance decision: anytime-valid hypergeometric test for 超限.

Review schedule: identical to shared_hard_priority (both phases). Only the decision rule
changes, and only in the direction 证据不足 -> 超限 (never -> 未超限), so this rule cannot
create a dangerous misjudge; it can create 误报超限 (false over-alarm).

Setting (finite population, no modelling assumption):
  For scenario s let Lost_s be its lost-alarm engines, M = |Lost_s|, and K the (unknown)
  number of them with Y=1 (true new FN count; R_s = K / N). H0: K <= cap, cap = largest
  integer with cap/N <= L_rate (i.e. scenario not over the limit).

Design fixed BEFORE any outcome (depends only on public lost sets and engine ids):
  Order pi_s = engines of Lost_s sorted by unit id (ascending). Unit ids are public and
  are not chosen using outcomes or model probabilities.

Observation used: the longest PREFIX of pi_s whose engines have all been revealed.
For prefix length n with f_n failures, the fixed-n p-value for H0 is the hypergeometric
upper tail p_n = P(X >= f_n), X ~ Hypergeometric(M, cap, n). This treats the prefix as a
sample drawn without replacement from Lost_s, i.e. it assumes the public unit-id order is
unrelated to Y (exchangeability of Y along unit ids). It is a statistical assumption, not
a deterministic bound.

Because n is determined by which engines the adaptive schedule revealed, and the schedule
is adaptive to earlier outcomes (possibly outcomes of engines outside the prefix), the
prefix length is not guaranteed to be independent of the prefix outcomes; averaging over n
is a pragmatic safeguard, not a proof of anytime validity under adaptive selection. Convert each p_n to an e-value with the calibrator E_n = 1 / (2 sqrt(p_n))
(integral over [0,1] equals 1), and average over all M possible prefix lengths
(unobserved lengths contribute 0): Ebar = (1/M) sum_n E_n. An average of e-values is an
e-value, so by Markov / Ville, P(Ebar >= 1/alpha) <= alpha under H0 (given the
exchangeability assumption). Pre-set alpha = 0.05, threshold 20.

Decision:
  conservative decided -> keep.
  conservative 证据不足 and averaged e-value >= 20 -> 超限 (statistical evidence, alpha=0.05,
     basis: revealed outcomes along the pre-fixed order + public lost set).
  otherwise 证据不足.
Never outputs 未超限 without conservative proof.
Caveat: if some engine in the prefix is unrevealed the prefix stops, so later revealed
engines are ignored (loss of power). Validity rests on the exchangeability assumption above.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r3_common import override_decisions, run_shared_priority_schedule

ALPHA = 0.05


def log_choose(n, k):
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hyper_tail_ge(M, K, n, f):
    """P(X >= f) for X ~ Hypergeometric(population M, successes K, draws n)."""
    if f <= 0:
        return 1.0
    tot = 0.0
    for x in range(f, min(n, K) + 1):
        if n - x > M - K:
            continue
        tot += math.exp(log_choose(K, x) + log_choose(M - K, n - x) - log_choose(M, n))
    return min(1.0, tot)


def e_average(M, cap, prefix_outcomes):
    es = []
    f = 0
    for n, y in enumerate(prefix_outcomes, 1):
        f += int(y == 1)
        p = hyper_tail_ge(M, cap, n, f)
        es.append(1.0 / (2.0 * math.sqrt(p)) if p > 0 else float("inf"))
    if not es:
        return 0.0, []
    # average over ALL possible prefix lengths 1..M (unobserved lengths contribute 0 -> conservative)
    return sum(es) / M, es


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    trace = []
    run_shared_priority_schedule(st, session, trace)
    out = st.build_output(
        "r3_d7_anytime_hypergeom",
        "D7: shared_hard_priority schedule; conservative decisions, plus anytime-valid averaged hypergeometric e-value (alpha=0.05) that may turn 证据不足 into 超限",
        ["结局只来自 reveal 返回值。", "只允许 证据不足->超限 的统计判定；未超限仍需保守上界证明。"],
        {"selection_trace": trace},
    )
    new = {}
    for skey, lost in st.lost.items():
        if st.decision(skey) != "证据不足":
            continue
        ds = skey[0]
        order = sorted(lost)  # pre-fixed public order: unit id ascending
        prefix = []
        for u in order:
            if (ds, u) in st.known:
                prefix.append(st.known[(ds, u)])
            else:
                break
        M = len(lost)
        e_avg, es = e_average(M, st.cap[ds], prefix)
        diag = {"d7_prefix_len": len(prefix), "d7_prefix_failures": int(sum(prefix)),
                "d7_e_average": e_avg, "d7_threshold": 1 / ALPHA}
        if e_avg >= 1 / ALPHA:
            new[skey] = ("超限", diag)
        else:
            new[skey] = ("证据不足", diag)
    return override_decisions(out, new)
