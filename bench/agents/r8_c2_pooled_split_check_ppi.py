#!/usr/bin/env python3
"""Round 8 / C2 (preregistered in analysis_round8/预登记_轮8.md, section 4). MODEL-ASSISTED ONLY.

1. Check sets: for FD002 then FD004 drop_s11, draw 2 engines each dedicated to the check
   (seed string "{seed}|r8|check|{ds}|drop_s11"); pooled check set of 4.
2. PPI sets: remaining 6 reviews split evenly (3 each) from lost - own check set - revealed,
   seed string "{seed}|r8|ppi|{ds}|drop_s11".
3. Pooled consistency check on the 4 check engines (round-6 Poisson-binomial lower tail, beta=0.05, n_min=3).
4. Decision: conservative; for still-undecided drop_s11, D9 PPI rule on its PPI-set engines; model-assisted
   超限 iff PPI proposes 超限 and pooled check is 未发现不一致.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r3_common import prob_lookup
from agents.r6_common import consistency_check, MIN_N, Z
from agents.r8_common import shuffled

N_CHECK = 2


def ppi_on_set(st, pf, skey, S):
    ds = skey[0]
    lost = st.lost[skey]
    M = len(lost)
    n = len(S)
    k, _ = st.counts(skey)
    diag = {"r8_ppi_set": list(S), "r8_ppi_n": n}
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


def run(agent_input: dict, session) -> dict:
    st = BoundState(agent_input)
    pf, _ = prob_lookup(agent_input)
    seed = int(agent_input["random_seed"])
    trace = []
    targets = [(ds, "drop_s11") for ds in ["FD002", "FD004"] if (ds, "drop_s11") in st.lost]
    checks = {}
    for s in targets:
        ds = s[0]
        checks[s] = shuffled(f"{seed}|r8|check|{ds}|drop_s11", st.lost[s])[:N_CHECK]
        for u in checks[s]:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            trace.append({"dataset": ds, "unit": u, "rule": f"check:{ds}/drop_s11", "y": st.known[(ds, u)]})
    pooled = [(s[0], u) for s in targets for u in checks[s] if (s[0], u) in st.known]
    pooled_chk = consistency_check(pooled, st, pf)
    r = st.B - len(st.order)
    und = [s for s in targets if st.decision(s) == "证据不足"]
    alloc = {}
    if len(und) == 2:
        alloc[und[0]] = math.ceil(r / 2)
        alloc[und[1]] = r - math.ceil(r / 2)
    elif len(und) == 1:
        alloc[und[0]] = r
    ppi_sets = {}
    for s in und:
        ds = s[0]
        cands = [u for u in st.lost[s] if u not in checks[s] and (ds, u) not in st.known]
        take = shuffled(f"{seed}|r8|ppi|{ds}|drop_s11", cands)[: max(0, alloc.get(s, 0))]
        drawn = []
        for u in take:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawn.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"ppi:{ds}/drop_s11", "y": st.known[(ds, u)]})
        ppi_sets[s] = drawn
    out = st.build_output(
        "r8_c2_pooled_split_check_ppi",
        "R8 C2 (model-assisted): 2 random check engines per drop_s11 pooled into a 4-engine separate Poisson-binomial consistency check; remaining 6 reviews split 3/3 as random PPI samples disjoint from check sets; model-assisted 超限 iff PPI proposes 超限 and pooled separate check is 未发现不一致",
        ["结局只来自 reveal 返回值。", "模型辅助提示，不是有保证的判定。", "只允许 证据不足->超限。", "预登记 analysis_round8/预登记_轮8.md"],
        {"selection_trace": trace, "check_sets": {f"{a}/{b}": v for (a, b), v in checks.items()},
         "pooled_check": pooled_chk, "allocation": {f"{a}/{b}": q for (a, b), q in alloc.items()}},
    )
    for sc in out["scenarios"]:
        key = (sc["dataset"], sc["scenario_id"])
        if key not in targets:
            continue
        ds = key[0]
        cons = sc["decision"]
        sc["conservative_decision"] = cons
        ppiS = [u for u in ppi_sets.get(key, []) if (ds, u) in st.known]
        prop, diag = ppi_on_set(st, pf, key, ppiS)
        diag["r8_check_set"] = checks[key]
        diag["r8_pooled_check"] = {k: v for k, v in pooled_chk.items()}
        diag["r8_ppi_proposal"] = prop
        diag["r8_status"] = "模型辅助提示，不是有保证的判定"
        allow = cons == "证据不足" and prop == "超限" and pooled_chk["r6_consistency"] == "未发现不一致"
        diag["r8_model_assisted_over_allowed"] = bool(allow)
        sc["diagnostics"].update(diag)
        if allow:
            sc["decision"] = "超限"
    return out
