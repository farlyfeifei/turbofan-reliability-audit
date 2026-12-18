#!/usr/bin/env python3
"""Round 7 / C1 (preregistered in analysis_round7/预登记_轮7.md, section 4). MODEL-ASSISTED ONLY.

1. Check sets: for FD002 then FD004 drop_s11, draw n_check = 3 engines dedicated to the consistency check
   (seeded public shuffle with seed string "{seed}|r7|check|{ds}|drop_s11").
2. PPI sets: remaining budget split between the two drop_s11 (FD002 gets ceil), drawn from
   lost - check set - already revealed, seed string "{seed}|r7|ppi|{ds}|drop_s11".
3. Decision: conservative; for still-undecided drop_s11, D9 PPI rule computed ONLY on revealed lost-alarm
   engines outside the check set; if PPI proposes 超限, the round-6 Poisson-binomial consistency check on the
   check set (beta = 0.05, n_min = 3) must say 未发现不一致. Other scenarios: conservative only.
"""
from __future__ import annotations

import math

from agents.audit_common import BoundState
from agents.r3_common import prob_lookup
from agents.r6_common import consistency_check, MIN_N, Z
from agents.r7_common import shuffled

N_CHECK = 3


def ppi_on_set(st, pf, skey, S):
    ds = skey[0]
    lost = st.lost[skey]
    M = len(lost)
    n = len(S)
    k, _ = st.counts(skey)
    diag = {"r7_ppi_set": list(S), "r7_ppi_n": n}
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
        checks[s] = shuffled(f"{seed}|r7|check|{ds}|drop_s11", st.lost[s])[:N_CHECK]
        for u in checks[s]:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            trace.append({"dataset": ds, "unit": u, "rule": f"check:{ds}/drop_s11", "y": st.known[(ds, u)]})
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
        take = shuffled(f"{seed}|r7|ppi|{ds}|drop_s11", cands)[:max(0, alloc.get(s, 0))]
        drawn = []
        for u in take:
            if len(st.order) >= st.B or not st.review(session, ds, u):
                break
            drawn.append(u)
            trace.append({"dataset": ds, "unit": u, "rule": f"ppi:{ds}/drop_s11", "y": st.known[(ds, u)]})
        ppi_sets[s] = drawn
    out = st.build_output(
        "r7_c1_split_check_ppi",
        "R7 C1 (model-assisted): 3 random check engines per drop_s11 reserved for a separate Poisson-binomial consistency check; remaining budget random PPI sample disjoint from check set; model-assisted 超限 iff PPI proposes 超限 and separate check is 未发现不一致",
        ["结局只来自 reveal 返回值。", "模型辅助提示，不是有保证的判定。", "只允许 证据不足->超限。", "预登记 analysis_round7/预登记_轮7.md"],
        {"selection_trace": trace, "check_sets": {f"{a}/{b}": v for (a, b), v in checks.items()},
         "allocation": {f"{a}/{b}": q for (a, b), q in alloc.items()}},
    )
    for sc in out["scenarios"]:
        key = (sc["dataset"], sc["scenario_id"])
        if key not in targets:
            continue
        ds = key[0]
        cons = sc["decision"]
        sc["conservative_decision"] = cons
        chk_units = [(ds, u) for u in checks[key] if (ds, u) in st.known]
        chk = consistency_check(chk_units, st, pf)
        ppiS = [u for u in st.lost[key] if (ds, u) in st.known and u not in checks[key]]
        prop, diag = ppi_on_set(st, pf, key, ppiS)
        diag.update(chk)
        diag["r7_check_set"] = checks[key]
        diag["r7_ppi_proposal"] = prop
        diag["r7_status"] = "模型辅助提示，不是有保证的判定"
        diag["conservative_decision"] = cons
        allow = cons == "证据不足" and prop == "超限" and chk["r6_consistency"] == "未发现不一致"
        diag["r7_model_assisted_over_allowed"] = bool(allow)
        sc["diagnostics"].update(diag)
        if allow:
            sc["decision"] = "超限"
    return out
