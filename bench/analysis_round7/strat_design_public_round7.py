#!/usr/bin/env python3
"""Round-7 design-stage calculation for stratified designs, PUBLIC INFORMATION ONLY (scenarios + prob_full).
No labels/ or frozen truth read."""
import csv, json, itertools
from math import comb
from pathlib import Path
from functools import lru_cache
ROOT = Path(__file__).resolve().parents[1]
alpha = 0.05
scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
pf = {}
for r in csv.DictReader(open(ROOT / "public/alarm_diff_table.csv")):
    pf[(r["dataset"], int(r["unit"]))] = float(r["prob_full"])
lost = {(s["dataset"], s["scenario_id"]): sorted(s["lost_alarm_units"]) for s in scen}
N = {s["dataset"]: s["N"] for s in scen}
cap = {ds: int(0.02 * N[ds] + 1e-9) for ds in N}

@lru_cache(None)
def hg(M, K, n):
    return tuple(comb(K, x) * comb(M - K, n - x) / comb(M, n) if 0 <= x <= K and 0 <= n - x <= M - K else 0.0 for x in range(n + 1))

def tail_sum(strata, Ks, T):
    """P(T_hat >= T) ; strata: list of (M_h, n_h)."""
    dist = {0.0: 1.0}
    for (M, n), K in zip(strata, Ks):
        nd = {}
        for x, px in enumerate(hg(M, K, n)):
            if px == 0: continue
            add = M * x / n
            for t, pt in dist.items():
                nd[round(t + add, 9)] = nd.get(round(t + add, 9), 0) + pt * px
        dist = nd
    return sum(p for t, p in dist.items() if t >= T - 1e-9)

def comps(total, Ms):
    if len(Ms) == 1:
        if 0 <= total <= Ms[0]: yield (total,)
        return
    for k in range(0, min(total, Ms[0]) + 1):
        for rest in comps(total - k, Ms[1:]):
            yield (k,) + rest

_pc = {}
def maxp(strata, Kmax, T, capv):
    key = (tuple(strata), Kmax, T, capv)
    if key in _pc: return _pc[key]
    Ms = [M for M, n in strata]
    best = 0.0
    for Kt in range(0, Kmax + 1):
        for Ks in comps(Kt, Ms):
            best = max(best, tail_sum(strata, Ks, T))
    _pc[key] = best
    return best

def strat_reject(strata, f, capv):
    T = sum(M * x / n for (M, n), x in zip(strata, f))
    return maxp(strata, capv, round(T, 9), capv) <= alpha, T

def pb(ps):
    d = [1.0]
    for p in ps:
        nd = [0.0] * (len(d) + 1)
        for k, v in enumerate(d):
            nd[k] += v * (1 - p); nd[k + 1] += v * p
        d = nd
    return d

def model_power_strat(ds, nA, nB, only20=False):
    s11 = lost[(ds, "drop_s11")]
    if only20:
        s20 = set(lost[(ds, "drop_s20")]); A = [u for u in s11 if u in s20]
    else:
        ids = {s["scenario_id"] for s in scen if s["dataset"] == ds} - {"drop_s11"}
        A = [u for u in s11 if any(u in lost[(ds, sid)] for sid in ids)]
    Bs = [u for u in s11 if u not in A]
    strata = [(len(A), nA), (len(Bs), nB)]
    c = cap[ds]
    # rejection lookup for all (fA,fB)
    rej = {}
    for fA in range(nA + 1):
        for fB in range(nB + 1):
            rej[(fA, fB)] = strat_reject(strata, (fA, fB), c)[0]
    tot = 0.0
    for SA in itertools.combinations(A, nA):
        dA = pb([pf[(ds, u)] for u in SA]); wA = 1 / comb(len(A), nA)
        for SB in itertools.combinations(Bs, nB):
            dB = pb([pf[(ds, u)] for u in SB]); wB = 1 / comb(len(Bs), nB)
            for fA, pA in enumerate(dA):
                for fB, pB in enumerate(dB):
                    if rej[(fA, fB)]:
                        tot += wA * wB * pA * pB
    # size: max rejection prob over H0 under worst config (design-based), enumerate all compositions with K<=cap
    size = 0.0
    for Kt in range(c + 1):
        for KA, KB in comps(Kt, [len(A), len(Bs)]):
            pr = sum(hg(len(A), KA, nA)[fA] * hg(len(Bs), KB, nB)[fB] for fA in range(nA + 1) for fB in range(nB + 1) if rej[(fA, fB)])
            size = max(size, pr)
    crit = [(fA, fB) for (fA, fB), r in rej.items() if r]
    # P(anchor sample contains a 0) under model = 1 - prod over sampled A of p
    p_s20 = 0.0
    for SA in itertools.combinations(A, nA):
        dA = pb([pf[(ds, u)] for u in SA]); p_s20 += (1 - dA[nA]) / comb(len(A), nA)
    return {"strata_sizes": [len(A), len(Bs)], "n": [nA, nB], "model_power": round(tot, 4), "max_type1_over_H0": round(size, 4),
            "rejection_region_(fA,fB)": sorted(crit), "model_P(drop_s20 gets a 0 from stratum A sample)": round(p_s20, 4)}

out = {"note": "public-only; stratified design with conservative exact test maximizing tail prob over H0 compositions; statistic T = sum_h M_h f_h / n_h", "results": {}}
for ds in ["FD002", "FD004"]:
    for (nA, nB) in [(1, 2), (1, 3), (1, 4), (2, 2), (2, 3)]:
        out["results"][f"{ds}_shared_strata_nA{nA}_nB{nB}"] = model_power_strat(ds, nA, nB)
        out["results"][f"{ds}_drop_s20_strata_nA{nA}_nB{nB}"] = model_power_strat(ds, nA, nB, only20=True)
print(json.dumps(out, ensure_ascii=False, indent=1))
Path(__file__).with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
