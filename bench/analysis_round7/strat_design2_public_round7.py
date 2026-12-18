#!/usr/bin/env python3
"""Round-7 design-stage calculation, part 2, PUBLIC INFORMATION ONLY. No labels/ or frozen truth read.
(a) stratified test variants; (b) exclusive-stratum-only sampling with deterministic anchors;
(c) stratified sampling that conditions on deterministic anchors."""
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
ANCH = {"FD002": 62, "FD004": 67}

@lru_cache(None)
def hg(M, K, n):
    return tuple(comb(K, x) * comb(M - K, n - x) / comb(M, n) if 0 <= x <= K and 0 <= n - x <= M - K else 0.0 for x in range(n + 1))

def pb(ps):
    d = [1.0]
    for p in ps:
        nd = [0.0] * (len(d) + 1)
        for k, v in enumerate(d):
            nd[k] += v * (1 - p); nd[k + 1] += v * p
        d = nd
    return d

def shared_set(ds):
    ids = {s["scenario_id"] for s in scen if s["dataset"] == ds} - {"drop_s11"}
    return [u for u in lost[(ds, "drop_s11")] if any(u in lost[(ds, sid)] for sid in ids)]

def strat_dist(strata, Ks, stat):
    dist = {}
    dist[0.0] = 1.0
    for (M, n), K in zip(strata, Ks):
        nd = {}
        for x, px in enumerate(hg(M, K, n)):
            if px == 0: continue
            add = stat(M, n, x)
            for t, pt in dist.items():
                k = round(t + add, 9); nd[k] = nd.get(k, 0) + pt * px
        dist = nd
    return dist

def comps(total, Ms):
    if len(Ms) == 1:
        if 0 <= total <= Ms[0]: yield (total,)
        return
    for k in range(0, min(total, Ms[0]) + 1):
        for rest in comps(total - k, Ms[1:]):
            yield (k,) + rest

STATS = {"weighted_T": lambda M, n, x: M * x / n, "raw_sum": lambda M, n, x: x}

def make_reject(strata, capv, Kfix, statname):
    """Kfix: known failures among engines outside the strata (e.g. deterministic anchors); returns dict (f)->reject."""
    stat = STATS[statname]
    Ms = [M for M, n in strata]
    ranges = [range(n + 1) for M, n in strata]
    # precompute distributions
    dists = {}
    for Kt in range(0, max(0, capv - Kfix) + 1):
        for Ks in comps(Kt, Ms):
            dists[Ks] = strat_dist(strata, Ks, stat)
    rej = {}
    for f in itertools.product(*ranges):
        T = round(sum(stat(M, n, x) for (M, n), x in zip(strata, f)), 9)
        best = 0.0
        for Ks, d in dists.items():
            best = max(best, sum(p for t, p in d.items() if t >= T - 1e-9))
        if capv - Kfix < 0: best = 0.0
        rej[f] = best <= alpha
    return rej

def model_power(ds, strata_units, ns, Kfix_units_probs, rej):
    tot = 0.0
    per = []
    for units, n in zip(strata_units, ns):
        opts = []
        for S in itertools.combinations(units, n):
            opts.append((1 / comb(len(units), n), pb([pf[(ds, u)] for u in S])))
        per.append(opts)
    # Kfix distribution
    kfixd = pb(Kfix_units_probs) if Kfix_units_probs is not None else [1.0]
    for kf, pk in enumerate(kfixd):
        r = rej[kf] if isinstance(rej, dict) and all(isinstance(k, int) for k in rej) else rej
        for combo in itertools.product(*per):
            w = pk
            for wi, _ in combo: w *= wi
            for f in itertools.product(*[range(len(d)) for _, d in combo]):
                p = w
                for (_, d), fi in zip(combo, f): p *= d[fi]
                if r[tuple(f)]: tot += p
    return tot

out = {"note": "public-only design calculations", "strat_anchor_conditioned": {}, "exclusive_only": {}, "strat_no_anchor": {}}

# (c) deterministic anchor (V1 anchor) then stratified: stratum A = shared \ {anchor}, nA=1 ; stratum B exclusive nB
for ds in ["FD002", "FD004"]:
    a = ANCH[ds]; s11 = lost[(ds, "drop_s11")]
    A = [u for u in shared_set(ds) if u != a]; Bs = [u for u in s11 if u not in shared_set(ds)]
    for nB in [2, 3, 4]:
        strata = [(len(A), 1), (len(Bs), nB)]
        for st in STATS:
            rej = {kf: make_reject(strata, cap[ds], kf, st) for kf in (0, 1)}
            mp = model_power(ds, [A, Bs], [1, nB], [pf[(ds, a)]], rej)
            out["strat_anchor_conditioned"][f"{ds}_nA1_nB{nB}_{st}"] = {"model_power": round(mp, 4),
                "rej_kanchor0": sorted([list(f) for f, v in rej[0].items() if v]),
                "rej_kanchor1": sorted([list(f) for f, v in rej[1].items() if v])}

# (a') no anchor, stratified nA=1 exclusive rest; drop_s20 settled only if stratum A sample has a 0
for ds in ["FD002", "FD004"]:
    s11 = lost[(ds, "drop_s11")]
    A = shared_set(ds); Bs = [u for u in s11 if u not in A]
    for nA, nB in [(1, 3), (1, 4)]:
        strata = [(len(A), nA), (len(Bs), nB)]
        for st in STATS:
            rej = make_reject(strata, cap[ds], 0, st)
            mp = model_power(ds, [A, Bs], [nA, nB], None, rej)
            out["strat_no_anchor"][f"{ds}_nA{nA}_nB{nB}_{st}"] = {"model_power": round(mp, 4), "rej": sorted([list(f) for f, v in rej.items() if v])}

# (b) deterministic anchors on both datasets (2 reviews), then SRS from EXCLUSIVE stratum of drop_s11 only.
# valid test: reject K_B <= cap - k_anchor (since K >= K_B + k_anchor... anchor in shared stratum, K = K_A + K_B)
def hyper_tail_ge(M, K, n, f):
    return sum(hg(M, K, n)[x] for x in range(f, n + 1)) if K >= 0 else 0.0
for ds in ["FD002", "FD004"]:
    a = ANCH[ds]; s11 = lost[(ds, "drop_s11")]
    Bs = [u for u in s11 if u not in shared_set(ds)]
    for n in range(2, 7):
        res = {}
        for kf in (0, 1):
            crit = next((f for f in range(n + 1) if hyper_tail_ge(len(Bs), cap[ds] - kf, n, f) <= alpha), None)
            res[kf] = crit
        tot = 0.0
        pa = pf[(ds, a)]
        for kf in (0, 1):
            wa = pa if kf else 1 - pa
            if res[kf] is None: continue
            for S in itertools.combinations(Bs, n):
                d = pb([pf[(ds, u)] for u in S])
                tot += wa / comb(len(Bs), n) * sum(d[res[kf]:])
        out["exclusive_only"][f"{ds}_n={n}"] = {"crit_by_anchor": {str(k): v for k, v in res.items()}, "model_power": round(tot, 4), "M_B": len(Bs)}
print(json.dumps(out, ensure_ascii=False, indent=1))
Path(__file__).with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
