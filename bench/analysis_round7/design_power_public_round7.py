#!/usr/bin/env python3
"""Round-7 design-stage calculation, PUBLIC INFORMATION ONLY.
Uses public/scenarios_public.json and public/alarm_diff_table.csv (prob_full). Does not read labels/ or frozen truth.
Model-based planning probabilities assume Y_i ~ independent Bernoulli(prob_full_i); this is a planning assumption only.
"""
import csv, json, itertools, random
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def hyper_tail_ge(M, K, n, f):
    if f <= max(0, n - (M - K)): return 1.0
    if f > min(n, K): return 0.0
    return min(1.0, sum(comb(K, x) * comb(M - K, n - x) / comb(M, n) for x in range(f, min(n, K) + 1) if n - x <= M - K))

scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
pf = {}
for r in csv.DictReader(open(ROOT / "public/alarm_diff_table.csv")):
    pf[(r["dataset"], int(r["unit"]))] = float(r["prob_full"])
lost = {(s["dataset"], s["scenario_id"]): sorted(s["lost_alarm_units"]) for s in scen}
N = {s["dataset"]: s["N"] for s in scen}
cap = {ds: int(0.02 * N[ds] + 1e-9) for ds in N}
alpha = 0.05
out = {"note": "public-only design calculation; model-based planning uses prob_full as Bernoulli probabilities", "cap": cap, "strata": {}, "crit": {}, "model_power": {}}
info = {}
for ds in ["FD002", "FD004"]:
    s11 = lost[(ds, "drop_s11")]; s20 = set(lost[(ds, "drop_s20")])
    shared = [u for u in s11 if any(u in lost[(ds, sid)] for sid in {s["scenario_id"] for s in scen if s["dataset"] == ds} - {"drop_s11"})]
    other = [u for u in s11 if u not in shared]
    shared20 = [u for u in s11 if u in s20]
    info[ds] = dict(s11=s11, shared=shared, other=other, shared20=shared20)
    out["strata"][ds] = {"M_s11": len(s11), "shared_with_other_scenarios": shared, "exclusive": other,
        "shared_with_drop_s20": shared20,
        "sum_prob_full_shared": round(sum(pf[(ds, u)] for u in shared), 4),
        "mean_prob_full_shared": round(sum(pf[(ds, u)] for u in shared) / len(shared), 4),
        "sum_prob_full_exclusive": round(sum(pf[(ds, u)] for u in other), 4),
        "mean_prob_full_exclusive": round(sum(pf[(ds, u)] for u in other) / len(other), 4),
        "drop_s20_only_units": [u for u in s20 if u not in s11]}

# critical values
for ds in ["FD002", "FD004"]:
    c = cap[ds]; M = len(info[ds]["s11"])
    # SRS after one anchor (anchor in s11), M_rem = M-1, k_prev unknown 0/1
    tab = {}
    for n in range(2, 7):
        row = {}
        for kprev in (0, 1):
            crit = None
            for f in range(0, n + 1):
                if hyper_tail_ge(M - 1, c - kprev, n, f) <= alpha:
                    crit = f; break
            row[f"k_prev={kprev}"] = crit
        tab[f"n={n}"] = row
    out["crit"][f"{ds}_SRS_after_anchor"] = tab

def pb_dist(ps):
    d = [1.0]
    for p in ps:
        nd = [0.0] * (len(d) + 1)
        for k, v in enumerate(d):
            nd[k] += v * (1 - p); nd[k + 1] += v * p
        d = nd
    return d

def model_reject_prob_srs(ds, n, anchor_in_s11=True):
    """V1-like: deterministic anchor (V1 anchors are in s11), then SRS of n from the rest; anchor outcome random under model."""
    s11 = info[ds]["s11"]; c = cap[ds]
    anchor = {"FD002": 62, "FD004": 67}[ds]
    rest = [u for u in s11 if u != anchor]
    pa = pf[(ds, anchor)]
    tot = 0.0
    for ya in (0, 1):
        wa = pa if ya else 1 - pa
        for S in itertools.combinations(rest, n):
            wS = 1.0 / comb(len(rest), n)
            dist = pb_dist([pf[(ds, u)] for u in S])
            for f, pf_ in enumerate(dist):
                if hyper_tail_ge(len(rest), c - ya, n, f) <= alpha:
                    tot += wa * wS * pf_
    return tot

for ds in ["FD002", "FD004"]:
    out["model_power"][f"{ds}_V1like_SRS"] = {f"n={n}": round(model_reject_prob_srs(ds, n), 4) for n in range(3, 7)}
print(json.dumps(out, ensure_ascii=False, indent=1))
(Path(__file__).with_suffix(".json")).write_text(json.dumps(out, ensure_ascii=False, indent=1))
