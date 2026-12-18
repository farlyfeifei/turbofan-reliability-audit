#!/usr/bin/env python3
"""Round 5 design-stage calculation (PUBLIC data only; does not read labels/ or frozen truth).

For each dataset, list engines that are lost-alarm in that dataset's drop_s20 (public), count how
many other scenarios they are lost in, and compute the exact hypergeometric power of a simple random
sample of size n from the remaining Lost(drop_s11) under the *planning alternative* that every
not-yet-revealed lost engine of drop_s11 is a new false negative (K' = M'). This planning alternative
uses no outcomes; it is a design assumption stated in the preregistration.
"""
import json, math
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sc = json.loads((ROOT / "public/scenarios_public.json").read_text())
L = {(s["dataset"], s["scenario_id"]): sorted(s["lost_alarm_units"]) for s in sc}
N = {"FD002": 259, "FD004": 248}
L_rate = 0.02

def cap(n):
    c = int(math.floor(L_rate * n + 1e-12))
    while (c + 1) / n <= L_rate: c += 1
    while c / n > L_rate: c -= 1
    return c

def tail_ge(M, K, n, f):
    return sum(comb(K, x) * comb(M - K, n - x) for x in range(f, min(n, K) + 1) if 0 <= n - x <= M - K) / comb(M, n)

def lower_bound(M, n, f, a):
    best = max(0, f + (M - n) - (M - 0))  # trivial
    lb = f
    for K0 in range(f, M - (n - f) + 1):
        if tail_ge(M, K0, n, f) <= a:
            lb = K0 + 1
        else:
            break
    return lb

def crit(M, K0, n, a):
    for f in range(max(0, n - (M - K0)), n + 1):
        if tail_ge(M, K0, n, f) <= a:
            return f
    return None

out = {"note": "public-only design calculation", "datasets": {}}
for ds in ["FD002", "FD004"]:
    c = cap(N[ds])
    s11 = L[(ds, "drop_s11")]
    s20 = L[(ds, "drop_s20")]
    rows = []
    for u in s20:
        serves = [sid for (d, sid), lst in L.items() if d == ds and u in lst]
        rows.append({"unit": u, "in_drop_s11": u in s11, "n_scenarios_served": len(serves), "scenarios": sorted(serves)})
    rows.sort(key=lambda r: (-r["n_scenarios_served"], r["unit"]))
    out["datasets"][ds] = {"cap": c, "M_s11": len(s11), "drop_s20_units": rows}
    print(ds, "cap", c, "M_s11", len(s11))
    for r in rows:
        print("   ", r)

print("\nPower under planning alternative K'=M' (i.e. prob of rejection depends on how many sampled are 1)")
tab = {}
for ds, M_after in [("FD002", 20), ("FD004", 19)]:
    c = cap(N[ds])
    tab[ds] = {}
    for a in [0.05, 0.025]:
        for n in range(1, 9):
            # population M_after, null K0 = cap - k_prev, with k_prev=0 if anchor returns 0
            K0 = c
            cf = crit(M_after, K0, n, a)
            tab[ds][f"alpha={a},n={n}"] = {"crit_f": cf, "lower_bound_at_crit": lower_bound(M_after, n, cf, a) if cf is not None else None,
                                           "can_reject_only_if": cf}
            print(ds, "M'", M_after, "alpha", a, "n", n, "crit f>=", cf,
                  "LB at crit", lower_bound(M_after, n, cf, a) if cf is not None else None)
out["hypergeom_planning"] = tab
(Path(__file__).parent / "design_power_public.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
