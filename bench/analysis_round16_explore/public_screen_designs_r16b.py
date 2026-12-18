#!/usr/bin/env python3
"""Round-16 PUBLIC-ONLY planning screen, part b: reverse order (FD004 first) with deterministic or randomized tests on
FD002 when FD002 receives n in {5,6}; and fixed splits. Planning model Y ~ Bernoulli(public prob_full), V1 anchors Y=0.
Reads config/locked.json and public/ only. Output: public_screen_designs_r16b.json."""
import json, time, itertools
import numpy as np
from pathlib import Path
from common16 import *
from seq16 import ordered_paths

HERE = Path(__file__).resolve().parent
t0 = time.time()
P = public_structure()
G_Q4 = {"FD002": 1.35, "FD004": 2.30}
MILD = 0.50
cells = json.load(open(HERE / "public_screen_cells_r16.json"))["cells"]
frames = {}
for ds in ["FD002", "FD004"]:
    a = P["anchors"][ds]
    fr = sorted(u for u in P["lost"][(ds, "drop_s11")] if u != a)
    frames[ds] = {"pf": np.array([P["pf"][(ds, u)] for u in fr]), "M": len(fr)}


def phi_of(ds, n, g, boundary):
    r = cells.get(f"{ds}|n={n}|g={g}", {}).get("randomized")
    if r is None or r["boundary_f"] != boundary:
        return 0.0
    return r["phi"]


def pb_pmf(ps):
    d = np.zeros(len(ps) + 1); d[0] = 1.0
    for p in ps:
        d[1:] = d[1:] * (1 - p) + d[:-1] * p; d[0] *= (1 - p)
    return d


power_cache = {}
def lib_power(ds, n, g, fmin, boundary=None, phi=0.0):
    """Planning power of fixed-n design: reject f>=fmin surely, f==boundary with prob phi."""
    if n <= 0:
        return 0.0
    key = (ds, n, g, fmin, boundary, round(phi, 12))
    if key in power_cache:
        return power_cache[key]
    pf = frames[ds]["pf"]
    tab = subset_table([size_trunc(p, g) for p in pf], n)
    vals = []
    for c in tab["combs"]:
        d = pb_pmf([pf[i] for i in c])
        v = d[fmin:].sum()
        if boundary is not None and phi > 0:
            v += phi * d[boundary]
        vals.append(v)
    power_cache[key] = float(tab["pv"] @ np.array(vals))
    return power_cache[key]


def stop_A(prefix, m):
    f = sum(prefix)
    if m == 2 and f == 0:
        return True
    if m == 3 and f == 3:
        return True
    if m == 3 and f <= 1:
        return True
    return False


def reverse(fd004_gamma, fd002_rules, nmax=4):
    """FD004 first, Q4 weights, S1-like early stop; FD002 gets 8-used with rules fd002_rules(n) -> (n, g, fmin, boundary, phi)."""
    pf4 = frames["FD004"]["pf"]
    w4 = [size_trunc(p, fd004_gamma) for p in pf4]
    perms, p = ordered_paths(w4, nmax)
    tot = 0.0; hist = {}
    for seq, pr in zip(perms, p):
        for yc in itertools.product([0, 1], repeat=nmax):
            py = 1.0
            for yy, i in zip(yc, seq):
                pp = pf4[i]; py *= pp if yy == 1 else (1 - pp)
            used = nmax
            for m in range(1, nmax + 1):
                if stop_A(list(yc[:m]), m):
                    used = m; break
            f = sum(yc[:used])
            rej4 = 1.0 if (used >= 3 and f >= 3) else 0.0
            n2 = 8 - used
            hist[n2] = hist.get(n2, 0.0) + pr * py
            if rej4 <= 0:
                continue
            n, g, fmin, b, phi = fd002_rules(n2)
            tot += pr * py * rej4 * lib_power("FD002", n, g, fmin, b, phi)
    return tot, {str(k): float(v) for k, v in sorted(hist.items())}


def fd002_det(n2):
    if n2 >= 6:
        return (6, 1.35, 4, None, 0.0)
    if n2 == 5:
        return (5, 1.35, 4, None, 0.0)
    if n2 == 4:
        return (4, 1.35, 3, None, 0.0)
    if n2 == 3:
        return (3, 1.35, 3, None, 0.0)
    return (0, 0, 99, None, 0.0)


def mk_fd002_rand(g5, g6):
    def r(n2):
        if n2 >= 6:
            return (6, g6, 4, 3, phi_of("FD002", 6, g6, 3))
        if n2 == 5:
            return (5, g5, 4, 3, phi_of("FD002", 5, g5, 3))
        if n2 == 4:
            return (4, 1.35, 3, 2, phi_of("FD002", 4, 1.35, 2))
        if n2 == 3:
            return (3, 1.35, 3, 2, phi_of("FD002", 3, 1.35, 2))
        return (0, 0, 99, None, 0.0)
    return r


out = {}
r, h = reverse(2.30, fd002_det)
out["A1_like_reverse_det"] = {"p_both": r, "hist_n_FD002": h}
print("reverse det", r, h, round(time.time() - t0, 1), flush=True)
for g5 in [0.0, 1.35, 2.0, 2.5, 3.0]:
    for g6 in [1.35, 2.0, 3.0]:
        r, h = reverse(2.30, mk_fd002_rand(g5, g6))
        out[f"reverse_rand_g5={g5}_g6={g6}"] = {"p_both": r, "hist_n_FD002": h}
        print("reverse rand", g5, g6, r, round(time.time() - t0, 1), flush=True)

# fixed splits with randomized tests
fixed = {}
for n2 in [3, 4, 5]:
    n4 = 8 - n2
    for g2 in [0.0, 1.35, 2.0, 3.0]:
        for g4 in [0.0, 0.5, 2.3, 3.0]:
            def best(ds, n, g):
                c = cells.get(f"{ds}|n={n}|g={g}")
                if c is None:
                    return None
                det = c["plan_power_det"]
                rr = c["randomized"]
                if rr is not None and rr["plan_power_rand"] > det:
                    return (rr["plan_power_rand"], "rand", rr["boundary_f"], rr["phi"])
                return (det, "det", None, 0.0)
            a = best("FD002", n2, g2); b = best("FD004", n4, g4)
            if a is None or b is None:
                continue
            fixed[f"FD002 n={n2} g={g2} | FD004 n={n4} g={g4}"] = {"FD002": a, "FD004": b, "p_both": a[0] * b[0]}
out["fixed_splits_best_rand_or_det"] = fixed
top = sorted(fixed.items(), key=lambda kv: -kv[1]["p_both"])[:8]
for k, v in top:
    print("fixed", k, v["p_both"], v["FD002"], v["FD004"])
json.dump({"note": __doc__, "results": out, "elapsed_sec": round(time.time() - t0, 1)},
          open(HERE / "public_screen_designs_r16b.json", "w"), indent=1, ensure_ascii=False)
print("WROTE", round(time.time() - t0, 1))
