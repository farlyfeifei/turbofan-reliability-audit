#!/usr/bin/env python3
"""Round-16 PUBLIC-ONLY planning screen of guaranteed designs (planning model Y ~ Bernoulli(public prob_full),
both V1 anchors assumed Y=0, frames M=20 / 19, k_prev=0). Enumerates ordered sequential-PPS paths exactly.
Designs: 14B S1 reference; S1 + randomized tests; randomized A1 (reverse order); fixed splits with randomized tests.
Reads config/locked.json and public/ only. Output: public_screen_designs_r16.json (this directory)."""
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
    frames[ds] = {"units": fr, "pf": np.array([P["pf"][(ds, u)] for u in fr]), "M": len(fr)}


def phi_of(ds, n, g, boundary):
    r = cells[f"{ds}|n={n}|g={g}"]["randomized"]
    if r is None or r["boundary_f"] != boundary:
        return 0.0
    return r["phi"]


class Lib:
    """Per library: planning reject probability for each reviewed SET (mask), for given n, weights, rule."""
    def __init__(self, ds):
        self.ds = ds
        self.pf = frames[ds]["pf"]
        self.M = frames[ds]["M"]
        self.cache = {}

    def pb_reject(self, mask, n, fmin_full, boundary=None, phi=0.0):
        idx = [i for i in range(self.M) if (mask >> i) & 1]
        d = np.zeros(n + 1); d[0] = 1.0
        for i in idx:
            p = self.pf[i]; d[1:] = d[1:] * (1 - p) + d[:-1] * p; d[0] *= (1 - p)
        v = d[fmin_full:].sum()
        if boundary is not None and phi > 0:
            v += phi * d[boundary]
        return float(v)

    def set_power(self, mask, n, fmin_full, boundary=None, phi=0.0):
        key = (mask, n, fmin_full, boundary, round(phi, 12))
        if key not in self.cache:
            self.cache[key] = self.pb_reject(mask, n, fmin_full, boundary, phi)
        return self.cache[key]


def mask_of(seq):
    m = 0
    for i in seq:
        m |= 1 << int(i)
    return m


L2 = Lib("FD002"); L4 = Lib("FD004")


def fd002_s1_paths(weights, rand=False):
    """Enumerate FD002 ordered paths of length 4 under S1 early-stop; return list of (prob, reject_plan, used)."""
    perms, p = ordered_paths(weights, 4)
    out = []
    phi4 = phi_of("FD002", 4, G_Q4["FD002"], 2) if rand else 0.0
    for seq, pr in zip(perms, p):
        y = None
        f = [int(frames["FD002"]["pf"][i] >= 0) for i in seq]  # placeholder, replaced below by planning via sets
        out.append((seq, pr))
    return out, phi4


def s1_fd002_stop(pf, seq):
    """Planning is over random Y; stopping depends on realized Y. Return list of (stop_len, prefix_mask, pathprob_factor handled outside)."""
    return None


def enumerate_first_stage(ds, weights, nmax, stop_rule):
    """Enumerate ordered paths and, for planning, all Y configurations on the units that appear in prefixes.
    Simpler exact approach: enumerate ordered sequences; for each sequence enumerate Y on its nmax units (2^nmax),
    compute stop length, final reviewed set, and rejection prob contribution.
    Returns dict keyed by (final_set_mask, used) -> planning probability mass, plus reject accounting handled by caller."""
    raise NotImplementedError


results = {}

# ---------- generic exact planning evaluation for 'first library sequential with early stop, second gets remainder' ----------
def eval_seq_transfer(first, second, w_first, nmax_first, stop_fn, second_rule, first_rule, rand_second_n=None):
    """first/second: 'FD002'/'FD004'. stop_fn(prefix_y_list) returns True to stop after this prefix.
    first_rule(used, set_mask, y_unused?) -> planning handled via realized Y enumeration.
    We enumerate realized Y on the first library? Planning Y are random; instead enumerate Y of all first-library units
    is 2^20 impossible. So enumerate ordered sequence + Y on the sequence units only (2^nmax), which suffices because
    stopping and rejection depend only on reviewed units.
    Returns planning P(both reject) and details."""
    Lf = L2 if first == "FD002" else L4
    Ls = L2 if second == "FD002" else L4
    perms, p = ordered_paths(w_first, nmax_first)
    total = 0.0
    hist = {}
    yconf = list(itertools.product([0, 1], repeat=nmax_first))
    pf_f = Lf.pf
    for seq, pr in zip(perms, p):
        pfs = [pf_f[i] for i in seq]
        for yc in yconf:
            py = 1.0
            for yy, pp in zip(yc, pfs):
                py *= pp if yy == 1 else (1 - pp)
            if py == 0.0:
                continue
            used = nmax_first
            for m in range(1, nmax_first + 1):
                if stop_fn(list(yc[:m]), m):
                    used = m
                    break
            prefix = seq[:used]
            rej_first = first_rule(prefix, list(yc[:used]), used)
            n_second = 8 - used
            hist[n_second] = hist.get(n_second, 0.0) + pr * py
            if rej_first <= 0:
                continue
            ps = second_rule(n_second)
            total += pr * py * rej_first * ps
    return total, {str(k): float(v) for k, v in sorted(hist.items())}


# second-library planning power given its n, by exact subset enumeration with deterministic or randomized rule
sec_cache = {}
def second_power_factory(second, rule_by_n):
    Ls = L2 if second == "FD002" else L4
    tabs = {}
    def power(n_second):
        n, g, fmin, boundary, phi = rule_by_n(n_second)
        if n <= 0:
            return 0.0
        key = (second, n, g, fmin, boundary, round(phi, 12))
        if key not in sec_cache:
            w = [size_trunc(p, g) for p in Ls.pf]
            tab = subset_table(w, n)
            vals = np.array([Ls.set_power(int(m), n, fmin, boundary, phi) for m in tab["masks"]])
            sec_cache[key] = float(tab["pv"] @ vals)
        return sec_cache[key]
    return power


def stop_S1(prefix, m):
    f = sum(prefix)
    if m == 2 and f == 0:
        return True
    if m == 3 and f == 3:
        return True
    if m == 3 and f <= 1:
        return True
    return False


def first_rule_S1(prefix, ys, used):
    # deterministic count test at n=used: reject iff f>=3 (n>=3); n=2 cannot reject
    f = sum(ys)
    return 1.0 if (used >= 3 and f >= 3) else 0.0


def s1_second_rule(n_second):
    if n_second >= 5:
        return (5, MILD, 3, None, 0.0)
    if n_second == 4:
        return (4, G_Q4["FD004"], 3, None, 0.0)
    if n_second == 3:
        return (3, G_Q4["FD004"], 3, None, 0.0)
    return (0, 0, 99, None, 0.0)


w2q = [size_trunc(p, G_Q4["FD002"]) for p in frames["FD002"]["pf"]]
w4q = [size_trunc(p, G_Q4["FD004"]) for p in frames["FD004"]["pf"]]

res, hist = eval_seq_transfer("FD002", "FD004", w2q, 4, stop_S1, second_power_factory("FD004", s1_second_rule), first_rule_S1)
results["S1_ref_planning"] = {"p_both": res, "hist_n_second": hist}
print("S1 planning", res, hist, round(time.time() - t0, 1), flush=True)

# S1 + randomized tests: FD002 n=4 boundary f=2 ; FD004 n=4 boundary f=2 ; FD004 n=5 boundary f=2
def first_rule_S1_rand(prefix, ys, used):
    f = sum(ys)
    if used >= 3 and f >= 3:
        return 1.0
    if used == 4 and f == 2:
        return phi_of("FD002", 4, G_Q4["FD002"], 2)
    if used == 3 and f == 2:
        return phi_of("FD002", 3, G_Q4["FD002"], 2)
    return 0.0

def s1_second_rule_rand(n_second):
    if n_second >= 6:
        # use all 6 with randomized boundary f=3; choose gamma by planning later
        g = s1_second_rule_rand.g6
        return (6, g, 4, 3, phi_of("FD004", 6, g, 3))
    if n_second == 5:
        return (5, MILD, 3, 2, phi_of("FD004", 5, MILD, 2))
    if n_second == 4:
        return (4, G_Q4["FD004"], 3, 2, phi_of("FD004", 4, G_Q4["FD004"], 2))
    if n_second == 3:
        return (3, G_Q4["FD004"], 3, 2, phi_of("FD004", 3, G_Q4["FD004"], 2))
    return (0, 0, 99, None, 0.0)

# NOTE: randomized boundary at FD002 early stop: if used==3 because f==3 -> already reject; randomized only matters for used==4.
for g6 in [0.0, 2.3]:
    s1_second_rule_rand.g6 = g6
    res, hist = eval_seq_transfer("FD002", "FD004", w2q, 4, stop_S1, second_power_factory("FD004", s1_second_rule_rand), first_rule_S1_rand)
    results[f"S1_rand_all_n6g{g6}_planning"] = {"p_both": res, "hist_n_second": hist}
    print("S1 rand", g6, res, hist, round(time.time() - t0, 1), flush=True)

json.dump({"note": __doc__, "results": results, "elapsed_sec": round(time.time() - t0, 1)},
          open(HERE / "public_screen_designs_r16.json", "w"), indent=1, ensure_ascii=False)
print("WROTE", round(time.time() - t0, 1))
