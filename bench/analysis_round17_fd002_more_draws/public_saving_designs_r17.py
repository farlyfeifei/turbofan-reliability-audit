#!/usr/bin/env python3
"""Round-17 PUBLIC-ONLY planning evaluation of anchor-saving designs (planning model Y ~ indep Bern(public prob_full)).
No labels/ or frozen/ read.

Structure (public):
  FD002 drop_s11 frame L2 (21 units); FD002 drop_s20 members inside L2: E2 = {41,43,62,146,158}; 99 only in drop_s20.
  FD004 drop_s11 frame L4 (20 units); FD004 drop_s20 members inside L4: E4 = {67,121,159,224}; 111 only in drop_s20.
  drop_s20 settled (conservative 未超限) iff some reviewed member has Y=0.

Design family evaluated exactly (enumeration of ordered sequential-PPS paths x outcome configurations):
  * optional deterministic FD002 anchor 62 first;
  * FD004 stage first: draw up to n4 sequential PPS from FD004 drop_s11 frame (anchor frame if FD004 anchor taken first);
    count test on FD004 (exact fmin / randomized boundary from public Type I), evaluated at the realized n4.
  * FD004 drop_s20 fallback: if unsettled and 67 unreviewed, review 67 (V1 anchor).
  * FD002 drop_s20 fallback: if no FD002 anchor and unsettled, review 62.
  * remaining budget -> FD002 drop_s11 draws (frame = unreviewed L2 units); count test at realized n2 (det or randomized).
Weights w = min(prob_full, c)^gamma.
"""
import json, time, sys, itertools
import numpy as np
from common17 import *

t0 = time.time()
P = public_structure()
lost, pf, cap = P["lost"], P["pf"], P["cap"]


class Frame:
    def __init__(self, ds, excl=()):
        self.ds = ds
        self.units = sorted(u for u in lost[(ds, "drop_s11")] if u not in excl)
        self.M = len(self.units)
        self.pf = np.array([pf[(ds, u)] for u in self.units])
        self.E = set(i for i, u in enumerate(self.units) if u in lost[(ds, "drop_s20")])
        self.K0 = cap[ds]
        self.H = h0_indicators(self.M, self.K0)
        self.cells = {}

    def cell(self, n, c, g):
        key = (n, c, g)
        if key in self.cells:
            return self.cells[key]
        if n <= 0 or n > self.M:
            self.cells[key] = None; return None
        w = [size_trunc(p, g, c) for p in self.pf]
        tab = subset_table(w, n)
        G, E = typeI_curves_count(tab, self.K0, self.H)
        curve = G.max(0)
        fmin = min([x for x in range(n + 1) if curve[x] <= ALPHA + 1e-12], default=None)
        phi = phi_for(G, E, fmin)
        # map mask -> (f index list)
        rej = {}
        res = {"fmin": fmin, "phi": phi, "typeI": float(curve[fmin]) if fmin is not None else None}
        self.cells[key] = res
        return res


def ordered_paths(weights, n):
    M = len(weights)
    w = np.asarray(weights, float)
    out = []
    def rec(prefix, rem, p):
        if len(prefix) == n or not rem:
            out.append((tuple(prefix), p)); return
        tot = sum(w[i] for i in rem)
        for i in rem:
            q = w[i] / tot if tot > 0 else 1.0 / len(rem)
            rec(prefix + [i], [j for j in rem if j != i], p * q)
    rec([], list(range(M)), 1.0)
    return out


def outcome_configs(pfv, idxs):
    for yc in itertools.product([0, 1], repeat=len(idxs)):
        p = 1.0
        for y, i in zip(yc, idxs):
            p *= pfv[i] if y == 1 else (1 - pfv[i])
        yield yc, p


def rej_prob(cell, f, rand):
    if cell is None or cell["fmin"] is None:
        return 0.0
    if f >= cell["fmin"]:
        return 1.0
    if rand and f == cell["fmin"] - 1:
        return cell["phi"]
    return 0.0



E2 = set(lost[("FD002", "drop_s20")])
E4 = set(lost[("FD004", "drop_s20")])
_cell_cache = {}


def cell_for(ds, units, kprev, n, c, g):
    """count-test cell for sampling n from `units`, with kprev known failures among pre-revealed frame members.
    H0: failures within `units` <= cap - kprev."""
    key = (ds, tuple(units), kprev, n, c, g)
    if key in _cell_cache:
        return _cell_cache[key]
    M = len(units)
    if n <= 0:
        _cell_cache[key] = None; return None
    n = min(n, M)
    K0 = max(-1, cap[ds] - kprev)
    if K0 < 0:
        _cell_cache[key] = {"fmin": 0, "phi": 0.0}; return _cell_cache[key]
    w = [size_trunc(pf[(ds, u)], g, c) for u in units]
    tab = subset_table(w, n)
    G, E = typeI_curves_count(tab, K0)
    curve = G.max(0)
    fmin = min([x for x in range(n + 1) if curve[x] <= ALPHA + 1e-12], default=None)
    _cell_cache[key] = {"fmin": fmin, "phi": phi_for(G, E, fmin), "n": n}
    return _cell_cache[key]


def subset_list(ds, units, n, c, g):
    """list of (subset units tuple, design prob)."""
    if n <= 0:
        return [((), 1.0)]
    w = [size_trunc(pf[(ds, u)], g, c) for u in units]
    tab = subset_table(w, min(n, len(units)))
    out = []
    for j, m in enumerate(tab["masks"]):
        out.append((tuple(units[i] for i in range(len(units)) if (m >> i) & 1), float(tab["pv"][j])))
    return out


def outcome_iter(ds, units):
    for yc in itertools.product([0, 1], repeat=len(units)):
        p = 1.0
        for y, u in zip(yc, units):
            q = pf[(ds, u)]
            p *= q if y == 1 else 1 - q
        yield dict(zip(units, yc)), p


def evaluate(spec, B=10):
    """Fixed-n anchor-saving design. Returns planning P18 and stats."""
    a2 = spec.get("fd002_anchor", False)
    a4 = spec.get("fd004_anchor", False)
    total = 0.0
    stats = {"n2_hist": {}, "P_s20_2_settled": 0.0, "P_s20_4_settled": 0.0, "P_fd2_reject": 0.0}
    # enumerate anchor outcomes
    anc_cases = [((), 1.0)]
    if a2:
        anc_cases = [(cs + (("FD002", y),), p * ((pf[("FD002", 62)] if y else 1 - pf[("FD002", 62)]))) for cs, p in anc_cases for y in (0, 1)]
    if a4:
        anc_cases = [(cs + (("FD004", y),), p * ((pf[("FD004", 67)] if y else 1 - pf[("FD004", 67)]))) for cs, p in anc_cases for y in (0, 1)]
    for acs, p_anc in anc_cases:
        known = {}
        if a2: known[("FD002", 62)] = dict(acs)["FD002"]
        if a4: known[("FD004", 67)] = dict(acs)["FD004"]
        used = int(a2) + int(a4)
        # ---- FD004 stage (first) ----
        fr4 = sorted(u for u in lost[("FD004", "drop_s11")] if ("FD004", u) not in known)
        n4 = min(spec["n4"], B - used, len(fr4))
        kprev4 = sum(v for (d, u), v in known.items() if d == "FD004" and u in lost[("FD004", "drop_s11")])
        cell4 = cell_for("FD004", fr4, kprev4, n4, spec["c4"], spec["g4"])
        for S4, ps4 in subset_list("FD004", fr4, n4, spec["c4"], spec["g4"]):
            for y4, py4 in outcome_iter("FD004", S4):
                w4 = p_anc * ps4 * py4
                if w4 <= 1e-15: continue
                kn = dict(known); kn.update({("FD004", u): y for u, y in y4.items()})
                left = B - used - len(S4)
                s4 = any(d == "FD004" and u in E4 and y == 0 for (d, u), y in kn.items())
                f4 = kprev4 + sum(y4.values())
                r4 = rej_prob(cell4, f4, spec.get("rand4", False))
                # fallback FD004 anchor 67
                fb_cases = [(None, 1.0)]
                if (not s4) and spec.get("fallback4", True) and left >= 1 and ("FD004", 67) not in kn:
                    q = pf[("FD004", 67)]
                    fb_cases = [(1, q), (0, 1 - q)]
                for yfb4, pfb4 in fb_cases:
                    kn2 = dict(kn); left2 = left
                    if yfb4 is not None:
                        kn2[("FD004", 67)] = yfb4; left2 -= 1
                    s4f = any(d == "FD004" and u in E4 and y == 0 for (d, u), y in kn2.items())
                    # if fallback reviewed 67 and it is in frame... it's an extra observation for FD004 drop_s11 too (pre-revealed) -- ignore for test (conservative not needed; test uses sampled set only)
                    s2 = any(d == "FD002" and u in E2 and y == 0 for (d, u), y in kn2.items())
                    fb2_cases = [(None, 1.0)]
                    if (not s2) and spec.get("fallback2", True) and left2 >= 1 and ("FD002", 62) not in kn2:
                        q = pf[("FD002", 62)]
                        fb2_cases = [(1, q), (0, 1 - q)]
                    for yfb2, pfb2 in fb2_cases:
                        kn3 = dict(kn2); left3 = left2
                        if yfb2 is not None:
                            kn3[("FD002", 62)] = yfb2; left3 -= 1
                        s2f0 = any(d == "FD002" and u in E2 and y == 0 for (d, u), y in kn3.items())
                        # ---- FD002 draws ----
                        fr2 = sorted(u for u in lost[("FD002", "drop_s11")] if ("FD002", u) not in kn3)
                        n2 = min(left3, len(fr2))
                        kprev2 = sum(v for (d, u), v in kn3.items() if d == "FD002" and u in lost[("FD002", "drop_s11")])
                        cell2 = cell_for("FD002", fr2, kprev2, n2, spec["c2"], spec["g2"])
                        for S2, ps2 in subset_list("FD002", fr2, n2, spec["c2"], spec["g2"]):
                            for y2, py2 in outcome_iter("FD002", S2):
                                ww = w4 * pfb4 * pfb2 * ps2 * py2
                                if ww <= 1e-15: continue
                                s2f = s2f0 or any(u in E2 and y == 0 for u, y in y2.items())
                                f2 = kprev2 + sum(y2.values())
                                r2 = rej_prob(cell2, f2, spec.get("rand2", False))
                                stats["n2_hist"][n2] = stats["n2_hist"].get(n2, 0.0) + ww
                                stats["P_s20_2_settled"] += ww * s2f
                                stats["P_s20_4_settled"] += ww * s4f
                                stats["P_fd2_reject"] += ww * r2
                                if s2f and s4f:
                                    total += ww * r2 * r4
    return total, stats


if __name__ == "__main__":
    specs = json.loads(sys.argv[1]) if len(sys.argv) > 1 else []
    res = {}
    for spec in specs:
        tt = time.time()
        val, st = evaluate(spec)
        key = json.dumps(spec, sort_keys=True)
        res[key] = {"planning_P18": val, **st}
        print(key, round(val, 5), {k: round(v, 4) for k, v in st["n2_hist"].items()},
              "s2", round(st["P_s20_2_settled"], 4), "s4", round(st["P_s20_4_settled"], 4),
              f"[{time.time()-tt:.0f}s]", flush=True)
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], "w"), indent=1)
