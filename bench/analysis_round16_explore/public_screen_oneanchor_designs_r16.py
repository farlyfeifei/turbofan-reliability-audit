#!/usr/bin/env python3
"""Round-16 PUBLIC-ONLY planning evaluation of one-anchor hybrid designs (keep FD002 anchor 62; FD004 anchor 67 not spent up front).
Planning model Y ~ Bernoulli(public prob_full), independent; FD002 anchor 62 Y=0.
FD004 draws come from the full drop_s11 frame (M=20, includes 67). FD004 drop_s20 settled iff some reviewed drop_s20 member
(67,121,159,224) has Y=0 (possibly the fallback anchor review of 67).
Budget: 1 (FD002 anchor) + FD004 draws + fallback + FD002 draws = 10.
Exact evaluation via subset dynamic programming over (reviewed set, failure count) with planning outcome probabilities.
Reads config/locked.json and public/ only. Output: public_screen_oneanchor_designs_r16.json."""
import json, time, itertools
import numpy as np
from pathlib import Path
from common16 import *

HERE = Path(__file__).resolve().parent
t0 = time.time()
P = public_structure()
lost = P["lost"]
cells_full = json.load(open(HERE / "public_screen_oneanchor_r16.json"))
fd2 = cells_full["FD002_V1frame"]
fd4c = cells_full["FD004_fullframe_cells"]

fr4 = sorted(lost[("FD004", "drop_s11")])
M4 = len(fr4)
pf4 = np.array([P["pf"][("FD004", u)] for u in fr4])
mem4 = set(fr4.index(u) for u in lost[("FD004", "drop_s20")] if u in fr4)
i67 = fr4.index(67)
fr2 = sorted(u for u in lost[("FD002", "drop_s11")] if u != 62)
pf2 = np.array([P["pf"][("FD002", u)] for u in fr2])


def pb_pmf(ps):
    d = np.zeros(len(ps) + 1); d[0] = 1.0
    for p in ps:
        d[1:] = d[1:] * (1 - p) + d[:-1] * p; d[0] *= (1 - p)
    return d


_pw = {}
def fd002_power(n, rand=False):
    if n <= 0:
        return 0.0
    n = min(n, 6)
    if n == 3:
        key = "n=3|g=1.35"
    elif n == 4:
        key = "n=4|g=1.35"
    elif n == 5:
        key = "n=5|g=0.5"
    else:
        key = "n=6|g=0.5"
    c = fd2[key]
    # for n=5,6 deterministic fmin=4; randomized allowed
    return c["plan_rand"] if rand else c["plan_det"]


def fd004_rule(n, g, rand):
    c = fd4c[f"n={n}|g={g}"]
    return c["fmin"], (c["phi"] if rand else 0.0)


def subset_reject_and_settle(mask, n, g, rand):
    """planning P(reject), and joint with settlement, for a fixed reviewed set."""
    idx = [i for i in range(M4) if (mask >> i) & 1]
    fmin, phi = fd004_rule(n, g, rand)
    mems = [i for i in idx if i in mem4]
    others = [i for i in idx if i not in mem4]
    dd = pb_pmf([pf4[i] for i in others])
    pr = 0.0; joint = 0.0; settled_p = 0.0
    for yc in itertools.product([0, 1], repeat=len(mems)):
        pm = 1.0
        for yy, i in zip(yc, mems):
            pm *= pf4[i] if yy == 1 else (1 - pf4[i])
        settled = any(yy == 0 for yy in yc)
        fm = sum(yc)
        r = 0.0
        for fo in range(len(others) + 1):
            f = fm + fo
            if fmin is not None and f >= fmin:
                r += dd[fo]
            elif fmin is not None and phi > 0 and f == fmin - 1:
                r += phi * dd[fo]
        pr += pm * r
        settled_p += pm * (1.0 if settled else 0.0)
        if settled:
            joint += pm * r
    return pr, settled_p, joint, mems


def enumerate_fd004_paths(g, nmax):
    """DP over ordered PPS: returns dict (m, mask, f, settled_flag) -> prob, but stopping depends on prefixes.
    Simpler: enumerate all ordered sequences of length nmax with probabilities (P(20,5)=1.86e6) vectorized,
    then for each sequence handle stopping by enumerating Y outcomes of its units (2^nmax)."""
    w = np.array([size_trunc(p, g) for p in pf4])
    perms = np.array(list(itertools.permutations(range(M4), nmax)), dtype=np.int64)
    p = np.ones(len(perms))
    drawn = np.zeros((len(perms), M4), dtype=bool)
    for j in range(nmax):
        rem_w = w[None, :] * (~drawn)
        tot = rem_w.sum(1)
        p *= w[perms[:, j]] / tot
        drawn[np.arange(len(perms)), perms[:, j]] = True
    return perms, p


def stop_rule(prefix, m):
    f = sum(prefix)
    if m == 2 and f == 0:
        return True
    if m == 3 and f == 3:
        return True
    if m == 3 and f <= 1:
        return True
    return False


def eval_design(g4, nmax, rand4, fallback, fd002_rand, fixed_n=None):
    """fallback: if True, when FD004 drop_s20 unsettled after FD004 draws and budget remains, review 67 (if not reviewed).
    fixed_n: if not None, FD004 always draws fixed_n (no early stop)."""
    perms, p = enumerate_fd004_paths(g4, nmax)
    yconfs = list(itertools.product([0, 1], repeat=nmax))
    yarr = np.array(yconfs)
    # probability of each yconf per sequence
    pfs = pf4[perms]  # (N, nmax)
    py = np.prod(np.where(yarr[None, :, :] == 1, pfs[:, None, :], 1 - pfs[:, None, :]), axis=2)  # (N, nY)
    total = 0.0
    stats = {"P_fd4_settled": 0.0, "P_fallback_used": 0.0}
    hist = {}
    # cache per (set, n)
    cache = {}
    N = len(perms)
    for s in range(N):
        seq = perms[s]
        for yi, yc in enumerate(yconfs):
            wgt = p[s] * py[s, yi]
            if wgt <= 0:
                continue
            used = nmax
            if fixed_n is None:
                for m in range(1, nmax + 1):
                    if stop_rule(list(yc[:m]), m):
                        used = m; break
            prefix = seq[:used]
            ys = yc[:used]
            mask = 0
            for i in prefix:
                mask |= 1 << int(i)
            f = sum(ys)
            settled = any((int(i) in mem4) and yy == 0 for i, yy in zip(prefix, ys))
            fmin, phi = fd004_rule(used, g4, rand4) if used >= 3 else (None, 0.0)
            if fmin is None:
                rej = 0.0
            elif f >= fmin:
                rej = 1.0
            elif phi > 0 and f == fmin - 1:
                rej = phi
            else:
                rej = 0.0
            budget_left = 9 - used
            fb_used = 0
            p_settle_after = 1.0 if settled else 0.0
            if not settled and fallback and budget_left >= 1:
                if i67 in [int(i) for i in prefix]:
                    # 67 reviewed and Y=1 (otherwise settled); cannot re-review; fallback impossible
                    pass
                else:
                    fb_used = 1
                    p_settle_after = 1 - pf4[i67]  # 67 turns out 0
            n2 = budget_left - fb_used
            key = str(n2)
            hist[key] = hist.get(key, 0.0) + wgt
            stats["P_fallback_used"] += wgt * fb_used
            if settled:
                stats["P_fd4_settled"] += wgt
            elif fb_used:
                stats["P_fd4_settled"] += wgt * (1 - pf4[i67])
            if rej <= 0:
                continue
            # settlement probability conditional on FD004 outcomes already realized: deterministic here except fallback
            if settled:
                ps = 1.0
            elif fb_used:
                ps = 1 - pf4[i67]
            else:
                ps = 0.0
            total += wgt * rej * ps * fd002_power(n2, fd002_rand)
    return total, {k: float(v) for k, v in sorted(hist.items())}, stats


res = {}
for nmax in [4, 5]:
    for g4 in [0.0, 0.5, 1.0, 2.3]:
        for rand4 in [False, True]:
            for fallback in [True, False]:
                for fd002_rand in [False, True]:
                    if not fallback and fd002_rand:
                        pass
                    val, hist, stats = eval_design(g4, nmax, rand4, fallback, fd002_rand)
                    k = f"nmax={nmax}|g4={g4}|rand4={rand4}|fallback={fallback}|fd002rand={fd002_rand}"
                    res[k] = {"planning_P18": val, "hist_n_FD002": hist, **stats}
                    print(k, round(val, 5), hist, {a: round(b, 4) for a, b in stats.items()}, round(time.time() - t0, 1), flush=True)
top = sorted(res.items(), key=lambda kv: -kv[1]["planning_P18"])[:10]
out = {"note": __doc__, "results": res, "top": top, "elapsed_sec": round(time.time() - t0, 1)}
json.dump(out, open(HERE / "public_screen_oneanchor_designs_r16.json", "w"), indent=1, ensure_ascii=False)
for k, v in top:
    print("TOP", k, v["planning_P18"])
print("WROTE", out["elapsed_sec"])
