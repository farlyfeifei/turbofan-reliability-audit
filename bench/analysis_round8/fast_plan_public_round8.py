"""Round-8 PUBLIC-ONLY fast planning evaluator (numpy). Same planning model as design_power_public_round8.py:
Y ~ independent Bernoulli(prob_full); planning truth = K_s > cap. Reads only public/ files."""
import itertools, sys
from math import comb
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_common_public_round8 import *  # noqa

DSS = ["FD002", "FD004"]


def pbv(ps):
    d = np.array([1.0])
    for p in ps:
        nd = np.zeros(len(d) + 1)
        nd[:-1] += d * (1 - p)
        nd[1:] += d * p
        d = nd
    return d


def tail_gt(dist, m):
    """P(X >= m)"""
    if m <= 0:
        return 1.0
    return float(dist[m:].sum()) if m < len(dist) else 0.0


_cache = {}


def ds_eval(ds, known_t, n, rule="hyper", extra=()):
    """known_t: tuple of (unit, y) for revealed engines of dataset ds.
    n: SRS size from unrevealed lost engines of drop_s11 (rule 'hyper': exact hypergeometric test alpha=0.05
       may turn 证据不足 into 超限; rule 'none': conservative only).
    extra: tuple of units that are ALSO counted in the conservative counts although not in drop_s11 (never for s11).
    Returns (E[correct drop_s11 + correct drop_s20], P(both correct))."""
    key = (ds, known_t, n, rule)
    if key in _cache:
        return _cache[key]
    kn = dict(known_t)
    s11 = lost[(ds, "drop_s11")]
    s20 = lost[(ds, "drop_s20")]
    s20s = set(s20)
    c = cap[ds]
    rem = [u for u in s11 if u not in kn]
    k_prev = sum(kn[u] for u in s11 if u in kn)
    n = min(n, len(rem))
    M = len(rem)
    d11c = cons(ds, "drop_s11", {(ds, u): y for u, y in kn.items()})
    if n > 0 and rule == "hyper":
        rejf = np.array([tail_ge(M, c - k_prev, n, f) <= ALPHA for f in range(n + 1)])
    else:
        rejf = np.zeros(max(n, 0) + 1, dtype=bool)
    subs = list(itertools.combinations(rem, n)) if n > 0 else [()]
    wS = 1.0 / len(subs)
    idx = {u: i for i, u in enumerate(rem)}
    tot_sum = 0.0
    tot_both = 0.0
    k20_known = sum(kn[u] for u in s20 if u in kn)
    u20_unknown = sum(1 for u in s20 if u not in kn)
    for S in subs:
        Sh = [u for u in S if u in s20s]
        Se = [u for u in S if u not in s20s]
        dE = pbv([pf[(ds, u)] for u in Se])
        rest11 = pbv([pf[(ds, u)] for u in rem if u not in S])
        for yh in itertools.product((0, 1), repeat=len(Sh)):
            wh = 1.0
            for u, y in zip(Sh, yh):
                wh *= wy(ds, u, y)
            fsh = sum(yh)
            k20 = k20_known + fsh
            u20 = u20_unknown - len(Sh)
            rest20 = pbv([pf[(ds, u)] for u in s20 if u not in kn and u not in Sh])
            pt20 = tail_gt(rest20, c - k20 + 1)
            if k20 > c:
                pc20 = pt20
            elif k20 + u20 <= c:
                pc20 = 1 - pt20
            else:
                pc20 = 0.0
            fe = np.arange(len(dE))
            f = fsh + fe
            k11 = k_prev + f
            over = k11 > c
            if d11c == "超限":
                dec_over = np.ones_like(over)
                dec_not = np.zeros_like(over)
            elif d11c == "未超限":
                dec_over = np.zeros_like(over)
                dec_not = np.ones_like(over)
            else:
                dec_over = over | rejf[f]
                dec_not = np.zeros_like(over)
            # planning truth drop_s11: K = k11 + rest > c <=> rest >= c - k11 + 1
            pt11 = np.array([tail_gt(rest11, c - int(k) + 1) for k in k11])
            pc11 = np.where(dec_over, pt11, np.where(dec_not, 1 - pt11, 0.0))
            w = wS * wh * dE
            tot_sum += float((w * (pc11 + pc20)).sum())
            tot_both += float((w * pc11 * pc20).sum())
    _cache[key] = (tot_sum, tot_both)
    return _cache[key]
