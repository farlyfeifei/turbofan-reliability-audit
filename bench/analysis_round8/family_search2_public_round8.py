#!/usr/bin/env python3
"""Round-8 PUBLIC-ONLY design search, part 2 (no labels/ or frozen truth read).
Extends family_search_public_round8 with:
  (i) anchor choice: 'v1' anchor rule, or 'lowprob' = unrevealed drop_s20 lost engine with smallest public prob_full;
  (ii) targeted confirmation that is NOT stopped by the impossibility rule when ... (not used);
  (iii) stage-2 sampling restricted to the exclusive stratum (drop_s11 engines not in any other scenario of the
        same dataset), with the valid conservative test H0': K_excl <= cap - k_prev_in_drop_s11 (since K >= K_excl + k_prev).
Also reports planning P(correct = 18) conditional on both anchors returning 0 (planning model), for information.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family_search_public_round8 import repair, confirm, consd  # noqa
from fast_plan_public_round8 import *  # noqa
from plan_common_public_round8 import cons as cons_pub


def strata(ds):
    s11 = lost[(ds, "drop_s11")]
    ids = {s[1] for s in lost if s[0] == ds and s[1] != "drop_s11"}
    A = [u for u in s11 if any(u in lost[(ds, sid)] for sid in ids)]
    Bx = [u for u in s11 if u not in A]
    return A, Bx


_ec = {}


def ds_eval_excl(ds, known_t, n):
    """SRS of n from unrevealed EXCLUSIVE-stratum engines of drop_s11; test rejects if
    P(F >= f | K_excl = cap - k_known_in_s11) <= 0.05. Returns (E correct s11+s20, P both)."""
    key = (ds, known_t, n)
    if key in _ec:
        return _ec[key]
    kn = dict(known_t)
    s11 = lost[(ds, "drop_s11")]
    s20 = lost[(ds, "drop_s20")]
    s20s = set(s20)
    c = cap[ds]
    A, Bx = strata(ds)
    rem = [u for u in Bx if u not in kn]
    k_known = sum(kn[u] for u in s11 if u in kn)
    n = min(n, len(rem))
    M = len(rem)
    d11c = cons_pub(ds, "drop_s11", {(ds, u): y for u, y in kn.items()})
    rejf = np.array([n > 0 and tail_ge(M, c - k_known, n, f) <= ALPHA for f in range(n + 1)])
    subs = list(itertools.combinations(rem, n)) if n > 0 else [()]
    wS = 1.0 / len(subs)
    k20_known = sum(kn[u] for u in s20 if u in kn)
    u20_unknown = sum(1 for u in s20 if u not in kn)
    tot_sum = tot_both = 0.0
    for S in subs:
        # exclusive engines are not in drop_s20
        dS = pbv([pf[(ds, u)] for u in S])
        rest11 = pbv([pf[(ds, u)] for u in s11 if u not in kn and u not in S])
        rest20 = pbv([pf[(ds, u)] for u in s20 if u not in kn])
        pt20 = tail_gt(rest20, c - k20_known + 1)
        if k20_known > c:
            pc20 = pt20
        elif k20_known + u20_unknown <= c:
            pc20 = 1 - pt20
        else:
            pc20 = 0.0
        for f, pf_ in enumerate(dS):
            if pf_ == 0:
                continue
            k11 = k_known + f
            if d11c == "超限" or k11 > c:
                d_over, d_not = True, False
            elif d11c == "未超限":
                d_over, d_not = False, True
            else:
                d_over, d_not = bool(rejf[f]), False
            pt11 = tail_gt(rest11, c - k11 + 1)
            pc11 = pt11 if d_over else ((1 - pt11) if d_not else 0.0)
            w = wS * pf_
            tot_sum += w * (pc11 + pc20)
            tot_both += w * pc11 * pc20
    _ec[key] = (tot_sum, tot_both)
    return _ec[key]


def anchor_unit(ds, rule):
    if rule == "v1":
        return ANCH[ds]
    s20 = lost[(ds, "drop_s20")]
    return min(s20, key=lambda u: (pf[(ds, u)], u))


def evaluate(anchor_rule="v1", repair_m=(0, 0), confirm_plan=(), fixed_split=None, stage2="srs", conditional_anchor0=False):
    states = [(1.0, {"FD002": {}, "FD004": {}}, 0)]
    for ds in DSS:
        a = anchor_unit(ds, anchor_rule)
        nxt = []
        for p, K, used in states:
            for y in ((0,) if conditional_anchor0 else (0, 1)):
                K2 = {d: dict(v) for d, v in K.items()}; K2[ds][a] = y
                nxt.append((p * (1.0 if conditional_anchor0 else wy(ds, a, y)), K2, used + 1))
        states = nxt
    for ds, m in zip(DSS, repair_m):
        if m <= 0:
            continue
        nxt = []
        for p, K, used in states:
            for pr, k2, u2 in repair(ds, K[ds], min(m, B - used)):
                K3 = {d: dict(v) for d, v in K.items()}; K3[ds] = k2
                nxt.append((p * pr, K3, used + u2))
        states = nxt
    for ds, cmax in confirm_plan:
        nxt = []
        for p, K, used in states:
            for pc, k2, u2 in confirm(ds, K[ds], min(cmax, B - used)):
                K3 = {d: dict(v) for d, v in K.items()}; K3[ds] = k2
                nxt.append((p * pc, K3, used + u2))
        states = nxt
    p18 = exph = wtot = 0.0
    for p, K, used in states:
        rem = B - used
        undec = [ds for ds in DSS if consd(ds, "drop_s11", K[ds]) == "证据不足"]
        alloc = {}
        if fixed_split is None:
            if len(undec) == 2:
                alloc[undec[0]] = -(-rem // 2); alloc[undec[1]] = rem - alloc[undec[0]]
            elif len(undec) == 1:
                alloc[undec[0]] = rem
        else:
            if len(undec) == 2:
                q = min(fixed_split, rem)
                alloc = {"FD002": q, "FD004": rem - q}
            elif len(undec) == 1:
                alloc[undec[0]] = rem
        vals = {}
        for ds in DSS:
            kt = tuple(sorted(K[ds].items()))
            if ds in alloc and stage2 == "excl":
                vals[ds] = ds_eval_excl(ds, kt, alloc[ds])
            else:
                vals[ds] = ds_eval(ds, kt, alloc.get(ds, 0), "hyper" if ds in alloc else "none")
        p18 += p * vals["FD002"][1] * vals["FD004"][1]
        exph += p * (vals["FD002"][0] + vals["FD004"][0])
        wtot += p
    return p18 / wtot, exph / wtot


if __name__ == "__main__":
    res = {}
    for cond in (False, True):
        for ar in ("v1", "lowprob"):
            for st2 in ("srs", "excl"):
                for m2 in range(0, 4):
                    for m4 in range(0, 4):
                        variants = [("none", ())] + [(f"c{X}{c}", ((X, c),)) for X in DSS for c in range(1, 7)]
                        for vn, cp in variants:
                            for fs in [None] + list(range(0, 9)):
                                r = evaluate(ar, (m2, m4), cp, fs, st2, cond)
                                key = f"cond0={int(cond)}|anchor={ar}|stage2={st2}|m2={m2}|m4={m4}|confirm={vn}|split={'even' if fs is None else fs}"
                                res[key] = [float(r[0]), float(r[1])]
        print("done cond", cond, len(res), flush=True)
    for cond in (0, 1):
        sub = {k: v for k, v in res.items() if k.startswith(f"cond0={cond}")}
        print(f"=== conditional_anchor0={cond}: top 20 by planning P18")
        for k, v in sorted(sub.items(), key=lambda kv: -kv[1][0])[:20]:
            print(k, [round(x, 4) for x in v])
        for k in sub:
            if k.endswith("m2=0|m4=0|confirm=none|split=even"):
                print("  ref", k, [round(x, 4) for x in sub[k]])
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
