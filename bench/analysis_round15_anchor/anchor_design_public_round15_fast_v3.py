#!/usr/bin/env python3
"""Round-15 PUBLIC-ONLY anchor-arrangement design calculation, vectorised (new file v3; fixes ok_s11 allocated as bool in v2, which turned probabilities into True/False; fixes a numpy bool inversion error in v1 which crashed before output; same model and definitions as
anchor_design_public_round15.py, which was too slow in pure Python and was stopped before output).
Reads only public/ files. Planning model Y ~ independent Bernoulli(public prob_full).
Per anchor choice (a2, a4) and size measure (Q5, Q4): planning P(all 18 scenarios correct definite), and per dataset
P(drop_s11 correct) and P(all 9 correct); also conditional on both anchors returning 0.
Structure: engines grouped by scenario-membership signature; 'exclusive' engines (only in drop_s11) enter only through
counts; 'special' engines enumerated exactly. Vectorised over all n-subsets of the drop_s11 frame."""
import itertools, json, sys, time, csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.r9_common import subset_probabilities

ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}
SIZES = {
    "Q5": {"FD002": (0.6, 3.15), "FD004": (0.75, 3.15)},
    "Q4": {"FD002": (0.8, 1.35), "FD004": (0.8, 2.30)},
}
ANCH_CANDS = {"FD002": [41, 43, 62, 99, 146, 158], "FD004": [67, 111, 121, 159, 224]}
V1_ANCH = {"FD002": 62, "FD004": 67}

scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
pf = {(r["dataset"], int(r["unit"])): float(r["prob_full"]) for r in csv.DictReader(open(ROOT / "public/alarm_diff_table.csv"))}
lost = {(s["dataset"], s["scenario_id"]): sorted(s["lost_alarm_units"]) for s in scen}


def size(kind, ds, p):
    c, g = SIZES[kind][ds]
    return min(p, c) ** g


def pb_tail_ge(probs, m):
    """P(count >= m) for Poisson-binomial; m<=0 -> 1; m > len -> 0."""
    if m <= 0:
        return 1.0
    if m > len(probs):
        return 0.0
    d = np.zeros(len(probs) + 1); d[0] = 1.0
    for p in probs:
        d[1:] = d[1:] * (1 - p) + d[:-1] * p
        d[0] = d[0] * (1 - p)
    return float(d[m:].sum())


def pb_pmf(probs):
    d = np.array([1.0])
    for p in probs:
        nd = np.zeros(len(d) + 1)
        nd[:-1] += d * (1 - p)
        nd[1:] += d * p
        d = nd
    return d


def cons(ds, k, known, sampled_units):
    L = lost[(ds, k)]
    kk = sum(known[u] for u in L if u in known) + sum(1 for u in L if u in sampled_units and u not in known and False)
    return None


def conservative(ds, k, vals_known):
    """vals_known: dict unit -> y for engines whose outcome is known (reviewed)."""
    L = lost[(ds, k)]
    kk = sum(vals_known[u] for u in L if u in vals_known)
    un = sum(1 for u in L if u not in vals_known)
    if kk > CAP[ds]:
        return "超限"
    if kk + un <= CAP[ds]:
        return "未超限"
    return "证据不足"


_TC = {}


def test_info(kind, ds, frame, n, k_prev):
    key = (kind, ds, tuple(frame), n, k_prev)
    if key in _TC:
        return _TC[key]
    w = [size(kind, ds, pf[(ds, u)]) for u in frame]
    pr = subset_probabilities(w, min(n, len(frame)))
    masks = np.array(list(pr), dtype=np.int64)
    probs = np.array([pr[int(m)] for m in masks])
    bits = ((masks[:, None] >> np.arange(len(frame))[None, :]) & 1).astype(np.int64)
    c = CAP[ds] - k_prev
    M = len(frame)
    nn = min(n, M)
    maxp = np.zeros(nn + 1)
    if c >= 0:
        for kk in range(0, min(c, M) + 1):
            for A in itertools.combinations(range(M), kk):
                f = bits[:, list(A)].sum(axis=1) if A else np.zeros(len(masks), dtype=np.int64)
                for thr in range(1, nn + 1):
                    v = probs[f >= thr].sum()
                    if v > maxp[thr]:
                        maxp[thr] = v
        maxp[0] = 1.0
    rej = np.array([f in [g for g in range(nn + 1) if maxp[g] <= ALPHA + 1e-12] for f in range(nn + 1)])
    _TC[key] = (probs, bits, rej, maxp)
    return _TC[key]


def evaluate(anchors, kind):
    out = {}
    rev = [anchors["FD002"], anchors["FD004"]]
    rev_units = sorted(set(rev))
    for ds in ["FD002", "FD004"]:
        keys = [k for k in lost if k[0] == ds]
        s11 = lost[(ds, "drop_s11")]
        allunits = sorted({u for k in keys for u in lost[k]})
        special = [u for u in allunits if any(u in lost[k] for k in keys if k != (ds, "drop_s11"))]
        excl = [u for u in s11 if u not in special]
        tot = {"P_s11": 0.0, "P_all": 0.0, "P_anchors0": 0.0, "P_all_anchors0": 0.0, "patterns": []}
        for pattern in itertools.product([0, 1], repeat=len(rev_units)):
            known = dict(zip(rev_units, pattern))
            p_pat = 1.0
            for d in ["FD002", "FD004"]:
                u = anchors[d]; q = pf[(d, u)]
                p_pat *= q if known[u] == 1 else 1 - q
            targets = []
            for d in ["FD002", "FD004"]:
                if conservative(d, "drop_s11", known) == "证据不足" and [x for x in lost[(d, "drop_s11")] if x not in known]:
                    targets.append(d)
            r = 10 - len(rev)
            alloc = {"FD002": 0, "FD004": 0}
            if len(targets) == 2:
                alloc["FD002"] = -(-r // 2); alloc["FD004"] = r - (-(-r // 2))
            elif len(targets) == 1:
                alloc[targets[0]] = r
            n = alloc[ds]
            frame = sorted(u for u in s11 if u not in known)
            k_prev = sum(known[u] for u in s11 if u in known)
            both0 = all(known[anchors[d]] == 0 for d in ["FD002", "FD004"])
            M = len(frame)
            if n > 0:
                probs, bits, rej, maxp = test_info(kind, ds, frame, n, k_prev)
            else:
                probs, bits, rej, maxp = np.array([1.0]), np.zeros((1, M), dtype=np.int64), np.zeros(1, dtype=bool), np.zeros(1)
            NS = len(probs)
            is_excl = np.array([u in excl for u in frame], dtype=bool)
            # exclusive counts
            # per subset: list of exclusive sampled / rest
            cntS_ex = (bits * is_excl[None, :]).sum(axis=1)
            cntR_ex = ((1 - bits) * is_excl[None, :]).sum(axis=1)
            # precompute pb pmfs by count of exclusive engines
            pmfS = {c: pb_pmf([0.0] * 0) for c in []}
            sp_unknown = [u for u in special if u not in known]
            sp_idx = {u: i for i, u in enumerate(frame)}
            p_s11 = 0.0; p_all = 0.0
            # cache pb pmfs
            cache_pmf = {}
            def pmf_ex(units):
                key = tuple(units)
                if key not in cache_pmf:
                    cache_pmf[key] = pb_pmf([pf[(ds, u)] for u in units])
                return cache_pmf[key]
            for sp_pat in itertools.product([0, 1], repeat=len(sp_unknown)):
                spk = dict(zip(sp_unknown, sp_pat))
                p_sp = 1.0
                for u, y in zip(sp_unknown, sp_pat):
                    q = pf[(ds, u)]; p_sp *= q if y == 1 else 1 - q
                yv = dict(known); yv.update(spk)
                # per subset arrays
                # f from special sampled
                f_sp = np.zeros(NS, dtype=np.int64)
                rest_sp = np.zeros(NS, dtype=np.int64)
                for u in special:
                    if u in frame:
                        inS = bits[:, sp_idx[u]] == 1
                        f_sp += inS * yv[u]
                        rest_sp += (~inS) * yv[u]
                # other scenarios correctness (independent of exclusive engines)
                others_ok = np.ones(NS, dtype=bool)
                for k in keys:
                    if k == (ds, "drop_s11"):
                        continue
                    L = lost[k]
                    kk = np.zeros(NS, dtype=np.int64); un = np.zeros(NS, dtype=np.int64); K = 0
                    for u in L:
                        K += yv[u]
                        knownflag = np.zeros(NS, dtype=bool)
                        if u in known:
                            knownflag[:] = True
                        elif u in frame:
                            knownflag = bits[:, sp_idx[u]] == 1
                        kk += knownflag * yv[u]
                        un += ~knownflag
                    over = kk > CAP[ds]
                    under = (~over) & (kk + un <= CAP[ds])
                    t_over = K > CAP[ds]
                    good = (over & t_over) | (under & np.logical_not(t_over))
                    others_ok &= good
                # drop_s11: loop over subsets grouped by (cntS_ex, cntR_ex)
                ok_s11 = np.zeros(NS, dtype=float)
                for si in range(NS):
                    Sx = [frame[i] for i in range(M) if bits[si, i] and is_excl[i]]
                    Rx = [frame[i] for i in range(M) if not bits[si, i] and is_excl[i]]
                    dS = pmf_ex(Sx); dR = pmf_ex(Rx)
                    acc = 0.0
                    for a, pa in enumerate(dS):
                        f = a + int(f_sp[si])
                        kk = k_prev + f
                        un = M - len([1 for i in range(M) if bits[si, i]])
                        if kk > CAP[ds]:
                            dd = "超限"
                        elif kk + un <= CAP[ds]:
                            dd = "未超限"
                        else:
                            dd = "超限" if (n > 0 and rej[f]) else "证据不足"
                        # truth: K = k_prev + f + failures in rest
                        # rest failures = b + rest_sp ; P(K > cap) = P(b >= cap + 1 - k_prev - f - rest_sp)
                        m = CAP[ds] + 1 - k_prev - f - int(rest_sp[si])
                        if m <= 0:
                            p_over = 1.0
                        elif m > len(dR) - 1:
                            p_over = 0.0
                        else:
                            p_over = float(dR[m:].sum())
                        if dd == "超限":
                            acc += pa * p_over
                        elif dd == "未超限":
                            acc += pa * (1 - p_over)
                    ok_s11[si] = acc  # probability
                w = p_pat * probs * p_sp
                p_s11 += float((w * ok_s11).sum())
                p_all += float((w * ok_s11 * others_ok).sum())
            tot["P_s11"] += p_s11; tot["P_all"] += p_all
            if both0:
                tot["P_anchors0"] += p_pat; tot["P_all_anchors0"] += p_all
            tot["patterns"].append({"anchor_outcomes": {d: known[anchors[d]] for d in ["FD002", "FD004"]}, "p": p_pat, "n": n,
                                    "frame_M": M, "k_prev": k_prev, "targets": targets,
                                    "rejection_region_f": [int(i) for i in np.where(rej)[0]] if n > 0 else [],
                                    "max_p_by_f": [float(x) for x in maxp]})
        tot["P_all_given_anchors0"] = tot["P_all_anchors0"] / tot["P_anchors0"] if tot["P_anchors0"] > 0 else None
        out[ds] = tot
    out["joint_P_all18"] = out["FD002"]["P_all"] * out["FD004"]["P_all"]
    g2, g4 = out["FD002"]["P_all_given_anchors0"], out["FD004"]["P_all_given_anchors0"]
    out["joint_P_all18_given_anchors0"] = g2 * g4 if g2 is not None and g4 is not None else None
    return out


if __name__ == "__main__":
    t0 = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    outp = Path(__file__).with_name("anchor_design_public_round15_fast_v3.json" if mode == "all" else "anchor_design_public_round15_fast_v3_check.json")
    assert not outp.exists()
    res = {"note": __doc__, "mode": mode, "results": {}}
    combos = [(V1_ANCH["FD002"], V1_ANCH["FD004"])] if mode == "check" else [(a, b) for a in ANCH_CANDS["FD002"] for b in ANCH_CANDS["FD004"]]
    for a2, a4 in combos:
        for kind in ["Q5", "Q4"]:
            r = evaluate({"FD002": a2, "FD004": a4}, kind)
            res["results"][f"{kind}|{a2}|{a4}"] = r
            print(kind, a2, a4, "FD002 s11 %.6f all %.6f | FD004 s11 %.6f all %.6f | joint %.6f | joint|anchors0 %.6f" % (
                r["FD002"]["P_s11"], r["FD002"]["P_all"], r["FD004"]["P_s11"], r["FD004"]["P_all"], r["joint_P_all18"],
                r["joint_P_all18_given_anchors0"] if r["joint_P_all18_given_anchors0"] is not None else float("nan")),
                round(time.time() - t0, 1), flush=True)
    outp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("wrote", outp)
