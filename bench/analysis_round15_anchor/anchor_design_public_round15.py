#!/usr/bin/env python3
"""Round-15 PUBLIC-ONLY anchor-arrangement design calculation (new directory, new file; replaces the slow pure-Python
v1 kept as anchor_design_public_round15_slow_v1.py, which was stopped before producing output).
Reads only public/scenarios_public.json and public/alarm_diff_table.csv (public prob_full). No labels, no frozen truth.

The anchor phase of V1/Q1-Q5 reviews, per dataset, the drop_s20 lost-alarm engine serving most scenarios
(FD002 62, FD004 67). Here every deterministic choice of the two anchors (any lost-alarm engine of the dataset's drop_s20)
is evaluated under the public planning model Y ~ independent Bernoulli(public prob_full), keeping the rest of Q4 / Q5:
  anchors -> remaining budget split equally between still conservative-undecided drop_s11 (FD002 gets ceil(r/2))
  -> sequential PPS without replacement on the drop_s11 engines not yet reviewed -> conservative decisions for all
  scenarios, and the exact design-based PPS test (alpha = 0.05, same size measure, k_prev = revealed failures in drop_s11)
  may turn 证据不足 into 超限 for drop_s11.
Metrics per dataset: planning P(drop_s11 correct definite), P(all 9 scenarios of the dataset correct definite);
joint P(all 18) = product over datasets. Also the same quantities conditional on both anchors returning 0.
Exact under the independent planning model: engines are grouped by their scenario-membership signature; 'exclusive'
engines (only in drop_s11) enter only through counts (Poisson-binomial); 'special' engines (in other scenarios too, or
outside drop_s11) are enumerated exactly. Size measures: Q5 and Q4 truncated scales (see SIZES).
"""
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


def pb_dist(probs):
    d = np.array([1.0])
    for p in probs:
        nd = np.zeros(len(d) + 1)
        nd[:-1] += d * (1 - p)
        nd[1:] += d * p
        d = nd
    return d


def reviewed(anchors):
    return [anchors["FD002"], anchors["FD004"]]


def conservative(ds, k, known_all, sampled):
    """known_all: dict unit->y of reviewed engines; sampled: dict unit->y of sampled engines (same dataset engines)."""
    L = lost[(ds, k)]
    kk = 0; un = 0
    for u in L:
        if u in known_all:
            kk += known_all[u]
        elif u in sampled:
            kk += sampled[u]
        else:
            un += 1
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
    pr = subset_probabilities(w, n)
    masks = np.array(list(pr), dtype=np.int64)
    probs = np.array([pr[int(m)] for m in masks])
    bits = ((masks[:, None] >> np.arange(len(frame))[None, :]) & 1).astype(np.int64)
    c = CAP[ds] - k_prev
    M = len(frame)
    maxp = np.zeros(n + 1)
    if c >= 0:
        for kk in range(0, min(c, M) + 1):
            for A in itertools.combinations(range(M), kk):
                f = bits[:, list(A)].sum(axis=1) if A else np.zeros(len(masks), dtype=np.int64)
                for thr in range(n + 1):
                    v = probs[f >= thr].sum()
                    if v > maxp[thr]:
                        maxp[thr] = v
    else:
        maxp[:] = 0.0
    rej = set(f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12)
    _TC[key] = (masks, probs, bits, rej, maxp)
    return _TC[key]


def evaluate(anchors, kind):
    """Returns per-dataset planning metrics."""
    out = {}
    rev = reviewed(anchors)
    rev_units = sorted(set(rev))
    for ds in ["FD002", "FD004"]:
        keys = [k for k in lost if k[0] == ds]
        s11 = lost[(ds, "drop_s11")]
        allunits = sorted({u for k in keys for u in lost[k]})
        special = [u for u in allunits if any(u in lost[k] for k in keys if k != (ds, "drop_s11"))]
        excl = [u for u in s11 if u not in special]
        tot = {"P_s11": 0.0, "P_all": 0.0, "P_anchor0": 0.0, "P_all_anchor0": 0.0, "patterns": []}
        for pattern in itertools.product([0, 1], repeat=len(rev_units)):
            known = dict(zip(rev_units, pattern))
            p_pat = 1.0
            for d in ["FD002", "FD004"]:
                u = anchors[d]; q = pf[(d, u)]
                p_pat *= q if known[u] == 1 else 1 - q
            # allocation over both datasets
            targets = []
            for d in ["FD002", "FD004"]:
                kd = {u: known[u] for u in rev_units}
                if conservative(d, "drop_s11", kd, {}) == "证据不足" and [x for x in lost[(d, "drop_s11")] if x not in kd]:
                    targets.append(d)
            r = 10 - len(rev)
            alloc = {"FD002": 0, "FD004": 0}
            if len(targets) == 2:
                alloc["FD002"] = -(-r // 2); alloc["FD004"] = r - (-(-r // 2))
            elif len(targets) == 1:
                alloc[targets[0]] = r
            n = alloc[ds]
            kd = {u: known[u] for u in rev_units}
            frame = sorted(u for u in s11 if u not in kd)
            k_prev = sum(kd[u] for u in s11 if u in kd)
            both0 = all(known[anchors[d]] == 0 for d in ["FD002", "FD004"])
            p_s11 = 0.0; p_all = 0.0
            info = {"anchor_outcomes": {f"{d}": known[anchors[d]] for d in ["FD002", "FD004"]}, "p": p_pat, "n": n,
                    "frame_M": len(frame), "k_prev": k_prev}
            if n > 0:
                masks, probs, bits, rej, maxp = test_info(kind, ds, frame, n, k_prev)
                info["rejection_region_f"] = sorted(rej)
                info["max_p_by_f"] = [float(x) for x in maxp]
            else:
                masks, probs, bits, rej = np.array([0]), np.array([1.0]), np.zeros((1, len(frame)), dtype=np.int64), set()
            sp_unknown = [u for u in special if u not in kd]
            for si in range(len(masks)):
                S = [frame[i] for i in range(len(frame)) if bits[si, i]]
                R = [u for u in frame if u not in S]
                # exclusive counts
                dS = pb_dist([pf[(ds, u)] for u in S if u in excl])
                dR = pb_dist([pf[(ds, u)] for u in R if u in excl])
                spS = [u for u in S if u in special]
                for sp_pat in itertools.product([0, 1], repeat=len(sp_unknown)):
                    spk = dict(zip(sp_unknown, sp_pat))
                    p_sp = 1.0
                    for u, y in zip(sp_unknown, sp_pat):
                        q = pf[(ds, u)]; p_sp *= q if y == 1 else 1 - q
                    f_spS = sum(spk[u] for u in spS)
                    for a, pa in enumerate(dS):
                        f = a + f_spS
                        for b, pb in enumerate(dR):
                            # outcomes of special engines: known value
                            def yval(u):
                                if u in kd: return kd[u]
                                return spk[u]
                            ok_all = True; ok_s11 = False
                            for k in keys:
                                L = lost[k]
                                if k == (ds, "drop_s11"):
                                    sampled = {u: None for u in S}
                                    kk = k_prev + f
                                    un = len(R)
                                    cons = "超限" if kk > CAP[ds] else ("未超限" if kk + un <= CAP[ds] else "证据不足")
                                    dd = cons
                                    if cons == "证据不足" and n > 0 and f in rej:
                                        dd = "超限"
                                    K_true = k_prev + f + b + sum(yval(u) for u in R if u in special)
                                    t = "超限" if K_true > CAP[ds] else "未超限"
                                else:
                                    kk = sum(yval(u) for u in L if u in kd or u in S)
                                    un = sum(1 for u in L if not (u in kd or u in S))
                                    cons = "超限" if kk > CAP[ds] else ("未超限" if kk + un <= CAP[ds] else "证据不足")
                                    dd = cons
                                    K_true = sum(yval(u) for u in L)
                                    t = "超限" if K_true > CAP[ds] else "未超限"
                                good = dd in ("超限", "未超限") and dd == t
                                if k == (ds, "drop_s11"):
                                    ok_s11 = good
                                if not good:
                                    ok_all = False
                            w = p_pat * probs[si] * p_sp * pa * pb
                            if ok_s11:
                                p_s11 += w
                            if ok_all:
                                p_all += w
            info["P_s11_pattern"] = p_s11; info["P_all_pattern"] = p_all
            tot["P_s11"] += p_s11; tot["P_all"] += p_all
            if both0:
                tot["P_anchor0"] += p_pat; tot["P_all_anchor0"] += p_all
            tot["patterns"].append(info)
        tot["P_all_given_anchor0"] = tot["P_all_anchor0"] / tot["P_anchor0"] if tot["P_anchor0"] > 0 else None
        out[ds] = tot
    out["joint_P_all18"] = out["FD002"]["P_all"] * out["FD004"]["P_all"]
    out["joint_P_all18_given_anchors0"] = out["FD002"]["P_all_given_anchor0"] * out["FD004"]["P_all_given_anchor0"]
    return out


if __name__ == "__main__":
    t0 = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    outp = Path(__file__).with_name("anchor_design_public_round15.json" if mode == "all" else "anchor_design_public_round15_check.json")
    assert not outp.exists()
    res = {"note": __doc__, "mode": mode, "results": {}}
    combos = [(V1_ANCH["FD002"], V1_ANCH["FD004"])] if mode == "check" else [(a, b) for a in ANCH_CANDS["FD002"] for b in ANCH_CANDS["FD004"]]
    for a2, a4 in combos:
        for kind in ["Q5", "Q4"]:
            r = evaluate({"FD002": a2, "FD004": a4}, kind)
            res["results"][f"{kind}|{a2}|{a4}"] = r
            print(kind, a2, a4, "FD002 s11 %.6f all %.6f | FD004 s11 %.6f all %.6f | joint %.6f | joint|anchors0 %.6f" % (
                r["FD002"]["P_s11"], r["FD002"]["P_all"], r["FD004"]["P_s11"], r["FD004"]["P_all"], r["joint_P_all18"], r["joint_P_all18_given_anchors0"]),
                round(time.time() - t0, 1), flush=True)
    outp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("wrote", outp)
