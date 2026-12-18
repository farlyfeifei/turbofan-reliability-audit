#!/usr/bin/env python3
"""Round-14A PUBLIC-ONLY design (no labels/frozen). Extends size families with dprob/prob_missing,
asymmetric allocations, and shared/exclusive stratified PPS.

Selection rule (fixed before any r14a agent exists):
  Maximize plan_joint = plan_P_correct(FD002)*plan_P_correct(FD004) under Y~indep Bern(public prob_full),
  conditional on V1 anchors returning 0. Among candidates within 1e-12 of the max, prefer
  (4,4) allocation, then family order: trunc_p, trunc_dprob, power_dprob, blend, strat_excl_pps, Q4ref.
Write top designs into design_public_round14a.json for preregistration.
"""
from __future__ import annotations

import json, math, sys, time, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis_round9"))
sys.path.insert(0, "/workspace/turbofan-audit-r13")

import pandas as pd
from pps_enum_public_round9 import pf, frame_after_anchor
import fast_eval_round13 as FE
from agents.r9_common import subset_probabilities
from agents.audit_common import BoundState
from agents.r7_common import strata_of
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios

ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}
Q4 = {"FD002": (0.8, 1.35), "FD004": (0.8, 2.30)}

# public feature table for drop_s11
_cfg = load_locked_config()
_adf = load_public_alarm_diff(_cfg)
FEATS = {}
for r in _adf.itertuples():
    if r.scenario_id != "drop_s11":
        continue
    FEATS[(str(r.dataset), int(r.unit))] = {
        "prob_full": float(r.prob_full),
        "prob_missing": float(r.prob_missing),
        "dprob": float(r.prob_full) - float(r.prob_missing),
    }


def feats(ds, u):
    return FEATS[(ds, u)]


def evaluate_custom_frame(ds, fr, n, w, k_prev=0):
    M = len(fr)
    n = min(n, M)
    c = CAP[ds] - k_prev
    pr = subset_probabilities([max(1e-15, float(x)) for x in w], n)
    masks = np.array(list(pr), dtype=np.uint32)
    probs = np.ascontiguousarray([pr[int(m)] for m in masks], dtype=np.float64)
    S = len(masks)
    h0 = np.array(
        [sum(1 << i for i in s) for k in range(0, max(c, -1) + 1) for s in itertools.combinations(range(M), k)],
        dtype=np.uint32,
    )
    mp = np.zeros(n + 1)
    FE.lib.maxp(S, len(h0), masks.ctypes.data, probs.ctypes.data, h0.ctypes.data, n, mp.ctypes.data)
    maxp = {f: float(min(1.0, mp[f])) for f in range(n + 1)}
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    bits = np.ascontiguousarray(((masks[:, None].astype(np.int64) >> np.arange(M)[None, :]) & 1).astype(np.uint8))
    pfr = np.ascontiguousarray([pf[(ds, u)] for u in fr], dtype=np.float64)
    Din = np.zeros((S, n + 1))
    FE.lib.pb_hist(S, M, bits.ctypes.data, pfr.ctypes.data, n, 0, Din.ctypes.data)
    R = M - n
    Drest = np.zeros((S, R + 1))
    FE.lib.pb_hist(S, M, bits.ctypes.data, pfr.ctypes.data, R, 1, Drest.ctypes.data)
    coef = np.zeros((S, n + 1))
    for f in range(n + 1):
        k11 = k_prev + f
        if k11 > CAP[ds] or f in rej:
            m = CAP[ds] - k11 + 1
            if m <= 0:
                coef[:, f] = 1.0
            elif m <= R:
                coef[:, f] = Drest[:, m:].sum(axis=1)
    p_correct = float((probs * (Din * coef).sum(axis=1)).sum())
    return {"plan_P_correct": p_correct, "rejection_region_f": rej, "max_p_by_f": {str(k): v for k, v in maxp.items()}}


def eval_ds(ds, n, w):
    fr = list(frame_after_anchor(ds))
    return evaluate_custom_frame(ds, fr, n, w, 0)


def w_trunc_p(ds, fr, c, g):
    return [min(feats(ds, u)["prob_full"], c) ** g for u in fr]


def w_trunc_d(ds, fr, c, g):
    return [max(1e-15, min(max(0.0, feats(ds, u)["dprob"]), c) ** g) for u in fr]


def w_power_d(ds, fr, g):
    return [max(1e-15, max(0.0, feats(ds, u)["dprob"]) ** g) for u in fr]


def w_blend(ds, fr, a, c, g):
    # w = min(a*p + (1-a)*dprob, c)**g
    out = []
    for u in fr:
        f = feats(ds, u)
        x = a * f["prob_full"] + (1 - a) * max(0.0, f["dprob"])
        out.append(min(x, c) ** g)
    return out


def w_logistic_d(ds, fr, a, b):
    out = []
    for u in fr:
        d = feats(ds, u)["dprob"]
        out.append(1.0 / (1.0 + math.exp(-a * (d - b))))
    return out


def shared_exclusive_frames(ds):
    hyp = _cfg["budget_and_limit_HYPOTHESIS"]
    ai = {
        "bench_id": _cfg["bench_id"],
        "reconstruction_disclaimer": _cfg["reconstruction_disclaimer"],
        "threshold": _cfg["model"]["threshold"],
        "fill_rule": _cfg["model"]["fill_rule"],
        "datasets": _cfg["datasets"],
        "scenarios_ids": _cfg["scenarios"],
        "N": _cfg["N"],
        "B_total_reveals": hyp["B_total_reveals"],
        "L_rate": hyp["L_rate"],
        "hypothesis_warning": hyp["warning"],
        "random_seed": _cfg["random_seed"],
        "scenarios": load_public_scenarios(_cfg),
        "alarm_diff": _adf,
    }
    st = BoundState(ai)
    A, B = strata_of(st, ds)
    # after V1 anchor removed from frame_after_anchor
    fr = set(frame_after_anchor(ds))
    A = [u for u in A if u in fr]
    B = [u for u in B if u in fr]
    return A, B


def eval_strat_excl_pps(ds, nB, nA, c, g):
    """PPS on exclusive stratum (nB) + SRS/PPS on shared (nA); exact test on combined f with
    worst-case H0 over compositions — use full-frame PPS-equivalent by concatenating independent designs
    and testing T=fB+fA with max over H0 failure sets (valid).
    Simpler VALID approach matching r8 spirit but with PPS on exclusive only + exact PPS test on exclusive
    subpopulation (conservative lower bound).
    """
    A, B = shared_exclusive_frames(ds)
    if len(B) < nB or nB <= 0:
        return {"plan_P_correct": 0.0, "note": "B_small", "M_B": len(B), "M_A": len(A)}
    # exclusive-only PPS with n=nB+nA budget all on B if nA==0
    n = nB + nA
    # put all budget on exclusive if nA==0; else split: PPS nB on B and PPS nA on A with trunc weights
    if nA == 0:
        w = w_trunc_p(ds, B, c, g)
        return {**evaluate_custom_frame(ds, B, nB, w, 0), "M_B": len(B), "M_A": len(A), "mode": "excl_only"}
    # Both strata: implement combined exact count test via custom enumeration (small n)
    # Use evaluate on exclusive only with nB as conservative primary (ignore A for test validity lower bound)
    # AND optionally add A as extra reveals without using them in test — wastes budget.
    # Better: full stratified exact PPS count test.
    return eval_strat_two_pps(ds, A, B, nA, nB, c, g)


def eval_strat_two_pps(ds, A, B, nA, nB, c, g):
    """Independent sequential PPS in A and B; T=fA+fB; p=max_{|AH|+|BH|<=cap} P(T*>=Tobs)."""
    if nA > len(A) or nB > len(B) or (nA + nB) == 0:
        return {"plan_P_correct": 0.0, "note": "bad_alloc"}
    wA = w_trunc_p(ds, A, c, g) if nA else []
    wB = w_trunc_p(ds, B, c, g) if nB else []
    units = A + B
    M = len(units)
    index = {u: i for i, u in enumerate(units)}

    def subs(units_, w_, n_):
        if n_ == 0:
            return [(0, 1.0)]  # mask,prob relative to units_ local — use global masks
        pr = subset_probabilities([max(1e-15, x) for x in w_], n_)
        out = []
        for m, p in pr.items():
            gm = 0
            for i in range(len(units_)):
                if (m >> i) & 1:
                    gm |= 1 << index[units_[i]]
            out.append((gm, p))
        return out

    subA = subs(A, wA, nA)
    subB = subs(B, wB, nB)
    samples = []
    for mA, pA in subA:
        for mB, pB in subB:
            samples.append((mA | mB, pA * pB))
    # H0 sets on combined
    cap = CAP[ds]
    h0 = []
    for k in range(0, cap + 1):
        for comb in itertools.combinations(range(M), k):
            m = 0
            for i in comb:
                m |= 1 << i
            h0.append(m)
    n = nA + nB
    maxp = {t: 0.0 for t in range(n + 1)}
    for am in h0:
        dist = {}
        for sm, p in samples:
            t = bin(sm & am).count("1")
            dist[t] = dist.get(t, 0.0) + p
        surv = 0.0
        for t in range(n, -1, -1):
            surv += dist.get(t, 0.0)
            if surv > maxp[t]:
                maxp[t] = surv
    rej = [t for t in range(n + 1) if maxp[t] <= ALPHA + 1e-12]
    # planning
    pfr = [pf[(ds, u)] for u in units]
    p_correct = 0.0
    for sm, pdes in samples:
        chosen = [i for i in range(M) if (sm >> i) & 1]
        rest = [i for i in range(M) if not ((sm >> i) & 1)]
        nn = len(chosen)
        for bits in range(1 << nn):
            wt = pdes
            f = 0
            for j, i in enumerate(chosen):
                y = (bits >> j) & 1
                wt *= pfr[i] if y else 1 - pfr[i]
                f += y
            drest = np.array([1.0])
            for i in rest:
                p = pfr[i]
                nd = np.zeros(len(drest) + 1)
                nd[:-1] += drest * (1 - p)
                nd[1:] += drest * p
                drest = nd
            thr = cap - f + 1
            pt = 1.0 if thr <= 0 else (0.0 if thr >= len(drest) else float(drest[thr:].sum()))
            if f > cap or f in rej:
                p_correct += wt * pt
    return {
        "plan_P_correct": float(p_correct),
        "rejection_region_f": rej,
        "max_p_by_f": {str(k): float(v) for k, v in maxp.items()},
        "M_A": len(A),
        "M_B": len(B),
        "nA": nA,
        "nB": nB,
        "mode": "strat_AB_pps",
    }


def main():
    t0 = time.time()
    out = {
        "note": "public-only 14a; Bern(prob_full) planning; V1 anchors=0 conditioned",
        "alpha": ALPHA,
        "cap": CAP,
    }
    rows = []

    # Q4 reference
    q4 = {}
    for ds in ("FD002", "FD004"):
        fr = list(frame_after_anchor(ds))
        c, g = Q4[ds]
        q4[ds] = eval_ds(ds, 4, w_trunc_p(ds, fr, c, g))
    out["Q4_4_4"] = {"per": q4, "plan_joint": q4["FD002"]["plan_P_correct"] * q4["FD004"]["plan_P_correct"]}
    print("Q4 joint", out["Q4_4_4"]["plan_joint"], flush=True)

    # Grid over families at n in 3,4,5
    families = []
    for c in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        for g in [round(0.25 * i, 2) for i in range(0, 17)]:  # 0..4
            families.append(("trunc_p", {"c": c, "gamma": g}, lambda ds, fr, c=c, g=g: w_trunc_p(ds, fr, c, g)))
    for c in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        for g in [round(0.25 * i, 2) for i in range(0, 17)]:
            families.append(("trunc_dprob", {"c": c, "gamma": g}, lambda ds, fr, c=c, g=g: w_trunc_d(ds, fr, c, g)))
    for g in [round(0.25 * i, 2) for i in range(0, 17)]:
        families.append(("power_dprob", {"gamma": g}, lambda ds, fr, g=g: w_power_d(ds, fr, g)))
    for a in (0.25, 0.5, 0.75):
        for c in (0.7, 0.8, 1.0):
            for g in (0.5, 1.0, 1.5, 2.0, 3.0):
                families.append(("blend", {"a": a, "c": c, "gamma": g}, lambda ds, fr, a=a, c=c, g=g: w_blend(ds, fr, a, c, g)))
    for a in (10, 20):
        for b in (0.4, 0.5, 0.6, 0.7):
            families.append(("logistic_dprob", {"a": a, "b": b}, lambda ds, fr, a=a, b=b: w_logistic_d(ds, fr, a, b)))

    best_plain = {}  # (ds,n) -> best row
    # To save time, evaluate a subset first: all families at n=4, and best-per-family at n=3,5
    for ds in ("FD002", "FD004"):
        for n in (3, 4, 5):
            best = None
            fr = list(frame_after_anchor(ds))
            for fam, par, wfn in families:
                # skip huge grid at n!=4 for blend/logistic already limited
                if n != 4 and fam in ("blend", "logistic_dprob") and par.get("gamma", 1) not in (1.0, 2.0, None):
                    if fam == "blend" and par["gamma"] not in (1.0, 2.0):
                        continue
                w = wfn(ds, fr)
                r = eval_ds(ds, n, w)
                row = {"ds": ds, "n": n, "family": fam, "params": par, **r}
                rows.append({k: row[k] for k in ("ds", "n", "family", "params", "plan_P_correct", "rejection_region_f")})
                if best is None or r["plan_P_correct"] > best["plan_P_correct"]:
                    best = row
            best_plain[(ds, n)] = best
            print("best_plain", ds, n, best["family"], best["params"], round(best["plan_P_correct"], 6), best["rejection_region_f"], flush=True)

    # Asymmetric joints with best_plain
    asym = {}
    for n2, n4 in [(3, 5), (4, 4), (5, 3)]:
        b2, b4 = best_plain[("FD002", n2)], best_plain[("FD004", n4)]
        j = b2["plan_P_correct"] * b4["plan_P_correct"]
        asym[f"({n2},{n4})"] = {
            "FD002": {k: b2[k] for k in ("family", "params", "plan_P_correct", "rejection_region_f", "n")},
            "FD004": {k: b4[k] for k in ("family", "params", "plan_P_correct", "rejection_region_f", "n")},
            "plan_joint": j,
        }
        print("asym", n2, n4, round(j, 6), flush=True)
    out["best_plain"] = {f"{ds}|n={n}": {k: v[k] for k in ("family", "params", "plan_P_correct", "rejection_region_f")} for (ds, n), v in best_plain.items()}
    out["asymmetric"] = asym

    # Stratified exclusive/shared
    strat = {}
    for ds in ("FD002", "FD004"):
        A, B = shared_exclusive_frames(ds)
        print(ds, "strata A", len(A), "B", len(B), flush=True)
        best = None
        for n in (4, 5):
            for nA in range(0, min(n, len(A)) + 1):
                nB = n - nA
                if nB > len(B) or nB < 0:
                    continue
                for c, g in [(0.8, 1.35), (0.8, 2.0), (0.6, 2.0), (0.8, 1.0), (1.0, 1.0)]:
                    r = eval_strat_excl_pps(ds, nB, nA, c, g)
                    row = {"ds": ds, "n": n, "nA": nA, "nB": nB, "c": c, "gamma": g, **r}
                    if best is None or r.get("plan_P_correct", 0) > best.get("plan_P_correct", 0):
                        best = row
        strat[ds] = {k: best[k] for k in best if k not in ("max_p_by_f",)}
        print("strat_best", ds, strat[ds], flush=True)
    out["strat_best"] = strat
    # strat joint at each ds's chosen n (force n=4)
    strat44 = {}
    for ds in ("FD002", "FD004"):
        A, B = shared_exclusive_frames(ds)
        best = None
        for nA in range(0, min(4, len(A)) + 1):
            nB = 4 - nA
            if nB > len(B):
                continue
            for c, g in [(0.8, 1.0), (0.8, 1.35), (0.8, 2.3), (0.6, 2.0), (1.0, 0.5), (0.7, 1.5)]:
                r = eval_strat_excl_pps(ds, nB, nA, c, g)
                if best is None or r.get("plan_P_correct", 0) > best.get("plan_P_correct", 0):
                    best = {"nA": nA, "nB": nB, "c": c, "gamma": g, **r}
        strat44[ds] = best
        print("strat44", ds, best["plan_P_correct"], best, flush=True)
    out["strat_4_4"] = {
        "per": {ds: {k: strat44[ds][k] for k in ("nA", "nB", "c", "gamma", "plan_P_correct", "rejection_region_f", "mode")} for ds in strat44},
        "plan_joint": strat44["FD002"]["plan_P_correct"] * strat44["FD004"]["plan_P_correct"],
    }

    # Rank candidates for selection
    cands = []
    cands.append(("Q4_4_4", out["Q4_4_4"]["plan_joint"], {"type": "Q4"}))
    for k, v in asym.items():
        cands.append((f"plain_asym_{k}", v["plan_joint"], v))
    cands.append(("strat_4_4", out["strat_4_4"]["plan_joint"], out["strat_4_4"]))
    cands.sort(key=lambda x: -x[1])
    out["ranked"] = [{"name": n, "plan_joint": j} for n, j, _ in cands]
    # pick up to 3 non-Q4 if better or interesting; always include best overall if not Q4
    picked = []
    for n, j, det in cands:
        if n == "Q4_4_4":
            continue
        picked.append({"name": n, "plan_joint": j, "detail": det})
        if len(picked) >= 3:
            break
    out["selected_for_prereg"] = picked
    out["elapsed_sec"] = time.time() - t0
    # store compact rows top per family at n=4
    outp = HERE / "design_public_round14a.json"
    assert not outp.exists()
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print("WROTE", outp)
    print("RANKED", json.dumps(out["ranked"], indent=2))
    print("SELECTED", json.dumps([{k: v for k, v in p.items() if k != "detail"} for p in picked], indent=2))
    print("elapsed", out["elapsed_sec"])


if __name__ == "__main__":
    main()
