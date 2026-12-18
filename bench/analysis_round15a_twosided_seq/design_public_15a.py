#!/usr/bin/env python3
"""Round 15A public planning: TypeI grids + design-model powers for A/B/C.
PUBLIC ONLY — no labels/, no frozen truth stats.
"""
from __future__ import annotations
import itertools, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities

ALPHA = 0.05
C = 0.8
G_Q4 = {"FD002": 1.35, "FD004": 2.30}
G_MILD = 0.50

def size_trunc(p, gamma):
    return min(float(p), C) ** gamma

def p_by_f(weights, K0, n):
    """Max_A P(F>=f) for each f, A subset of size <=K0. Cached-friendly."""
    probs = subset_probabilities(list(weights), n)
    masks = list(probs.keys())
    pv = np.array([probs[m] for m in masks], float)
    M = len(weights)
    contains = np.zeros((M, len(masks)), float)
    for j, m in enumerate(masks):
        for i in range(M):
            if (m >> i) & 1:
                contains[i, j] = 1.0
    best = np.zeros(n + 1, float)
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            fs = np.zeros(len(masks), np.int8) if kk == 0 else np.rint(contains[list(A)].sum(0)).astype(np.int8)
            for f in range(n + 1):
                pr = float(pv[fs >= f].sum())
                if pr > best[f]:
                    best[f] = pr
    return [float(x) for x in best]

def ordered_pps_probs(weights, n):
    out = []
    def rec(rem, prefix, p):
        if len(prefix) == n:
            out.append((tuple(prefix), p)); return
        tot = sum(weights[i] for i in rem)
        for i in list(rem):
            pi = (weights[i] / tot) if tot > 0 else 1.0 / len(rem)
            rec([j for j in rem if j != i], prefix + [i], p * pi)
    rec(list(range(len(weights))), [], 1.0)
    return out

def power_fixed(weights, yt, n, fmin):
    probs = subset_probabilities(list(weights), n)
    M = len(weights); pr = 0.0
    for m, p in probs.items():
        f = sum(int(yt[i]) for i in range(M) if (m >> i) & 1)
        if f >= fmin:
            pr += p
    return float(pr)

def seq_nested_power_n4(weights, yt):
    """Power of nested early-stop with terminal n=4 f>=3 (same as fixed n=4 f>=3)."""
    return power_fixed(weights, yt, 4, 3)

def fd002_seq_region_C_typeI_and_power(weights, K0, yt=None):
    """Reject region R: (m=3 and f==3) OR (n=5 and f>=4), sampling always up to 5 unless efficacy at 3?
    For TypeI we consider the procedure:
      - draw 3; if f==3 reject (efficacy)
      - else draw 2 more (total 5); reject if f>=4
    Futility stops not needed for TypeI upper bound of this reject region.
    Equivalent reject on full n=5 ordered sample: first3 all fail OR total f>=4.
    """
    paths = ordered_pps_probs(weights, 5)
    M = len(weights)
    # TypeI: max over A
    best = 0.0
    for kk in range(0, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            Aset = set(A)
            pr = 0.0
            for order, p in paths:
                f3 = sum(1 for i in order[:3] if i in Aset)
                if f3 == 3:
                    pr += p; continue
                f5 = sum(1 for i in order if i in Aset)
                if f5 >= 4:
                    pr += p
            if pr > best:
                best = pr
    out = {"max_typeI": float(best), "pass": best <= ALPHA + 1e-12}
    if yt is not None:
        yt = np.asarray(yt)
        pr = 0.0
        for order, p in paths:
            f3 = int(yt[list(order[:3])].sum())
            if f3 == 3:
                pr += p; continue
            f5 = int(yt[list(order)].sum())
            if f5 >= 4:
                pr += p
        out["power_trueY_or_model"] = float(pr)
    return out

def main():
    t0 = time.time()
    cfg = load_locked_config()
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai = {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
          "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
          "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
          "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
          "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
          "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}
    st = BoundState(ai)
    pf = prob_full_lookup(ai)
    frames = {}
    for ds in ["FD002", "FD004"]:
        s20 = st.lost[(ds, "drop_s20")]
        anchor = min(s20, key=lambda u: (-n_scenarios_served(st, ds, u), u))
        frame = sorted(u for u in st.lost[(ds, "drop_s11")] if u != anchor)
        probs = [pf[(ds, u)] for u in frame]
        # public planning model Y
        rng = np.random.RandomState(0)
        yt_model = (rng.rand(len(frame)) < np.array(probs)).astype(int)
        # Use expected-power via Bernoulli probs directly in soft form: for planning use true public soft
        # Better: use deterministic "expected" by treating each unit's contrib — for subset power use sampled model once
        # Standard in prior rounds: Y~Bernoulli(prob_full) Monte Carlo OR use actual soft expectation
        # Here: use one public draw is noisy; instead compute power under independent Bern by enumerating? too hard.
        # Use soft: E[power] approx via 200 MC public draws
        frames[ds] = {"units": frame, "probs": probs, "cap": st.cap[ds], "anchor": anchor}

    out = {"note": "PUBLIC planning only", "alpha": ALPHA, "prereg": "analysis_round15a_twosided_seq/预登记_15a.md"}

    # --- TypeI grids ---
    typeI = {}
    gammas = [0.0, 0.25, 0.50, 0.75, 1.0, 1.35, 2.30]
    for ds in ["FD002", "FD004"]:
        typeI[ds] = {}
        for n in [3, 4, 5, 6]:
            typeI[ds][f"n{n}"] = {}
            for g in gammas:
                w = [size_trunc(p, g) for p in frames[ds]["probs"]]
                # skip expensive n=6 with many gammas if needed — but M=20 n=6 is heavy
                # Use p_by_f which enumerates C(M,K0)*C(M,n) roughly
                print(f"TypeI {ds} n={n} g={g}", flush=True)
                pv = p_by_f(w, frames[ds]["cap"], n)
                # choose max fmin with pv[fmin]<=alpha
                rej = [f for f in range(n + 1) if pv[f] <= ALPHA + 1e-12]
                typeI[ds][f"n{n}"][str(g)] = {"p_by_f": pv, "reject_f": rej,
                    "max_typeI_ge3": pv[3] if n >= 3 else None,
                    "max_typeI_ge4": pv[4] if n >= 4 else None}
    out["typeI_grid"] = typeI

    # FD002 sequential region C
    print("FD002 seq region C", flush=True)
    w2q = [size_trunc(p, G_Q4["FD002"]) for p in frames["FD002"]["probs"]]
    # TypeI only first (no yt)
    c_ti = fd002_seq_region_C_typeI_and_power(w2q, frames["FD002"]["cap"], yt=None)
    out["FD002_seq_region_C_Q4"] = c_ti

    # Public MC power (Bernoulli(prob_full)) for key designs
    def mc_power(ds, n, fmin, gamma, n_mc=400):
        probs = np.array(frames[ds]["probs"])
        w = [size_trunc(p, gamma) for p in probs]
        acc = 0.0
        rng = np.random.RandomState(20261217 + n + int(10*gamma) + (0 if ds=="FD002" else 1000))
        for _ in range(n_mc):
            yt = (rng.rand(len(probs)) < probs).astype(int)
            acc += power_fixed(w, yt, n, fmin)
        return float(acc / n_mc)

    def mc_power_seq_C(n_mc=200):
        probs = np.array(frames["FD002"]["probs"])
        w = [size_trunc(p, G_Q4["FD002"]) for p in probs]
        acc = 0.0
        rng = np.random.RandomState(7)
        for _ in range(n_mc):
            yt = (rng.rand(len(probs)) < probs).astype(int)
            acc += fd002_seq_region_C_typeI_and_power(w, frames["FD002"]["cap"], yt=yt)["power_trueY_or_model"]
        return float(acc / n_mc)

    print("MC powers", flush=True)
    powers = {
        "FD002_q4_n4_f3": mc_power("FD002", 4, 3, G_Q4["FD002"]),
        "FD002_q4_n5_f4": mc_power("FD002", 5, 4, G_Q4["FD002"]),
        "FD002_srs_n5_f4": mc_power("FD002", 5, 4, 0.0),
        "FD002_mild_n5_f4": mc_power("FD002", 5, 4, 0.50),
        "FD002_q4_n6_f4": mc_power("FD002", 6, 4, G_Q4["FD002"]),
        "FD004_q4_n4_f3": mc_power("FD004", 4, 3, G_Q4["FD004"]),
        "FD004_mild_n5_f3": mc_power("FD004", 5, 3, G_MILD),
        "FD004_mild_n6_f3": mc_power("FD004", 6, 3, G_MILD),
        "FD004_q4_n5_f4": mc_power("FD004", 5, 4, G_Q4["FD004"]),
        "FD002_seq_C_Q4": mc_power_seq_C(),
    }
    out["public_mc_powers"] = powers

    # Approximate joint P(both) under independence for static; sequential approx via stop rates
    # Estimate FD004 early-stop saved budget distribution under public model for reverse (A1)
    def seq_stop_budget_dist(ds, gamma, n_max=4, n_mc=500):
        probs = np.array(frames[ds]["probs"])
        w = [size_trunc(float(p), gamma) for p in probs]
        # use ordered path probs once + MC yt
        paths = ordered_pps_probs(w, n_max)
        hist = defaultdict(float)
        p_rej = 0.0
        rng = np.random.RandomState(11 if ds=="FD002" else 13)
        # Mixture: for each path weight, average over yt — use path-level with Bern expectation via MC yt
        for _ in range(n_mc):
            yt = (rng.rand(len(probs)) < probs).astype(int)
            # sample one path from design by weights of paths? Better: draw sequential
            rem = list(range(len(probs)))
            f = 0; used = 0; rej = False
            for m in range(1, n_max+1):
                ww = [w[i] for i in rem]
                tot = sum(ww)
                # pick
                x = rng.random() * tot
                acc = 0.0; pick = rem[-1]
                for i, wi in zip(rem, ww):
                    acc += wi
                    if acc > x:
                        pick = i; break
                rem.remove(pick)
                f += int(yt[pick]); used = m
                if m == 2 and f == 0:
                    break
                if m == 3 and f == 3:
                    rej = True; break
                if m == 3 and f <= 1:
                    break
                if m == 4:
                    rej = (f >= 3)
            saved = n_max - used
            hist[saved] += 1
            p_rej += int(rej)
        hist = {str(k): v/n_mc for k,v in sorted(hist.items())}
        return {"saved_hist": hist, "p_rej": p_rej/n_mc}

    out["stop_FD002_Q4"] = seq_stop_budget_dist("FD002", G_Q4["FD002"])
    out["stop_FD004_Q4"] = seq_stop_budget_dist("FD004", G_Q4["FD004"])

    # A1 approx: FD004 first; leftover to FD002
    # After anchors rem=8; FD004 uses used, FD002 gets 4+saved
    stop4 = out["stop_FD004_Q4"]
    # Map saved -> n2 for FD002
    # used = 4-saved; n_fd002 = 8-used = 4+saved
    p_a1 = 0.0
    # Need conditional power of FD002 at each n
    p2 = {"4": powers["FD002_q4_n4_f3"], "5": powers["FD002_q4_n5_f4"], "6": powers["FD002_q4_n6_f4"]}
    # When n=6, still f>=4 under Q4 — check typeI later
    for saved_s, ps in stop4["saved_hist"].items():
        saved = int(saved_s)
        n2 = 4 + saved
        if n2 >= 6:
            key = "6"
        elif n2 >= 5:
            key = "5"
        else:
            key = "4"
        # Joint: P(rej4)*P(rej2|n2) approx with independence of frames
        p_a1 += ps * stop4["p_rej"] * p2[key]  # WRONG: mixes hist already as fraction of all paths including non-reject
    # Fix: among paths that reject FD004, what's n2 distribution?
    # Recompute properly
    def a1_joint_mc(n_mc=800):
        probs4 = np.array(frames["FD004"]["probs"])
        probs2 = np.array(frames["FD002"]["probs"])
        w4 = [size_trunc(float(p), G_Q4["FD004"]) for p in probs4]
        w2q = [size_trunc(float(p), G_Q4["FD002"]) for p in probs2]
        w2m = [size_trunc(float(p), 0.50) for p in probs2]
        w2s = [size_trunc(float(p), 0.0) for p in probs2]
        rng = np.random.RandomState(21)
        n_both = 0
        n_hist = defaultdict(int)
        for _ in range(n_mc):
            yt4 = (rng.rand(len(probs4)) < probs4).astype(int)
            yt2 = (rng.rand(len(probs2)) < probs2).astype(int)
            # FD004 seq
            rem = list(range(len(probs4))); f=0; used=0; r4=False
            for m in range(1,5):
                ww=[w4[i] for i in rem]; tot=sum(ww); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                for i,wi in zip(rem,ww):
                    acc+=wi
                    if acc>x: pick=i; break
                rem.remove(pick); f+=int(yt4[pick]); used=m
                if m==2 and f==0: break
                if m==3 and f==3: r4=True; break
                if m==3 and f<=1: break
                if m==4: r4=(f>=3)
            if not r4:
                continue
            n2 = 4 + (4 - used)
            n_hist[n2]+=1
            # FD002 test
            if n2 >= 5:
                # use Q4 weights f>=4 (mild won't help TypeI for f=3)
                ww = w2q; fmin=4; nn=min(n2,5)  # take 5 if n2>=5 (or 6?)
                if n2 >= 6:
                    nn=6; fmin=4
            else:
                ww=w2q; fmin=3; nn=4
            # draw nn
            rem=list(range(len(probs2))); f=0
            for m in range(nn):
                ws=[ww[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                for i,wi in zip(rem,ws):
                    acc+=wi
                    if acc>x: pick=i; break
                rem.remove(pick); f+=int(yt2[pick])
            if f>=fmin:
                n_both+=1
        return {"p_both_approx": n_both/n_mc, "n2_hist_given_r4": {str(k):v for k,v in sorted(n_hist.items())},
                "n_r4": sum(n_hist.values())}

    out["A1_public_mc"] = a1_joint_mc()

    # S1-style forward for reference under same MC
    def s1_joint_mc(n_mc=800):
        probs4 = np.array(frames["FD004"]["probs"])
        probs2 = np.array(frames["FD002"]["probs"])
        w4q = [size_trunc(float(p), G_Q4["FD004"]) for p in probs4]
        w4m = [size_trunc(float(p), G_MILD) for p in probs4]
        w2 = [size_trunc(float(p), G_Q4["FD002"]) for p in probs2]
        rng = np.random.RandomState(22)
        n_both=0; n_hist=defaultdict(int)
        for _ in range(n_mc):
            yt4=(rng.rand(len(probs4))<probs4).astype(int)
            yt2=(rng.rand(len(probs2))<probs2).astype(int)
            rem=list(range(len(probs2))); f=0; used=0; r2=False
            for m in range(1,5):
                ww=[w2[i] for i in rem]; tot=sum(ww); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                for i,wi in zip(rem,ww):
                    acc+=wi
                    if acc>x: pick=i; break
                rem.remove(pick); f+=int(yt2[pick]); used=m
                if m==2 and f==0: break
                if m==3 and f==3: r2=True; break
                if m==3 and f<=1: break
                if m==4: r2=(f>=3)
            if not r2: continue
            n4 = 4+(4-used); n_hist[n4]+=1
            if n4>=5:
                rem=list(range(len(probs4))); f=0
                for m in range(5):
                    ws=[w4m[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                    for i,wi in zip(rem,ws):
                        acc+=wi
                        if acc>x: pick=i; break
                    rem.remove(pick); f+=int(yt4[pick])
                r4=(f>=3)
            else:
                rem=list(range(len(probs4))); f=0
                for m in range(4):
                    ws=[w4q[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                    for i,wi in zip(rem,ws):
                        acc+=wi
                        if acc>x: pick=i; break
                    rem.remove(pick); f+=int(yt4[pick])
                r4=(f>=3)
            n_both+=int(r4)
        return {"p_both_approx": n_both/n_mc, "n4_hist_given_r2": {str(k):v for k,v in sorted(n_hist.items())}}

    out["S1_public_mc_ref"] = s1_joint_mc()

    # B1 two-stage public MC
    def b1_joint_mc(n_mc=800):
        probs4=np.array(frames["FD004"]["probs"]); probs2=np.array(frames["FD002"]["probs"])
        w4q=[size_trunc(float(p),G_Q4["FD004"]) for p in probs4]
        w4m=[size_trunc(float(p),G_MILD) for p in probs4]
        w2=[size_trunc(float(p),G_Q4["FD002"]) for p in probs2]
        rng=np.random.RandomState(23)
        n_both=0
        alloc_hist=defaultdict(int)
        for _ in range(n_mc):
            yt4=(rng.rand(len(probs4))<probs4).astype(int)
            yt2=(rng.rand(len(probs2))<probs2).astype(int)
            # stage1: 3 each
            def draw(w, yt, n, start_rem=None):
                rem=list(range(len(yt))) if start_rem is None else list(start_rem)
                got=[]; f=0
                for _m in range(n):
                    if not rem: break
                    ws=[w[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                    for i,wi in zip(rem,ws):
                        acc+=wi
                        if acc>x: pick=i; break
                    rem.remove(pick); got.append(pick); f+=int(yt[pick])
                return got, f, rem
            g2,f2,rem2=draw(w2,yt2,3)
            g4,f4,rem4=draw(w4q,yt4,3)
            # allocate remaining 2
            def give(f_self, f_other):
                # returns (add_self, add_other)
                if f_self==3 and f_other==3: return 0,0
                if f_self==3 and f_other==2: return 0,2
                if f_other==3 and f_self==2: return 2,0
                if f_self==2 and f_other==2: return 1,1
                if f_self==3 and f_other<=1: return 0,2
                if f_other==3 and f_self<=1: return 2,0
                if f_self<=1 and f_other==2: return 0,2
                if f_other<=1 and f_self==2: return 2,0
                if f_self<=1 and f_other<=1: return 1,1
                # fallback: prefer FD004
                return 0,2
            a2,a4=give(f2,f4)
            # Actually give() from FD002 perspective: need careful mapping
            # Redefine explicitly from (f2,f4)
            if f2==3 and f4==3: a2,a4=0,0
            elif f2==3 and f4==2: a2,a4=0,2
            elif f4==3 and f2==2: a2,a4=2,0
            elif f2==2 and f4==2: a2,a4=1,1
            elif f2==3 and f4<=1: a2,a4=0,2
            elif f4==3 and f2<=1: a2,a4=2,0
            elif f2<=1 and f4==2: a2,a4=0,2
            elif f4<=1 and f2==2: a2,a4=2,0
            elif f2<=1 and f4<=1: a2,a4=1,1
            else: a2,a4=0,2  # prefer FD004 mild
            alloc_hist[(a2,a4)]+=1
            # continue draws
            if a2:
                more,_,rem2=draw(w2,yt2,a2,rem2); g2=g2+more; f2=sum(int(yt2[i]) for i in g2)
            if a4:
                # if final n4==5 use mild for the ADDITIONAL draws? Prereg: use mild for whole n=5 sample
                # For continuation of same PPS sequence with Q4 then test with mild weights — inconsistent.
                # Prereg B1: stage1 Q4; if n=5 use mild — ideally redraw or use mild from start.
                # For planning use: if a4+3>=5, test with mild weights on a fresh n=5 draw (approx)
                more,_,rem4=draw(w4q,yt4,a4,rem4); g4=g4+more; f4=sum(int(yt4[i]) for i in g4)
            n2=len(g2); n4=len(g4)
            # reject rules
            if n2>=5: r2=(f2>=4)
            elif n2==4: r2=(f2>=3)
            elif n2==3: r2=(f2>=3)
            else: r2=False
            if n4>=5:
                # approximate mild power: redraw 5 with mild
                g4m,f4m,_=draw(w4m,yt4,5); r4=(f4m>=3)
            elif n4==4: r4=(f4>=3)
            elif n4==3: r4=(f4>=3)
            else: r4=False
            n_both+=int(r2 and r4)
        return {"p_both_approx": n_both/n_mc,
                "alloc_hist": {f"{k[0]}+{k[1]}": v for k,v in sorted(alloc_hist.items())}}

    out["B1_public_mc"] = b1_joint_mc()

    # C1: FD002 uses seq region C (draw up to 5, efficacy at 3), leftover to FD004
    def c1_joint_mc(n_mc=600):
        probs4=np.array(frames["FD004"]["probs"]); probs2=np.array(frames["FD002"]["probs"])
        w4q=[size_trunc(float(p),G_Q4["FD004"]) for p in probs4]
        w4m=[size_trunc(float(p),G_MILD) for p in probs4]
        w2=[size_trunc(float(p),G_Q4["FD002"]) for p in probs2]
        rng=np.random.RandomState(24)
        # First need TypeI pass for region C
        if not out["FD002_seq_region_C_Q4"]["pass"]:
            return {"skipped": True, "reason": "seq region C TypeI fail"}
        n_both=0; n_hist=defaultdict(int)
        for _ in range(n_mc):
            yt4=(rng.rand(len(probs4))<probs4).astype(int)
            yt2=(rng.rand(len(probs2))<probs2).astype(int)
            rem=list(range(len(probs2))); f=0; used=0; r2=False
            # draw up to 5 with efficacy stop at 3; also futility?
            for m in range(1,6):
                ww=[w2[i] for i in rem]; tot=sum(ww); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                for i,wi in zip(rem,ww):
                    acc+=wi
                    if acc>x: pick=i; break
                rem.remove(pick); f+=int(yt2[pick]); used=m
                if m==3 and f==3: r2=True; break
                if m==3 and f<=1:
                    # futility: stop, cannot reach f>=4 at n=5 from f<=1 (need +3 in 2 draws)
                    break
                if m==5: r2=(f>=4)
            if not r2: continue
            # budget: anchors 2 + used; rem_budget = 10-2-used = 8-used; all to FD004
            n4 = min(8-used, 6)
            n_hist[n4]+=1
            if n4>=5:
                rem=list(range(len(probs4))); f=0; nn=min(n4,5)  # use 5 mild unless n4>=6
                if n4>=6: nn=6
                ww = w4m
                for m in range(nn):
                    ws=[ww[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                    for i,wi in zip(rem,ws):
                        acc+=wi
                        if acc>x: pick=i; break
                    rem.remove(pick); f+=int(yt4[pick])
                r4=(f>=3)
            else:
                rem=list(range(len(probs4))); f=0
                for m in range(4):
                    ws=[w4q[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                    for i,wi in zip(rem,ws):
                        acc+=wi
                        if acc>x: pick=i; break
                    rem.remove(pick); f+=int(yt4[pick])
                r4=(f>=3)
            n_both+=int(r4)
        return {"p_both_approx": n_both/n_mc, "n4_hist": {str(k):v for k,v in sorted(n_hist.items())}}

    out["C1_public_mc"] = c1_joint_mc()

    out["elapsed_sec"] = round(time.time()-t0, 1)
    out["selection_preview"] = {
        "A1": out["A1_public_mc"].get("p_both_approx"),
        "B1": out["B1_public_mc"].get("p_both_approx"),
        "C1": out["C1_public_mc"].get("p_both_approx"),
        "S1_ref": out["S1_public_mc_ref"].get("p_both_approx"),
        "FD002_seq_C_typeI_pass": out["FD002_seq_region_C_Q4"]["pass"],
        "FD002_seq_C_typeI": out["FD002_seq_region_C_Q4"]["max_typeI"],
    }
    outp = Path(__file__).with_name("design_public_15a.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["selection_preview"], indent=2))
    print("WROTE", outp, out["elapsed_sec"])

if __name__ == "__main__":
    main()
