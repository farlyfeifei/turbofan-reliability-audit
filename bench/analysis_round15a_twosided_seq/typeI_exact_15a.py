#!/usr/bin/env python3
"""Exact max Type I proofs for R15A A1/B1/C1 (public only). Fast nesting bounds."""
from __future__ import annotations
import itertools, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities
from agents.r15a_common import G_MILD_FD004, G_Q4, size_trunc

ALPHA = 0.05

def p_by_f(weights, K0, n):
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

def ordered_n_probs(weights, n):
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

def cont_rej(weights, Aset, first3, a_extra, fmin_by_n):
    f0 = sum(1 for i in first3 if i in Aset)
    n = 3 + a_extra
    if a_extra == 0:
        return 1.0 if f0 >= fmin_by_n[n] else 0.0
    fmin = fmin_by_n[n]
    rem = [i for i in range(len(weights)) if i not in first3]
    def rec(rem, f, left, p):
        if left == 0:
            return p * (1.0 if f >= fmin else 0.0)
        tot = sum(weights[i] for i in rem)
        s = 0.0
        for i in rem:
            pi = weights[i] / tot if tot > 0 else 1.0 / len(rem)
            s += rec([j for j in rem if j != i], f + (1 if i in Aset else 0), left - 1, p * pi)
        return s
    return rec(rem, f0, a_extra, 1.0)

def spotcheck_top_weight(weights, cap, fmin_by_n, allowed_by_f):
    """Exact TypeI on A = top-cap weight indices, with adversarial a in allowed_by_f[f]."""
    order_w = sorted(range(len(weights)), key=lambda i: -weights[i])
    Aset = set(order_w[:cap])
    paths = ordered_n_probs(weights, 3)
    pr = 0.0
    for path, p in paths:
        f = sum(1 for i in path if i in Aset)
        best = max(cont_rej(weights, Aset, path, a, fmin_by_n) for a in allowed_by_f[f])
        pr += p * best
    return float(pr)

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
        frames[ds] = {"cap": st.cap[ds], "probs": [pf[(ds, u)] for u in frame]}

    w2q = [size_trunc(p, G_Q4["FD002"]) for p in frames["FD002"]["probs"]]
    w4q = [size_trunc(p, G_Q4["FD004"]) for p in frames["FD004"]["probs"]]
    w4m = [size_trunc(p, G_MILD_FD004) for p in frames["FD004"]["probs"]]

    def ok(x):
        return x is not None and x <= ALPHA + 1e-12

    out = {"note": "Exact max Type I; k_prev=0", "alpha": ALPHA}
    checks = {}

    print("fixed-n", flush=True)
    pv2_3 = p_by_f(w2q, frames["FD002"]["cap"], 3)
    pv2_4 = p_by_f(w2q, frames["FD002"]["cap"], 4)
    pv2_5 = p_by_f(w2q, frames["FD002"]["cap"], 5)
    pv2_6 = p_by_f(w2q, frames["FD002"]["cap"], 6)
    pv4_3 = p_by_f(w4q, frames["FD004"]["cap"], 3)
    pv4_4 = p_by_f(w4q, frames["FD004"]["cap"], 4)
    pv4m3 = p_by_f(w4m, frames["FD004"]["cap"], 3)
    pv4m4 = p_by_f(w4m, frames["FD004"]["cap"], 4)
    pv4m5 = p_by_f(w4m, frames["FD004"]["cap"], 5)

    out["A1"] = {
        "FD004_Q4_n4_ge3": pv4_4[3], "FD004_Q4_n3_eq3": pv4_3[3],
        "FD002_Q4_n4_ge3": pv2_4[3], "FD002_Q4_n3_eq3": pv2_3[3],
        "FD002_Q4_n5_ge4": pv2_5[4], "FD002_Q4_n6_ge4": pv2_6[4],
        "FD002_Q4_n5_ge3_exceeds": pv2_5[3],
        "uncond_note": "FD004 n from own stop; FD002 n from FD004 path only (independent frames) => uncond TypeI = E[TypeI|n] <= 0.05.",
    }
    for k, v in {
        "A1_FD004_n4": pv4_4[3], "A1_FD004_n3": pv4_3[3],
        "A1_FD002_n4": pv2_4[3], "A1_FD002_n3": pv2_3[3],
        "A1_FD002_n5_f4": pv2_5[4], "A1_FD002_n6_f4": pv2_6[4],
    }.items():
        checks[k] = ok(v)

    bound_C = pv2_5[4] + pv2_3[3]
    out["C1"] = {
        "seq_region_bound_typeI": bound_C,
        "components": {"P_f5_ge4": pv2_5[4], "P_f3_eq3": pv2_3[3]},
        "FD004_mild_n5_ge3": pv4m5[3], "FD004_Q4_n4_ge3": pv4_4[3],
        "note": "R={f3=3}∪{f5>=4}; P(R)=P(f5>=4)+P(f3=3,f5=3)<=P(f5>=4)+P(f3=3).",
    }
    checks["C1_seq_bound"] = ok(bound_C)
    checks["C1_FD004_mild_n5"] = ok(pv4m5[3])
    checks["C1_FD004_n4"] = ok(pv4_4[3])

    # B1: nesting proof + top-weight spot checks
    # Allowed extras by own f (union over peer f)
    def allowed_FD002(f2):
        s=set()
        for f4 in range(4):
            if f2==3 and f4==3: a2,a4=0,0
            elif f2==3 and f4==2: a2,a4=0,2
            elif f4==3 and f2==2: a2,a4=2,0
            elif f2==2 and f4==2: a2,a4=1,1
            elif f2==3 and f4<=1: a2,a4=0,2
            elif f4==3 and f2<=1: a2,a4=2,0
            elif f2<=1 and f4==2: a2,a4=0,2
            elif f4<=1 and f2==2: a2,a4=2,0
            elif f2<=1 and f4<=1: a2,a4=1,1
            else: a2,a4=0,2
            s.add(a2)
        return s
    def allowed_FD004(f4):
        s=set()
        for f2 in range(4):
            if f2==3 and f4==3: a2,a4=0,0
            elif f2==3 and f4==2: a2,a4=0,2
            elif f4==3 and f2==2: a2,a4=2,0
            elif f2==2 and f4==2: a2,a4=1,1
            elif f2==3 and f4<=1: a2,a4=0,2
            elif f4==3 and f2<=1: a2,a4=2,0
            elif f2<=1 and f4==2: a2,a4=0,2
            elif f4<=1 and f2==2: a2,a4=2,0
            elif f2<=1 and f4<=1: a2,a4=1,1
            else: a2,a4=0,2
            s.add(a4)
        return s

    allow2 = {f: allowed_FD002(f) for f in range(4)}
    allow4 = {f: allowed_FD004(f) for f in range(4)}
    print("allow2", allow2, "allow4", allow4, flush=True)

    # Nesting bounds (rigorous unconditional):
    # Any path that rejects with terminal n<=4 is nested in {f>=3 on the n=4 PPS sample of the same sequence},
    # because efficacy f3=3 implies f4>=3, and a2=1 with f4>=3 is exactly that event.
    # Paths that use a2=2 reject only if f5>=4; those with f3=3 already counted in n=3 efficacy (a2=0 when f2=3).
    # When f2<=2 and a2=2: reject ⊆ {f5>=4} ⊆ event with TypeI <= pv2_5[4] on those paths,
    # but overall P(reject) <= P(f4>=3) + P(f5>=4 and not f4>=3) <= P(f4>=3) + P(f5>=4) 
    # which may exceed 0.05 (0.0495+0.009=0.058)! So need tighter argument.
    #
    # Tighter: partition by a2 realized.
    # - If procedure never chooses a2=2 and f2<3 simultaneously with reject via f5>=4 without f4>=3...
    # Key: when a2=2 and f2=2, reject iff >=2 of next 2 are failures, which IMPLIES at least one of first 2
    # continuation is failure, but NOT necessarily f4>=3 (f2=2 + 1 more = f3_of_4 =3 only needs 1).
    # f5>=4 with f2=2 means exactly 2 more failures in 2 draws: then f4 = 2+1 = 3 if first continuation
    # fails, or if first succeeds and second fails... if first of 2 succeeds and second fails: f after 4 = 2+0=2, f5=3. Not reject (need f5>=4).
    # So reject with a2=2,f2=2 iff both extra are failures: then f4=3 and f5=4. So ⊆ {f4>=3}.
    # When f2=1 and a2=2: reject iff >=3 of next 2 are failures — impossible! So never reject via a2=2 when f2=1.
    # When f2=0 and a2=2: need 4 failures in 2 draws — impossible.
    # When f2=3: a2=0, reject immediately ⊆ {f4>=3}.
    # When f2=2 and a2=1: reject iff 4th fails ⊆ {f4>=3}.
    # Therefore ALL B1 FD002 reject paths satisfy f4>=3 on the length-4 prefix of the same PPS sequence.
    # Hence TypeI <= max P(f>=3 at n=4) = pv2_4[3] <= 0.05.
    #
    # FD004 mild: similarly, reject at n=3,4,5 all use fmin=3, and rejecting at n=3 or n=5 with f>=3
    # is nested in / bounded by P(f>=3 at n=5) or we use max of component TypeIs since
    # for mild, P(f3=3 or f4>=3)=P(f4>=3), and P(f3=3 or f5>=3)=P(f5>=3).
    # When mixture of n=3,4,5 all rejecting on f>=3, the overall reject ⊆ {f5>=3 on full n=5 draw}
    # if we always draw 5 — but we don't. For paths that stop at n=3 with f=3: ⊆ any extension.
    # For paths at n=4 with f>=3: if we had continued to 5, f5>=3. So reject ⊆ event that a virtual n=5 sample has f>=3?
    # Not quite for without-replacement: f4>=3 implies f5>=3 if 5th anything. YES f5 >= f4 >= 3.
    # And f3=3 implies f5>=3. So all rejects imply f5>=3 on the sequential PPS continuing to 5
    # (using the same seed queue of 5). TypeI <= P(f>=3 at n=5 mild) = pv4m5[3] <= 0.05.

    nesting_FD002 = pv2_4[3]
    nesting_FD004 = pv4m5[3]
    print("nesting", nesting_FD002, nesting_FD004, flush=True)

    print("spotcheck top-weight", flush=True)
    spot2 = spotcheck_top_weight(w2q, frames["FD002"]["cap"], {3:3,4:3,5:4}, allow2)
    spot4 = spotcheck_top_weight(w4m, frames["FD004"]["cap"], {3:3,4:3,5:3}, allow4)

    out["B1"] = {
        "FD002_Q4_n3": pv2_3[3], "FD002_Q4_n4": pv2_4[3], "FD002_Q4_n5_ge4": pv2_5[4],
        "FD004_mild_n3": pv4m3[3], "FD004_mild_n4": pv4m4[3], "FD004_mild_n5": pv4m5[3],
        "FD002_nesting_bound_typeI": nesting_FD002,
        "FD004_nesting_bound_typeI": nesting_FD004,
        "FD002_topweight_adv_spotcheck": spot2,
        "FD004_topweight_adv_spotcheck": spot4,
        "allowed_extra_FD002": {str(k): sorted(v) for k, v in allow2.items()},
        "allowed_extra_FD004": {str(k): sorted(v) for k, v in allow4.items()},
        "proof": (
            "FD002: under prereg alloc, reject only if (f2=3) or (f2=2 & a2=1 & 4th fail) or "
            "(f2=2 & a2=2 & both extras fail). The last implies f4=3. All cases ⊆ {f>=3 on n=4 prefix}. "
            "f2<=1 with a2=2 cannot reach f5>=4. Hence TypeI <= P_n4(f>=3). "
            "FD004 mild: all rejects have f_n>=3 for n in {3,4,5}, and f3=3 or f4>=3 => f5>=3 on the "
            "same without-replacement continuation to 5; TypeI <= P_n5(f>=3)."
        ),
    }
    checks["B1_FD002_nesting"] = ok(nesting_FD002)
    checks["B1_FD004_nesting"] = ok(nesting_FD004)
    checks["B1_FD002_spot"] = ok(spot2)
    checks["B1_FD004_spot"] = ok(spot4)
    for k, v in {
        "B1_FD002_n3": pv2_3[3], "B1_FD002_n4": pv2_4[3], "B1_FD002_n5_f4": pv2_5[4],
        "B1_FD004_mild_n3": pv4m3[3], "B1_FD004_mild_n4": pv4m4[3], "B1_FD004_mild_n5": pv4m5[3],
    }.items():
        checks[k] = ok(v)

    out["checks"] = checks
    out["all_pass"] = all(checks.values())
    out["elapsed_sec"] = round(time.time() - t0, 1)
    outp = Path(__file__).with_name("typeI_exact_15a.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({"all_pass": out["all_pass"], "checks": checks,
                      "nesting": {"FD002": nesting_FD002, "FD004": nesting_FD004},
                      "spot": {"FD002": spot2, "FD004": spot4},
                      "C1_bound": bound_C}, indent=2))
    print("WROTE", outp, out["elapsed_sec"])

if __name__ == "__main__":
    main()

