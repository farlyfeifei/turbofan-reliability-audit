#!/usr/bin/env python3
"""Slim public planning for 15A — only needed TypeI cells + bound for seq region C + MC joints."""
from __future__ import annotations
import itertools, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities

ALPHA=0.05; C=0.8
G_Q4={"FD002":1.35,"FD004":2.30}; G_MILD=0.50

def size_trunc(p,g): return min(float(p),C)**g

def p_by_f(weights, K0, n):
    probs=subset_probabilities(list(weights), n)
    masks=list(probs.keys()); pv=np.array([probs[m] for m in masks], float)
    M=len(weights)
    contains=np.zeros((M,len(masks)), float)
    for j,m in enumerate(masks):
        for i in range(M):
            if (m>>i)&1: contains[i,j]=1.0
    best=np.zeros(n+1, float)
    for kk in range(0, K0+1):
        for A in itertools.combinations(range(M), kk):
            fs = np.zeros(len(masks), np.int8) if kk==0 else np.rint(contains[list(A)].sum(0)).astype(np.int8)
            for f in range(n+1):
                pr=float(pv[fs>=f].sum())
                if pr>best[f]: best[f]=pr
    return [float(x) for x in best]

def power_fixed(weights, yt, n, fmin):
    probs=subset_probabilities(list(weights), n); M=len(weights); pr=0.0
    for m,p in probs.items():
        if sum(int(yt[i]) for i in range(M) if (m>>i)&1) >= fmin: pr+=p
    return float(pr)

def main():
    t0=time.time()
    cfg=load_locked_config(); hyp=cfg["budget_and_limit_HYPOTHESIS"]
    ai={"bench_id":cfg["bench_id"],"reconstruction_disclaimer":cfg["reconstruction_disclaimer"],
        "threshold":cfg["model"]["threshold"],"fill_rule":cfg["model"]["fill_rule"],
        "datasets":cfg["datasets"],"scenarios_ids":cfg["scenarios"],"N":cfg["N"],
        "B_total_reveals":hyp["B_total_reveals"],"L_rate":hyp["L_rate"],
        "hypothesis_warning":hyp["warning"],"random_seed":cfg["random_seed"],
        "scenarios":load_public_scenarios(cfg),"alarm_diff":load_public_alarm_diff(cfg)}
    st=BoundState(ai); pf=prob_full_lookup(ai)
    frames={}
    for ds in ["FD002","FD004"]:
        s20=st.lost[(ds,"drop_s20")]
        anchor=min(s20, key=lambda u: (-n_scenarios_served(st,ds,u),u))
        frame=sorted(u for u in st.lost[(ds,"drop_s11")] if u!=anchor)
        frames[ds]={"units":frame,"probs":[pf[(ds,u)] for u in frame],"cap":st.cap[ds]}

    out={"note":"PUBLIC slim planning","alpha":ALPHA}
    need=[
        ("FD002",4,G_Q4["FD002"]),("FD002",5,0.0),("FD002",5,0.5),("FD002",5,G_Q4["FD002"]),
        ("FD002",6,G_Q4["FD002"]),("FD002",6,0.5),("FD002",6,0.0),
        ("FD002",3,G_Q4["FD002"]),
        ("FD004",4,G_Q4["FD004"]),("FD004",5,G_MILD),("FD004",5,0.25),("FD004",5,0.0),
        ("FD004",6,G_MILD),("FD004",6,0.25),("FD004",6,0.0),("FD004",6,0.75),
        ("FD004",3,G_Q4["FD004"]),
    ]
    typeI={}
    for ds,n,g in need:
        print(f"TI {ds} n={n} g={g}", flush=True)
        w=[size_trunc(p,g) for p in frames[ds]["probs"]]
        pv=p_by_f(w, frames[ds]["cap"], n)
        rej=[f for f in range(n+1) if pv[f]<=ALPHA+1e-12]
        typeI[f"{ds}|n{n}|g{g}"]={"p_by_f":pv,"reject_f":rej,
            "ge3": pv[3] if n>=3 else None, "ge4": pv[4] if n>=4 else None}
    out["typeI"]=typeI

    # Seq region C bound: TypeI <= max P(f5>=4) + max P(f3==3)
    pv5=typeI[f"FD002|n5|g{G_Q4['FD002']}"]
    pv3=typeI[f"FD002|n3|g{G_Q4['FD002']}"]
    bound=pv5["ge4"]+pv3["ge3"]
    out["FD002_seq_region_C_Q4"]={
        "bound_typeI_le": bound,
        "pass_bound": bound<=ALPHA+1e-12,
        "components":{"max_P_f5_ge4":pv5["ge4"],"max_P_f3_eq3":pv3["ge3"]},
        "note":"R={f3=3}∪{f5>=4}; P(R)=P(f5>=4)+P(f3=3,f5=3)<=P(f5>=4)+P(f3=3); prefix-3 law = n=3 sample.",
    }

    # FD004 n=6 mild: can we reject f>=3?
    for g in [0.0,0.25,0.5,0.75]:
        cell=typeI[f"FD004|n6|g{g}"]
        out.setdefault("FD004_n6_f3_ok", {})[str(g)] = cell["ge3"] is not None and cell["ge3"]<=ALPHA+1e-12

    # Public MC joints
    def draw_seq(rng, w, yt, n):
        rem=list(range(len(yt))); got=[]; f=0
        for _ in range(n):
            if not rem: break
            ws=[w[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
            for i,wi in zip(rem,ws):
                acc+=wi
                if acc>x: pick=i; break
            rem.remove(pick); got.append(pick); f+=int(yt[pick])
        return got,f,rem

    def nested_stop(rng, w, yt, n_max=4):
        rem=list(range(len(yt))); f=0; used=0; rej=False
        for m in range(1,n_max+1):
            ws=[w[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
            for i,wi in zip(rem,ws):
                acc+=wi
                if acc>x: pick=i; break
            rem.remove(pick); f+=int(yt[pick]); used=m
            if m==2 and f==0: break
            if m==3 and f==3: rej=True; break
            if m==3 and f<=1: break
            if m==n_max: rej=(f>=3)
        return used, rej, rem, f

    probs2=np.array(frames["FD002"]["probs"]); probs4=np.array(frames["FD004"]["probs"])
    w2=[size_trunc(float(p),G_Q4["FD002"]) for p in probs2]
    w4q=[size_trunc(float(p),G_Q4["FD004"]) for p in probs4]
    w4m=[size_trunc(float(p),G_MILD) for p in probs4]
    # check if n6 mild allows f3
    n6_ok=out["FD004_n6_f3_ok"].get("0.5", False)
    g6=0.5 if n6_ok else None
    if not n6_ok:
        for g in [0.25,0.0]:
            if out["FD004_n6_f3_ok"].get(str(g), False):
                g6=g; n6_ok=True; break
    out["FD004_n6_chosen_gamma"]=g6
    w4m6=[size_trunc(float(p), g6 if g6 is not None else 0.0) for p in probs4]

    def mc_S1(n_mc=1000, use_n6=False):
        rng=np.random.RandomState(101 if not use_n6 else 102)
        nb=0; hist=defaultdict(int)
        for _ in range(n_mc):
            yt2=(rng.rand(len(probs2))<probs2).astype(int)
            yt4=(rng.rand(len(probs4))<probs4).astype(int)
            used,r2,_,_=nested_stop(rng,w2,yt2,4)
            if not r2: continue
            n4=4+(4-used); hist[n4]+=1
            if use_n6 and n4>=6 and n6_ok:
                _,f,_=draw_seq(rng,w4m6,yt4,6); r4=(f>=3)
            elif n4>=5:
                _,f,_=draw_seq(rng,w4m,yt4,5); r4=(f>=3)
            else:
                _,f,_=draw_seq(rng,w4q,yt4,4); r4=(f>=3)
            nb+=int(r4)
        return {"p_both":nb/n_mc,"hist":{str(k):v for k,v in sorted(hist.items())}}

    def mc_A1(n_mc=1000):
        rng=np.random.RandomState(103); nb=0; hist=defaultdict(int)
        for _ in range(n_mc):
            yt2=(rng.rand(len(probs2))<probs2).astype(int)
            yt4=(rng.rand(len(probs4))<probs4).astype(int)
            used,r4,_,_=nested_stop(rng,w4q,yt4,4)
            if not r4: continue
            n2=4+(4-used); hist[n2]+=1
            if n2>=6:
                _,f,_=draw_seq(rng,w2,yt2,6); r2=(f>=4)
            elif n2>=5:
                _,f,_=draw_seq(rng,w2,yt2,5); r2=(f>=4)
            else:
                _,f,_=draw_seq(rng,w2,yt2,4); r2=(f>=3)
            nb+=int(r2)
        return {"p_both":nb/n_mc,"hist":{str(k):v for k,v in sorted(hist.items())}}

    def mc_B1(n_mc=1000):
        rng=np.random.RandomState(104); nb=0; alloc=defaultdict(int)
        for _ in range(n_mc):
            yt2=(rng.rand(len(probs2))<probs2).astype(int)
            yt4=(rng.rand(len(probs4))<probs4).astype(int)
            g2,f2,rem2=draw_seq(rng,w2,yt2,3)
            g4,f4,rem4=draw_seq(rng,w4q,yt4,3)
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
            alloc[(a2,a4)]+=1
            if a2:
                more,fmore,rem2=draw_seq(rng,w2,yt2,a2)  # NOTE: should continue without replacement from rem2
                # fix continuation:
            # redo continuation properly
        # rewrite loop body properly below
        return None

    # fix B1 with proper continuation
    def mc_B1b(n_mc=1000):
        rng=np.random.RandomState(104); nb=0; alloc=defaultdict(int)
        for _ in range(n_mc):
            yt2=(rng.rand(len(probs2))<probs2).astype(int)
            yt4=(rng.rand(len(probs4))<probs4).astype(int)
            def cont(w,yt,n,rem):
                got=[]; f=0; rem=list(rem)
                for _i in range(n):
                    if not rem: break
                    ws=[w[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                    for i,wi in zip(rem,ws):
                        acc+=wi
                        if acc>x: pick=i; break
                    rem.remove(pick); got.append(pick); f+=int(yt[pick])
                return got,f,rem
            g2,f2,rem2=cont(w2,yt2,3,list(range(len(yt2))))
            g4,f4,rem4=cont(w4q,yt4,3,list(range(len(yt4))))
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
            alloc[(a2,a4)]+=1
            if a2:
                more,fm,rem2=cont(w2,yt2,a2,rem2); g2=g2+more
            if a4:
                more,fm,rem4=cont(w4q,yt4,a4,rem4); g4=g4+more
            n2=len(g2); n4=len(g4)
            f2s=sum(int(yt2[i]) for i in g2); f4s=sum(int(yt4[i]) for i in g4)
            r2 = (f2s>=4) if n2>=5 else ((f2s>=3) if n2>=3 else False)
            if n4>=5:
                # mild fresh n=5 approx for planning
                _,f4m,_=cont(w4m,yt4,5,list(range(len(yt4)))); r4=(f4m>=3)
            else:
                r4 = (f4s>=3) if n4>=3 else False
            nb+=int(r2 and r4)
        return {"p_both":nb/n_mc,"alloc":{f"{a}+{b}":v for (a,b),v in sorted(alloc.items())}}

    def mc_C1_seq(n_mc=800):
        """FD002: draw up to 5, reject on f3==3 or f5>=4; futility m=3 f<=1; leftover to FD004."""
        if not out["FD002_seq_region_C_Q4"]["pass_bound"]:
            return {"skipped":True}
        rng=np.random.RandomState(105); nb=0; hist=defaultdict(int)
        for _ in range(n_mc):
            yt2=(rng.rand(len(probs2))<probs2).astype(int)
            yt4=(rng.rand(len(probs4))<probs4).astype(int)
            rem=list(range(len(yt2))); f=0; used=0; r2=False
            for m in range(1,6):
                ws=[w2[i] for i in rem]; tot=sum(ws); x=rng.random()*tot; acc=0.0; pick=rem[-1]
                for i,wi in zip(rem,ws):
                    acc+=wi
                    if acc>x: pick=i; break
                rem.remove(pick); f+=int(yt2[pick]); used=m
                if m==3 and f==3: r2=True; break
                if m==3 and f<=1: break
                if m==5: r2=(f>=4)
            if not r2: continue
            n4=min(8-used,6); hist[n4]+=1
            if n4>=6 and n6_ok:
                _,ff,_=draw_seq(rng,w4m6,yt4,6); r4=(ff>=3)
            elif n4>=5:
                _,ff,_=draw_seq(rng,w4m,yt4,5); r4=(ff>=3)
            elif n4>=4:
                _,ff,_=draw_seq(rng,w4q,yt4,4); r4=(ff>=3)
            else:
                _,ff,_=draw_seq(rng,w4q,yt4,3); r4=(ff>=3)
            nb+=int(r4)
        return {"p_both":nb/n_mc,"hist":{str(k):v for k,v in sorted(hist.items())}}

    print("MC...", flush=True)
    out["S1_ref"]=mc_S1(n_mc=1000, use_n6=False)
    out["S1plus_n6"]=mc_S1(n_mc=1000, use_n6=True)
    out["A1"]=mc_A1()
    out["B1"]=mc_B1b()
    out["C1"]=mc_C1_seq()
    out["elapsed_sec"]=round(time.time()-t0,1)
    out["selection_preview"]={
        "S1_ref":out["S1_ref"]["p_both"],
        "S1plus_n6":out["S1plus_n6"]["p_both"],
        "A1":out["A1"]["p_both"],
        "B1":out["B1"]["p_both"],
        "C1":out["C1"].get("p_both"),
        "seqC_bound_pass":out["FD002_seq_region_C_Q4"]["pass_bound"],
        "seqC_bound":out["FD002_seq_region_C_Q4"]["bound_typeI_le"],
        "FD004_n6_gamma":g6,
        "FD004_n6_f3_ok":out["FD004_n6_f3_ok"],
    }
    outp=Path(__file__).with_name("design_public_15a.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["selection_preview"], indent=2))
    print("WROTE", outp, out["elapsed_sec"])

if __name__=="__main__":
    main()
