#!/usr/bin/env python3
"""Quick TypeI for FD004 mild at n=3,4 + true-label powers for key designs (POSTHOC labels OK)."""
from __future__ import annotations
import itertools, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities, seq_pps_draw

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

def ordered_pps_probs(weights, n):
    out=[]
    def rec(rem, prefix, p):
        if len(prefix)==n: out.append((tuple(prefix),p)); return
        tot=sum(weights[i] for i in rem)
        for i in list(rem):
            pi=(weights[i]/tot) if tot>0 else 1.0/len(rem)
            rec([j for j in rem if j!=i], prefix+[i], p*pi)
    rec(list(range(len(weights))), [], 1.0)
    return out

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
    lab=pd.read_csv(ROOT/"labels/heldout_outcomes.csv")
    Y={(r.dataset,int(r.unit)):int(r.y_fail_within_horizon) for r in lab.itertuples()}
    frames={}
    for ds in ["FD002","FD004"]:
        s20=st.lost[(ds,"drop_s20")]
        anchor=min(s20, key=lambda u: (-n_scenarios_served(st,ds,u),u))
        frame=sorted(u for u in st.lost[(ds,"drop_s11")] if u!=anchor)
        frames[ds]={"units":frame,"yt":np.array([Y[(ds,u)] for u in frame],int),
                    "probs":[pf[(ds,u)] for u in frame],"cap":st.cap[ds]}

    out={"note":"mixed: TypeI public; powers use labels (事后)"}
    # mild n=3,4 TypeI FD004 + fine gamma FD002 n=4
    for n in [3,4]:
        for g in [0.0,0.25,0.50,0.75,1.0,1.35,2.30]:
            w=[size_trunc(p,g) for p in frames["FD004"]["probs"]]
            pv=p_by_f(w, frames["FD004"]["cap"], n)
            out[f"TI_FD004_n{n}_g{g}"]={"ge3":pv[3] if n>=3 else None,"rej":[f for f,x in enumerate(pv) if x<=ALPHA+1e-12]}
            print(f"FD004 n{n} g{g} ge3={pv[3] if n>=3 else None}", flush=True)

    # FD002 gamma sweep n=4 power + typeI
    sweep=[]
    for g in [0.8,1.0,1.1,1.2,1.3,1.35,1.4,1.5,1.6,1.8,2.0]:
        w=[size_trunc(p,g) for p in frames["FD002"]["probs"]]
        pv=p_by_f(w, frames["FD002"]["cap"], 4)
        pow_=power_fixed(w, frames["FD002"]["yt"], 4, 3)
        ok=pv[3]<=ALPHA+1e-12
        sweep.append({"g":g,"ge3":pv[3],"power":pow_,"ok":ok})
        print(f"FD002 n4 g{g} ge3={pv[3]:.6f} pow={pow_:.6f} ok={ok}", flush=True)
    out["FD002_n4_gamma_sweep"]=sweep
    best=max([s for s in sweep if s["ok"]], key=lambda s:s["power"])
    out["FD002_n4_best"]=best

    # FD004 mild n=5 power at various g
    fd4=[]
    for g in [0.0,0.25,0.40,0.50]:
        w=[size_trunc(p,g) for p in frames["FD004"]["probs"]]
        pv=p_by_f(w, frames["FD004"]["cap"], 5)
        pow_=power_fixed(w, frames["FD004"]["yt"], 5, 3)
        fd4.append({"g":g,"ge3":pv[3],"power":pow_,"ok":pv[3]<=ALPHA+1e-12})
    out["FD004_n5_sweep"]=fd4

    w2=[size_trunc(p,G_Q4["FD002"]) for p in frames["FD002"]["probs"]]
    w2b=[size_trunc(p,best["g"]) for p in frames["FD002"]["probs"]]
    w4q=[size_trunc(p,G_Q4["FD004"]) for p in frames["FD004"]["probs"]]
    w4m=[size_trunc(p,G_MILD) for p in frames["FD004"]["probs"]]
    p2=power_fixed(w2,frames["FD002"]["yt"],4,3)
    p2b=power_fixed(w2b,frames["FD002"]["yt"],4,3)
    p4=power_fixed(w4q,frames["FD004"]["yt"],4,3)
    p4m=power_fixed(w4m,frames["FD004"]["yt"],5,3)
    out["baseline_powers"]={"FD002_Q4":p2,"FD002_bestg":p2b,"FD004_Q4":p4,"FD004_mild5":p4m,"Q4_P18":p2*p4}

    # Exact S1 with Q4 and with best g
    def exact_S1(w2, label):
        paths=ordered_pps_probs(w2,4); yt2=frames["FD002"]["yt"]
        p_both=p_r1=0.0; hist=defaultdict(float)
        for order,p in paths:
            f=0; used=0; r1=False
            for m,i in enumerate(order,1):
                f+=int(yt2[i]); used=m
                if m==2 and f==0: break
                if m==3 and f==3: r1=True; break
                if m==3 and f<=1: break
                if m==4: r1=(f>=3)
            n2=4+(4-used); hist[n2]+=p
            if r1:
                p_r1+=p; p_both+=p*(p4m if n2>=5 else p4)
        return {"label":label,"P_FD002":p_r1,"P18":p_both,"hist":{str(k):float(v) for k,v in sorted(hist.items())}}

    print("exact S1...", flush=True)
    out["exact_S1_Q4"]=exact_S1(w2,"Q4")
    out["exact_S1_bestg"]=exact_S1(w2b, f"g{best['g']}")

    # Exact A1 reverse
    print("exact A1...", flush=True)
    paths4=ordered_pps_probs(w4q,4); yt4=frames["FD004"]["yt"]
    # precompute FD002 powers at n=4 f3, n=5 f4, n=6 f4
    p2_4=p2
    p2_5=power_fixed(w2,frames["FD002"]["yt"],5,4)
    p2_6=power_fixed(w2,frames["FD002"]["yt"],6,4)
    p_both=p_r4=0.0; hist=defaultdict(float)
    for order,p in paths4:
        f=0; used=0; r4=False
        for m,i in enumerate(order,1):
            f+=int(yt4[i]); used=m
            if m==2 and f==0: break
            if m==3 and f==3: r4=True; break
            if m==3 and f<=1: break
            if m==4: r4=(f>=3)
        n2=4+(4-used); hist[n2]+=p
        if r4:
            p_r4+=p
            if n2>=6: p_both+=p*p2_6
            elif n2>=5: p_both+=p*p2_5
            else: p_both+=p*p2_4
    out["exact_A1"]={"P_FD004":p_r4,"P18":p_both,"hist":{str(k):float(v) for k,v in sorted(hist.items())},
                     "FD002_pow":{"n4_f3":p2_4,"n5_f4":p2_5,"n6_f4":p2_6}}

    # Exact-ish B1 via path enum on both stage1 n=3 then branch — M=20 P(20,3)=6840 manageable
    print("exact B1...", flush=True)
    paths2_3=ordered_pps_probs(w2,3)
    paths4_3=ordered_pps_probs(w4q,3)
    # For continuation powers: given first 3 indices and f, need P(final reject | continuation)
    # Use MC over continuation with true Y for speed, or exact remaining PPS
    yt2=frames["FD002"]["yt"]; yt4=frames["FD004"]["yt"]
    
    def cont_power_fd002(first3, a_extra):
        """P(reject) after stage1 first3, adding a_extra more draws; reject rules by final n."""
        n=3+a_extra
        if a_extra==0:
            f=int(sum(yt2[i] for i in first3)); return 1.0 if f>=3 else 0.0
        # enumerate ordered continuations on remaining
        rem=[i for i in range(len(w2)) if i not in first3]
        # sequential PPS from rem
        def rec(rem, taken, p):
            if len(taken)==a_extra:
                samp=list(first3)+taken
                f=int(sum(yt2[i] for i in samp))
                if n>=5: return p*(1.0 if f>=4 else 0.0)
                return p*(1.0 if f>=3 else 0.0)
            tot=sum(w2[i] for i in rem); accp=0.0
            for i in rem:
                pi=w2[i]/tot if tot>0 else 1.0/len(rem)
                accp+=rec([j for j in rem if j!=i], taken+[i], p*pi)
            return accp
        return rec(rem, [], 1.0)

    def cont_power_fd004(first3, a_extra, use_mild_redraw=False):
        n=3+a_extra
        if a_extra==0:
            f=int(sum(yt4[i] for i in first3)); return 1.0 if f>=3 else 0.0
        if n>=5:
            # valid design: continue with Q4 weights, reject f>=4 OR mild redraw approx
            # For exact guarantee path use Q4 continuation f>=4; also report mild fresh n5 power as oracle upper
            rem=[i for i in range(len(w4q)) if i not in first3]
            def rec(rem, taken, p):
                if len(taken)==a_extra:
                    samp=list(first3)+taken
                    f=int(sum(yt4[i] for i in samp))
                    return p*(1.0 if f>=4 else 0.0)  # Q4 n5
                tot=sum(w4q[i] for i in rem); accp=0.0
                for i in rem:
                    pi=w4q[i]/tot if tot>0 else 1.0/len(rem)
                    accp+=rec([j for j in rem if j!=i], taken+[i], p*pi)
                return accp
            return rec(rem, [], 1.0)
        # n=4: continue 1 with Q4, reject f>=3
        rem=[i for i in range(len(w4q)) if i not in first3]
        def rec(rem, taken, p):
            if len(taken)==a_extra:
                samp=list(first3)+taken
                f=int(sum(yt4[i] for i in samp))
                return p*(1.0 if f>=3 else 0.0)
            tot=sum(w4q[i] for i in rem); accp=0.0
            for i in rem:
                pi=w4q[i]/tot if tot>0 else 1.0/len(rem)
                accp+=rec([j for j in rem if j!=i], taken+[i], p*pi)
            return accp
        return rec(rem, [], 1.0)

    # Precompute mild n5 power (independent)
    # B1 joint: sum_{o2,o4} p2 p4 * 1[r2]*1[r4] with allocation
    # Cache cont powers by first3 tuple
    cache2={}; cache4={}
    p_both=0.0; alloc=defaultdict(float)
    for o2,p2_ in paths2_3:
        f2=int(sum(yt2[i] for i in o2))
        for o4,p4_ in paths4_3:
            f4=int(sum(yt4[i] for i in o4))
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
            alloc[(a2,a4)]+=p2_*p4_
            key2=(o2,a2)
            if key2 not in cache2: cache2[key2]=cont_power_fd002(o2,a2)
            key4=(o4,a4)
            if key4 not in cache4: cache4[key4]=cont_power_fd004(o4,a4)
            p_both+=p2_*p4_*cache2[key2]*cache4[key4]
    out["exact_B1_Q4cont"]={"P18":p_both,"alloc":{f"{a}+{b}":float(v) for (a,b),v in sorted(alloc.items())},
        "note":"FD004 n=5 uses Q4 continuation reject f>=4 (valid); not mild redraw"}

    # B1 variant: FD004 always mild weights from start (need TI at n=3,4 mild)
    print("check mild n3/n4 for B1-mild...", flush=True)

    out["elapsed_sec"]=round(time.time()-t0,1)
    outp=Path(__file__).with_name("probe_exact_powers_15a.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({
        "S1_Q4":out["exact_S1_Q4"],
        "S1_bestg":out["exact_S1_bestg"],
        "A1":out["exact_A1"],
        "B1":out["exact_B1_Q4cont"],
        "best_g":best,
        "FD004_n5":fd4,
        "elapsed":out["elapsed_sec"],
    }, indent=2, ensure_ascii=False))
    print("WROTE", outp)

if __name__=="__main__":
    main()
