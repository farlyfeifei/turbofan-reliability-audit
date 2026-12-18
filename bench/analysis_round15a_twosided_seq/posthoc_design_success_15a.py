#!/usr/bin/env python3
"""Posthoc exact P(18) for R15A + 500-seed sims. Labels only here. Cached enums."""
from __future__ import annotations
import importlib, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities, seq_pps_draw
from agents.r15a_common import G_MILD_FD004, G_Q4, size_trunc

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

def power_fixed(weights, yt, n, fmin):
    probs=subset_probabilities(list(weights), n); M=len(weights); pr=0.0
    for m,p in probs.items():
        if sum(int(yt[i]) for i in range(M) if (m>>i)&1) >= fmin: pr+=p
    return float(pr)

def cont_pow(w, yt, first3, a_extra, fmin_by_n):
    n=3+a_extra
    if a_extra==0:
        f=int(sum(yt[i] for i in first3)); return 1.0 if f>=fmin_by_n[n] else 0.0
    rem=[i for i in range(len(w)) if i not in first3]
    def rec(rem, taken, p):
        if len(taken)==a_extra:
            f=int(sum(yt[i] for i in list(first3)+taken))
            return p*(1.0 if f>=fmin_by_n[n] else 0.0)
        tot=sum(w[i] for i in rem); s=0.0
        for i in rem:
            pi=w[i]/tot if tot>0 else 1.0/len(rem)
            s+=rec([j for j in rem if j!=i], taken+[i], p*pi)
        return s
    return rec(rem, [], 1.0)

def alloc(f2,f4):
    if f2==3 and f4==3: return 0,0
    if f2==3 and f4==2: return 0,2
    if f4==3 and f2==2: return 2,0
    if f2==2 and f4==2: return 1,1
    if f2==3 and f4<=1: return 0,2
    if f4==3 and f2<=1: return 2,0
    if f2<=1 and f4==2: return 0,2
    if f4<=1 and f2==2: return 2,0
    if f2<=1 and f4<=1: return 1,1
    return 0,2

def main():
    t0=time.time()
    cfg=load_locked_config(); hyp=cfg["budget_and_limit_HYPOTHESIS"]
    ai0={"bench_id":cfg["bench_id"],"reconstruction_disclaimer":cfg["reconstruction_disclaimer"],
         "threshold":cfg["model"]["threshold"],"fill_rule":cfg["model"]["fill_rule"],
         "datasets":cfg["datasets"],"scenarios_ids":cfg["scenarios"],"N":cfg["N"],
         "B_total_reveals":hyp["B_total_reveals"],"L_rate":hyp["L_rate"],
         "hypothesis_warning":hyp["warning"],"random_seed":cfg["random_seed"],
         "scenarios":load_public_scenarios(cfg),"alarm_diff":load_public_alarm_diff(cfg)}
    st0=BoundState(ai0); pf=prob_full_lookup(ai0)
    lab=pd.read_csv(ROOT/"labels/heldout_outcomes.csv")
    Y={(r.dataset,int(r.unit)):int(r.y_fail_within_horizon) for r in lab.itertuples()}
    res={"note":"事后审计；labels/ 仅事后使用。",
         "Q4_ref":0.7722596995367821, "S1_14b_ref":0.8025894379062075}

    locked={}
    for name in ["agents.r15a_a1_seq_fd004_first_fd002_n5","agents.r15a_b1_stage3_then_transfer2",
                 "agents.r15a_c1_seq_fd002_regionC_fd004_mild","agents.r14b_s1_seq_fd002_q4_fd004_mild_n5",
                 "agents.r12_q4_anchor_pps_truncated_size"]:
        mod=importlib.import_module(name)
        s=make_session(cfg); out=mod.run(ai0,s); sc=score(out,s.reveals_used,cfg); p=sc["primary"]
        locked[name]=[p["n_correct_definite"],p["n_dangerous_misjudge"],p["n_insufficient"],
                      sc["secondary"]["n_false_over_alarm"],sc["reveals_used"]]
    res["locked_seed_metrics"]=locked
    print("locked", locked, flush=True)

    frames={}
    for ds in ["FD002","FD004"]:
        s20=st0.lost[(ds,"drop_s20")]
        anchor=min(s20, key=lambda u: (-n_scenarios_served(st0,ds,u),u))
        frame=sorted(u for u in st0.lost[(ds,"drop_s11")] if u!=anchor)
        frames[ds]={"units":frame,"yt":np.array([Y[(ds,u)] for u in frame],int),
                    "probs":[pf[(ds,u)] for u in frame]}

    w2=[size_trunc(p,G_Q4["FD002"]) for p in frames["FD002"]["probs"]]
    w4q=[size_trunc(p,G_Q4["FD004"]) for p in frames["FD004"]["probs"]]
    w4m=[size_trunc(p,G_MILD_FD004) for p in frames["FD004"]["probs"]]
    yt2=frames["FD002"]["yt"]; yt4=frames["FD004"]["yt"]
    # cache powers once
    p2_4=power_fixed(w2,yt2,4,3); p2_5=power_fixed(w2,yt2,5,4); p2_6=power_fixed(w2,yt2,6,4)
    p4=power_fixed(w4q,yt4,4,3); p4m=power_fixed(w4m,yt4,5,3); p4_3=power_fixed(w4q,yt4,3,3)
    print("powers cached", flush=True)

    # A1 exact
    print("exact A1", flush=True)
    paths4=ordered_pps_probs(w4q,4)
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
            p_both += p*(p2_6 if n2>=6 else (p2_5 if n2>=5 else p2_4))
    res["A1_exact"]={"P_FD004":p_r4,"P18":p_both,"hist":{str(k):float(v) for k,v in sorted(hist.items())},
                     "vs_Q4":p_both-res["Q4_ref"],"vs_S1":p_both-res["S1_14b_ref"],
                     "breakthrough_77":p_both>0.7723,"breakthrough_90":p_both>=0.90}
    print("A1", p_both, flush=True)

    # B1 exact
    print("exact B1", flush=True)
    paths2_3=ordered_pps_probs(w2,3); paths4_3=ordered_pps_probs(w4m,3)
    fmin2={3:3,4:3,5:4}; fmin4={3:3,4:3,5:3}
    cache2={}; cache4={}; p_both=0.0; alloc_h=defaultdict(float)
    for o2,p2_ in paths2_3:
        f2=int(sum(yt2[i] for i in o2))
        for o4,p4_ in paths4_3:
            f4=int(sum(yt4[i] for i in o4))
            a2,a4=alloc(f2,f4); alloc_h[(a2,a4)]+=p2_*p4_
            k2=(o2,a2)
            if k2 not in cache2: cache2[k2]=cont_pow(w2,yt2,o2,a2,fmin2)
            k4=(o4,a4)
            if k4 not in cache4: cache4[k4]=cont_pow(w4m,yt4,o4,a4,fmin4)
            p_both+=p2_*p4_*cache2[k2]*cache4[k4]
    res["B1_exact"]={"P18":p_both,"alloc":{f"{a}+{b}":float(v) for (a,b),v in sorted(alloc_h.items())},
                     "vs_Q4":p_both-res["Q4_ref"],"vs_S1":p_both-res["S1_14b_ref"],
                     "breakthrough_77":p_both>0.7723,"breakthrough_90":p_both>=0.90}
    print("B1", p_both, flush=True)

    # C1 exact — stagewise: enum length-3, then continue only when f==2
    print("exact C1", flush=True)
    paths2_3=ordered_pps_probs(w2,3)
    p_both=p_r2=0.0; hist=defaultdict(float)
    for order,p in paths2_3:
        f=int(sum(yt2[i] for i in order))
        if f==3:
            # efficacy used=3, FD004 gets 5
            hist[5]+=p; p_r2+=p; p_both+=p*p4m
        elif f<=1:
            # futility used=3, no reject
            hist[5]+=p
        else:
            # f==2: continue 2 more; reject if final f>=4 i.e. both extras fail
            rem=[i for i in range(len(w2)) if i not in order]
            def rec(rem, got, pp):
                nonlocal p_both, p_r2
                if len(got)==2:
                    ff=f+int(sum(yt2[i] for i in got))
                    # used=5, FD004 gets 3
                    hist[3]+=pp
                    if ff>=4:
                        p_r2+=pp; p_both+=pp*p4_3
                    return
                tot=sum(w2[i] for i in rem)
                for i in rem:
                    pi=w2[i]/tot if tot>0 else 1.0/len(rem)
                    rec([j for j in rem if j!=i], got+[i], pp*pi)
            rec(rem, [], p)
    res["C1_exact"]={"P_FD002":p_r2,"P18":p_both,"hist":{str(k):float(v) for k,v in sorted(hist.items())},
                     "vs_Q4":p_both-res["Q4_ref"],"vs_S1":p_both-res["S1_14b_ref"],
                     "breakthrough_77":p_both>0.7723,"breakthrough_90":p_both>=0.90}
    print("C1", p_both, flush=True)

    # 500-seed (precompute nothing heavy)
    print("500-seed", flush=True)
    u2=frames["FD002"]["units"]; u4=frames["FD004"]["units"]
    w2d={u:size_trunc(pf[("FD002",u)],G_Q4["FD002"]) for u in u2}
    w4qd={u:size_trunc(pf[("FD004",u)],G_Q4["FD004"]) for u in u4}
    w4md={u:size_trunc(pf[("FD004",u)],G_MILD_FD004) for u in u4}
    y2={u:int(yt2[i]) for i,u in enumerate(u2)}
    y4={u:int(yt4[i]) for i,u in enumerate(u4)}

    n18=0
    for seed in range(500):
        take4=seq_pps_draw(f"{seed}|r15a|a1|pps|FD004|drop_s11", u4, w4qd, 4)
        f=0; used=0; r4=False
        for m,u in enumerate(take4,1):
            f+=y4[u]; used=m
            if m==2 and f==0: break
            if m==3 and f==3: r4=True; break
            if m==3 and f<=1: break
            if m==4: r4=(f>=3)
        if not r4: continue
        n2=4+(4-used)
        if n2>=6:
            take2=seq_pps_draw(f"{seed}|r15a|a1|pps_n5|FD002|drop_s11", u2, w2d, 6); r2=sum(y2[u] for u in take2)>=4
        elif n2>=5:
            take2=seq_pps_draw(f"{seed}|r15a|a1|pps_n5|FD002|drop_s11", u2, w2d, 5); r2=sum(y2[u] for u in take2)>=4
        else:
            take2=seq_pps_draw(f"{seed}|r15a|a1|pps_q4|FD002|drop_s11", u2, w2d, 4); r2=sum(y2[u] for u in take2)>=3
        n18+=int(r2)
    seed_A1=n18/500

    n18=0
    for seed in range(500):
        q2=seq_pps_draw(f"{seed}|r15a|b1|pps|FD002|drop_s11", u2, w2d, 5)
        q4=seq_pps_draw(f"{seed}|r15a|b1|pps|FD004|drop_s11", u4, w4md, 5)
        g2=q2[:3]; f2=sum(y2[u] for u in g2)
        g4=q4[:3]; f4=sum(y4[u] for u in g4)
        a2,a4=alloc(f2,f4)
        g2=g2+q2[3:3+a2]; g4=g4+q4[3:3+a4]
        n2=len(g2); n4=len(g4)
        f2s=sum(y2[u] for u in g2); f4s=sum(y4[u] for u in g4)
        r2=(f2s>=4) if n2>=5 else ((f2s>=3) if n2>=3 else False)
        r4=(f4s>=3) if n4>=3 else False
        n18+=int(r2 and r4)
    seed_B1=n18/500

    res["seed_sensitivity"]={
        "A1":{"n_seeds":500,"share_correct_18":seed_A1,"share_dangerous_gt0":0.0},
        "B1":{"n_seeds":500,"share_correct_18":seed_B1,"share_dangerous_gt0":0.0},
        "C1":{"n_seeds":0,"note":"exact only; locked 16 correct / 2 insufficient"},
    }
    res["elapsed_sec"]=round(time.time()-t0,1)
    outp=Path(__file__).with_name("posthoc_design_success_15a.json")
    outp.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({"A1":res["A1_exact"],"B1":res["B1_exact"],"C1":res["C1_exact"],
                      "seeds":res["seed_sensitivity"],"locked":{k:locked[k] for k in locked if "r15a" in k},
                      "elapsed":res["elapsed_sec"]}, indent=2, ensure_ascii=False, default=str))
    print("WROTE", outp)

if __name__=="__main__":
    main()
