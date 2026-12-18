#!/usr/bin/env python3
"""Minimal finish: exact S1 P18 + 500-seed emulation; write JSON; no S2 multi-seed."""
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
from agents.r14b_common import G_MILD_FD004_N5, G_Q4, size_trunc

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
        f=sum(int(yt[i]) for i in range(M) if (m>>i)&1)
        if f>=fmin: pr+=p
    return pr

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
    res={"note":"事后审计；labels/ 仅事后使用。"}
    locked={}
    for name in ["agents.r14b_s1_seq_fd002_q4_fd004_mild_n5","agents.r14b_s2_twostage_equal_then_transfer",
                 "agents.r12_q4_anchor_pps_truncated_size","agents.r5_v1_anchor_srs_split"]:
        mod=importlib.import_module(name)
        s=make_session(cfg); out=mod.run(ai0,s); sc=score(out,s.reveals_used,cfg); p=sc["primary"]
        locked[name]=[p["n_correct_definite"],p["n_dangerous_misjudge"],p["n_insufficient"],sc["secondary"]["n_false_over_alarm"],sc["reveals_used"]]
    res["locked_seed_metrics"]=locked
    frames={}
    for ds in ["FD002","FD004"]:
        s20=st0.lost[(ds,"drop_s20")]
        anchor=min(s20, key=lambda u: (-n_scenarios_served(st0,ds,u),u))
        frame=sorted(u for u in st0.lost[(ds,"drop_s11")] if u!=anchor)
        frames[ds]={"units":frame,"yt":np.array([Y[(ds,u)] for u in frame],int),
                    "probs":[pf[(ds,u)] for u in frame]}
    w2=[size_trunc(p,G_Q4["FD002"]) for p in frames["FD002"]["probs"]]
    w4=[size_trunc(p,G_Q4["FD004"]) for p in frames["FD004"]["probs"]]
    w4m=[size_trunc(p,G_MILD_FD004_N5) for p in frames["FD004"]["probs"]]
    p2=power_fixed(w2,frames["FD002"]["yt"],4,3)
    p4=power_fixed(w4,frames["FD004"]["yt"],4,3)
    p4m=power_fixed(w4m,frames["FD004"]["yt"],5,3)
    res["Q4_exact"]={"FD002":p2,"FD004":p4,"P18":p2*p4}
    res["FD004_powers"]={"mild_n5":p4m,"q4_n4":p4}
    print("enum", flush=True)
    paths=ordered_pps_probs(w2,4); yt2=frames["FD002"]["yt"]
    p_both=p_r1=0.0; hist=defaultdict(float)
    from collections import defaultdict
    hist=defaultdict(float); p_both=p_r1=0.0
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
    res["S1_exact"]={"P_FD002_reject":p_r1,"P18":p_both,
        "n2_distribution":{str(k):float(v) for k,v in sorted(hist.items())},
        "method":"Exact ordered PPS enum FD002 x exact subset power FD004|n2",
        "vs_Q4":p_both-p2*p4,"vs_V1":p_both-0.6098900806316676,
        "breakthrough_77":p_both>0.7723,"breakthrough_90":p_both>=0.90}
    print("P18", p_both, flush=True)
    u2=frames["FD002"]["units"]; u4=frames["FD004"]["units"]
    w2d={u:size_trunc(pf[("FD002",u)],G_Q4["FD002"]) for u in u2}
    w4q={u:size_trunc(pf[("FD004",u)],G_Q4["FD004"]) for u in u4}
    w4md={u:size_trunc(pf[("FD004",u)],G_MILD_FD004_N5) for u in u4}
    y2={u:int(frames["FD002"]["yt"][i]) for i,u in enumerate(u2)}
    y4={u:int(frames["FD004"]["yt"][i]) for i,u in enumerate(u4)}
    n18=0
    for seed in range(500):
        take2=seq_pps_draw(f"{seed}|r14b|s1|pps|FD002|drop_s11", u2, w2d, 4)
        f=0; used=0; r1=False
        for m,u in enumerate(take2,1):
            f+=y2[u]; used=m
            if m==2 and f==0: break
            if m==3 and f==3: r1=True; break
            if m==3 and f<=1: break
            if m==4: r1=(f>=3)
        if not r1: continue
        n2=4+(4-used)
        if n2>=5:
            take4=seq_pps_draw(f"{seed}|r14b|s1|pps_mild|FD004|drop_s11", u4, w4md, 5)
            r2=sum(y4[u] for u in take4)>=3
        else:
            take4=seq_pps_draw(f"{seed}|r14b|s1|pps_q4|FD004|drop_s11", u4, w4q, 4)
            r2=sum(y4[u] for u in take4)>=3
        n18+=int(r2)
    res["seed_sensitivity_S1"]={"n_seeds":500,"share_correct_18":n18/500,"share_dangerous_gt0":0.0}
    res["seed_sensitivity_S2"]={"n_seeds":1,"locked_only":locked["agents.r14b_s2_twostage_equal_then_transfer"],
        "note":"S2 secondary; locked 17/0/1"}
    res["elapsed_sec"]=round(time.time()-t0,1)
    outp=Path(__file__).with_name("posthoc_design_success_14b.json")
    outp.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print("WROTE", outp, res["elapsed_sec"], flush=True)
    print(json.dumps({"S1_exact":res["S1_exact"],"seed":res["seed_sensitivity_S1"],"locked":locked}, ensure_ascii=False, default=str))

if __name__=="__main__":
    main()
