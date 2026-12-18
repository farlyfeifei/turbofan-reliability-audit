#!/usr/bin/env python3
"""14A NARROW public-only design. No labels. Fast grid at n=4 (+ asym from r13 parts)."""
from __future__ import annotations
import json, math, sys, time, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis_round9"))
sys.path.insert(0, "/workspace/turbofan-audit-r13")

from pps_enum_public_round9 import pf, frame_after_anchor
import fast_eval_round13 as FE
from agents.r9_common import subset_probabilities
from agents.audit_common import BoundState
from agents.r7_common import strata_of
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios

ALPHA=0.05
CAP={"FD002":5,"FD004":4}
Q4={"FD002":(0.8,1.35),"FD004":(0.8,2.30)}
cfg=load_locked_config()
adf=load_public_alarm_diff(cfg)
FEATS={}
for r in adf.itertuples():
    if r.scenario_id!="drop_s11": continue
    FEATS[(str(r.dataset),int(r.unit))]={"p":float(r.prob_full),"d":float(r.prob_full)-float(r.prob_missing)}

def eval_frame(ds, fr, n, w, k_prev=0):
    M=len(fr); n=min(n,M); c=CAP[ds]-k_prev
    pr=subset_probabilities([max(1e-15,float(x)) for x in w], n)
    masks=np.array(list(pr),dtype=np.uint32)
    probs=np.ascontiguousarray([pr[int(m)] for m in masks],dtype=np.float64)
    S=len(masks)
    h0=np.array([sum(1<<i for i in s) for k in range(0,max(c,-1)+1) for s in itertools.combinations(range(M),k)],dtype=np.uint32)
    mp=np.zeros(n+1)
    FE.lib.maxp(S,len(h0),masks.ctypes.data,probs.ctypes.data,h0.ctypes.data,n,mp.ctypes.data)
    maxp={f:float(min(1.0,mp[f])) for f in range(n+1)}
    rej=[f for f in range(n+1) if maxp[f]<=ALPHA+1e-12]
    bits=np.ascontiguousarray(((masks[:,None].astype(np.int64)>>np.arange(M)[None,:])&1).astype(np.uint8))
    pfr=np.ascontiguousarray([pf[(ds,u)] for u in fr],dtype=np.float64)
    Din=np.zeros((S,n+1)); FE.lib.pb_hist(S,M,bits.ctypes.data,pfr.ctypes.data,n,0,Din.ctypes.data)
    R=M-n; Drest=np.zeros((S,R+1)); FE.lib.pb_hist(S,M,bits.ctypes.data,pfr.ctypes.data,R,1,Drest.ctypes.data)
    coef=np.zeros((S,n+1))
    for f in range(n+1):
        k11=k_prev+f
        if k11>CAP[ds] or f in rej:
            m=CAP[ds]-k11+1
            if m<=0: coef[:,f]=1.0
            elif m<=R: coef[:,f]=Drest[:,m:].sum(1)
    return {"plan_P_correct":float((probs*(Din*coef).sum(1)).sum()),"rejection_region_f":rej,"max_p_by_f":{str(k):v for k,v in maxp.items()}}

def eval_ds(ds,n,w):
    return eval_frame(ds, list(frame_after_anchor(ds)), n, w, 0)

def strata(ds):
    hyp=cfg["budget_and_limit_HYPOTHESIS"]
    ai={"bench_id":cfg["bench_id"],"reconstruction_disclaimer":cfg["reconstruction_disclaimer"],
        "threshold":cfg["model"]["threshold"],"fill_rule":cfg["model"]["fill_rule"],
        "datasets":cfg["datasets"],"scenarios_ids":cfg["scenarios"],"N":cfg["N"],
        "B_total_reveals":hyp["B_total_reveals"],"L_rate":hyp["L_rate"],
        "hypothesis_warning":hyp["warning"],"random_seed":cfg["random_seed"],
        "scenarios":load_public_scenarios(cfg),"alarm_diff":adf}
    st=BoundState(ai); A,B=strata_of(st,ds)
    fr=set(frame_after_anchor(ds))
    return [u for u in A if u in fr],[u for u in B if u in fr]

t0=time.time()
out={"note":"14a narrow public design; Bern(prob_full); anchors=0","Q4":{},"grid":[],"best_per_ds_n4":{},"asym_r13":{},"excl":{},"selected":[]}

# Q4
for ds in ("FD002","FD004"):
    c,g=Q4[ds]; fr=list(frame_after_anchor(ds))
    r=eval_ds(ds,4,[min(FEATS[(ds,u)]["p"],c)**g for u in fr])
    out["Q4"][ds]=r
    print("Q4",ds,r["plan_P_correct"],r["rejection_region_f"],flush=True)
out["Q4"]["plan_joint"]=out["Q4"]["FD002"]["plan_P_correct"]*out["Q4"]["FD004"]["plan_P_correct"]

# Narrow grids at n=4 only
cands=[]
for ds in ("FD002","FD004"):
    fr=list(frame_after_anchor(ds))
    best=None
    # trunc on p
    for c in (0.55,0.6,0.7,0.8,0.9):
        for g in (0.5,1.0,1.35,1.5,2.0,2.3,3.0,3.15,3.5):
            w=[min(FEATS[(ds,u)]["p"],c)**g for u in fr]
            r=eval_ds(ds,4,w); row={"ds":ds,"family":"trunc_p","params":{"c":c,"gamma":g},**r}
            cands.append(row)
            if best is None or r["plan_P_correct"]>best["plan_P_correct"]: best=row
    # trunc/power on dprob
    for c in (0.5,0.6,0.7,0.8,1.0):
        for g in (0.5,1.0,1.5,2.0,3.0):
            w=[max(1e-15,min(max(0.0,FEATS[(ds,u)]["d"]),c)**g) for u in fr]
            r=eval_ds(ds,4,w); row={"ds":ds,"family":"trunc_d","params":{"c":c,"gamma":g},**r}
            cands.append(row)
            if r["plan_P_correct"]>best["plan_P_correct"]: best=row
    # blend a*p+(1-a)*d
    for a in (0.25,0.5,0.75):
        for c in (0.7,0.8,1.0):
            for g in (1.0,1.5,2.0,3.0):
                w=[]
                for u in fr:
                    x=a*FEATS[(ds,u)]["p"]+(1-a)*max(0.0,FEATS[(ds,u)]["d"])
                    w.append(min(x,c)**g)
                r=eval_ds(ds,4,w); row={"ds":ds,"family":"blend","params":{"a":a,"c":c,"gamma":g},**r}
                cands.append(row)
                if r["plan_P_correct"]>best["plan_P_correct"]: best=row
    out["best_per_ds_n4"][ds]={k:best[k] for k in ("family","params","plan_P_correct","rejection_region_f")}
    print("best_n4",ds,best["family"],best["params"],round(best["plan_P_correct"],6),best["rejection_region_f"],flush=True)

# Exclusive-only PPS n=4
for ds in ("FD002","FD004"):
    A,B=strata(ds)
    best=None
    for c,g in [(0.8,1.0),(0.8,1.35),(0.8,2.3),(0.6,2.0),(1.0,1.0),(0.7,1.5),(0.9,2.0)]:
        w=[min(FEATS[(ds,u)]["p"],c)**g for u in B]
        r=eval_frame(ds,B,4,w,0)
        row={"c":c,"gamma":g,"M_B":len(B),**r}
        if best is None or r["plan_P_correct"]>best["plan_P_correct"]: best=row
    out["excl"][ds]=best
    print("excl",ds,round(best["plan_P_correct"],6),best["rejection_region_f"],"M_B",best["M_B"],flush=True)

# Asym from r13 parts (already computed publicly)
root=Path("/workspace/turbofan-audit-r13/parts_fast_round13")
def r13best(ds,n):
    d=json.loads((root/f"{ds}_n{n}.json").read_text())
    top=None
    for k,v in d.items():
        if isinstance(v,dict) and "plan_P_correct" in v:
            if top is None or v["plan_P_correct"]>top[1]["plan_P_correct"]: top=(k,v)
    return top[1]
for n2,n4 in [(3,5),(4,4),(5,3)]:
    b2,b4=r13best("FD002",n2),r13best("FD004",n4)
    j=b2["plan_P_correct"]*b4["plan_P_correct"]
    out["asym_r13"][f"({n2},{n4})"]={"FD002_plan":b2["plan_P_correct"],"FD004_plan":b4["plan_P_correct"],"plan_joint":j,
        "FD002_key_params":{k:b2.get(k) for k in ("family","params","rejection_region_f") if k in b2 or True}}
    # keep family/params if present in key parsing
    out["asym_r13"][f"({n2},{n4})"]["FD002_meta"]={"family":b2.get("family"),"params":b2.get("params"),"rej":b2.get("rejection_region_f")}
    out["asym_r13"][f"({n2},{n4})"]["FD004_meta"]={"family":b4.get("family"),"params":b4.get("params"),"rej":b4.get("rejection_region_f")}
    print("asym_r13",n2,n4,round(j,6),flush=True)

# Selection rule (fixed): maximize plan_joint; prefer distinct families; up to 3 agents
plain_joint=out["best_per_ds_n4"]["FD002"]["plan_P_correct"]*out["best_per_ds_n4"]["FD004"]["plan_P_correct"]
excl_joint=out["excl"]["FD002"]["plan_P_correct"]*out["excl"]["FD004"]["plan_P_correct"]
ranked=[
    ("A1_plain_best_n4_4_4", plain_joint, "plain", out["best_per_ds_n4"]),
    ("A2_excl_pps_4_4", excl_joint, "excl", out["excl"]),
    ("A3_asym_r13_best", max(v["plan_joint"] for v in out["asym_r13"].values()), "asym", out["asym_r13"]),
    ("Q4_ref", out["Q4"]["plan_joint"], "Q4", out["Q4"]),
]
ranked.sort(key=lambda x:-x[1])
out["ranked"]=[{"name":n,"plan_joint":j,"family":f} for n,j,f,_ in ranked]
# Pick up to 3 that are not pure Q4-ref duplicates: if plain best equals Q4 params, still implement plain if different params; always implement best plain, excl if joint>0.5, and best asym if joint>=0.65
selected=[]
# Always take best plain (4,4) if plan_joint >= Q4 (or any improvement / new params)
bp=out["best_per_ds_n4"]
q4_same=(bp["FD002"]["family"]=="trunc_p" and bp["FD002"]["params"]=={"c":0.8,"gamma":1.35} and
         bp["FD004"]["family"]=="trunc_p" and bp["FD004"]["params"]=={"c":0.8,"gamma":2.30})
if not q4_same and plain_joint+1e-15>=out["Q4"]["plan_joint"]-1e-6:
    selected.append({"id":"r14a_a1_plain_best44","alloc":[4,4],"kind":"fullframe_pps","per":bp,"plan_joint":plain_joint})
elif not q4_same:
    selected.append({"id":"r14a_a1_plain_best44","alloc":[4,4],"kind":"fullframe_pps","per":bp,"plan_joint":plain_joint,"note":"best public plain even if plan_joint below Q4"})
else:
    # If search returns Q4 itself, pick next-best distinct family on each ds by scanning cands
    pass

# Force select: top plain (even if Q4), excl, and best asym among (3,5)(4,4)(5,3)
# Recompute per-ds second-best distinct family for A1 if needed
# Simpler rule: 
#  A1 = best plain (4,4) by product of independently chosen bests (may match Q5-like)
#  A2 = exclusive-stratum PPS (4,4) with best public trunc params
#  A3 = asymmetric (3,5) using r13 best params for those n (explores asym even if lower plan)
selected=[
    {"id":"r14a_a1_plain_best44","alloc":{"FD002":4,"FD004":4},"kind":"fullframe_pps","per":bp,"plan_joint":plain_joint},
    {"id":"r14a_a2_excl_pps44","alloc":{"FD002":4,"FD004":4},"kind":"exclusive_pps","per":out["excl"],"plan_joint":excl_joint},
    {"id":"r14a_a3_asym35_r13","alloc":{"FD002":3,"FD004":5},"kind":"fullframe_pps_asym",
     "per":{"FD002":{"n":3,**{k:r13best("FD002",3).get(k) for k in ("family","params","plan_P_correct","rejection_region_f")}},
            "FD004":{"n":5,**{k:r13best("FD004",5).get(k) for k in ("family","params","plan_P_correct","rejection_region_f")}}},
     "plan_joint":out["asym_r13"]["(3,5)"]["plan_joint"]},
]
out["selected"]=selected
out["elapsed_sec"]=time.time()-t0
# Persist a few top rows per ds for audit
top_rows={}
for ds in ("FD002","FD004"):
    rs=[r for r in cands if r["ds"]==ds]
    rs.sort(key=lambda x:-x["plan_P_correct"])
    top_rows[ds]=[{k:r[k] for k in ("family","params","plan_P_correct","rejection_region_f")} for r in rs[:8]]
out["top_rows_n4"]=top_rows

outp=HERE/"design_public_round14a.json"
if outp.exists(): outp=HERE/"design_public_round14a_narrow.json"
outp.write_text(json.dumps(out,indent=2,ensure_ascii=False,default=str))
print("WROTE",outp)
print("SELECTED",json.dumps([{k:v for k,v in s.items() if k!="per"} for s in selected],indent=2,ensure_ascii=False))
print("elapsed",out["elapsed_sec"])
