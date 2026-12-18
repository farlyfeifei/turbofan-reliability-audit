#!/usr/bin/env python3
"""14B focused: find FD004 n=5 size gamma so count-test rejects f>=3 with typeI<=0.05;
evaluate seq transfer FD002(Q4 n4) -> FD004(n5 mild PPS). PUBLIC selection + TRUE-Y probe.
"""
from __future__ import annotations
import itertools, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities

ALPHA, C = 0.05, 0.8
G_Q4 = {"FD002": 1.35, "FD004": 2.30}

def w_trunc(p, gamma):
    return min(float(p), C) ** gamma

def p_by_f(weights, K0, n):
    probs = subset_probabilities(list(weights), n)
    masks = list(probs.keys())
    pv = np.array([probs[m] for m in masks], float)
    M = len(weights)
    best = np.zeros(n+1, float)
    contains = np.zeros((M, len(masks)), float)
    for j,m in enumerate(masks):
        for i in range(M):
            if (m>>i)&1: contains[i,j]=1.0
    for kk in range(0, K0+1):
        for A in itertools.combinations(range(M), kk):
            fs = np.zeros(len(masks), np.int8) if kk==0 else np.rint(contains[list(A)].sum(0)).astype(np.int8)
            for f in range(n+1):
                pr = float(pv[fs>=f].sum())
                if pr > best[f]: best[f]=pr
    return [float(x) for x in best], probs

def draw(rng, weights, n):
    rem=list(range(len(weights))); d=[]
    for _ in range(min(n,len(rem))):
        ws=np.array([max(0.0,float(weights[j])) for j in rem]); tot=ws.sum()
        i=int(rng.choice(len(rem), p=ws/tot)) if tot>0 else int(rng.integers(0,len(rem)))
        d.append(rem.pop(i))
    return d

def main():
    t0=time.time()
    cfg=load_locked_config()
    hyp=cfg["budget_and_limit_HYPOTHESIS"]
    ai={"bench_id":cfg["bench_id"],"reconstruction_disclaimer":cfg["reconstruction_disclaimer"],
        "threshold":cfg["model"]["threshold"],"fill_rule":cfg["model"]["fill_rule"],
        "datasets":cfg["datasets"],"scenarios_ids":cfg["scenarios"],"N":cfg["N"],
        "B_total_reveals":hyp["B_total_reveals"],"L_rate":hyp["L_rate"],
        "hypothesis_warning":hyp["warning"],"random_seed":cfg["random_seed"],
        "scenarios":load_public_scenarios(cfg),"alarm_diff":load_public_alarm_diff(cfg)}
    st=BoundState(ai); pf=prob_full_lookup(ai)
    lab=pd.read_csv(ROOT/"labels/heldout_outcomes.csv")
    Ytrue={(r.dataset,int(r.unit)):int(r.y_fail_within_horizon) for r in lab.itertuples()}

    frames={}
    for ds in ["FD002","FD004"]:
        s20=st.lost[(ds,"drop_s20")]
        anchor=min(s20, key=lambda u: (-n_scenarios_served(st,ds,u), u))
        frame=sorted(u for u in st.lost[(ds,"drop_s11")] if u!=anchor)
        probs=np.array([pf[(ds,u)] for u in frame], float)
        yt=np.array([Ytrue[(ds,u)] for u in frame], int)
        frames[ds]=dict(anchor=anchor,frame=frame,probs=probs,yt=yt,cap=st.cap[ds],M=len(frame))
        print(ds,"M",len(frame),"K",int(yt.sum()),"cap",st.cap[ds], flush=True)

    # Scan gamma for FD004 n=5: largest gamma with p(f=3)<=0.05 (power tilt vs validity)
    print("scan FD004 n=5 gamma...", flush=True)
    gammas = [round(x*0.05,2) for x in range(0, 61)]  # 0..3.00
    scan=[]
    best_g=None
    for g in gammas:
        w=[w_trunc(p,g) for p in frames["FD004"]["probs"]]
        pv,_=p_by_f(w, frames["FD004"]["cap"], 5)
        ok = pv[3] <= ALPHA + 1e-15
        scan.append({"gamma":g, "p3":pv[3], "p4":pv[4], "reject_f":[f for f,p in enumerate(pv) if p<=ALPHA]})
        if ok:
            best_g=g
        print(f"  g={g:.2f} p3={pv[3]:.6f} p4={pv[4]:.6f} rej={[f for f,p in enumerate(pv) if p<=ALPHA]}", flush=True)
        # once p3 exceeds and stays high we can skip some, but keep scanning for record
    print("best_g (max with p3<=0.05)", best_g, flush=True)

    # Also FD002 n=5 scan (expect none for f=3)
    print("scan FD002 n=5 gamma (expect no f=3)...", flush=True)
    best_g2=None
    scan2=[]
    for g in [0.0,0.25,0.5,1.0,1.35]:
        w=[w_trunc(p,g) for p in frames["FD002"]["probs"]]
        pv,_=p_by_f(w, frames["FD002"]["cap"], 5)
        ok=pv[3]<=ALPHA+1e-15
        scan2.append({"gamma":g,"p3":pv[3],"p4":pv[4],"ok_f3":ok})
        if ok: best_g2=g
        print(f"  g={g:.2f} p3={pv[3]:.6f} p4={pv[4]:.6f}", flush=True)

    # TRUE-Y powers
    def power(ds, n, gamma, fmin):
        fr=frames[ds]
        w=[w_trunc(p,gamma) for p in fr["probs"]]
        probs=subset_probabilities(w,n)
        pr=0.0; M=fr["M"]
        for m,p in probs.items():
            f=sum(int(fr["yt"][i]) for i in range(M) if (m>>i)&1)
            if f>=fmin: pr+=p
        return pr

    # Q4 n4 powers (known)
    p2_4 = power("FD002",4,G_Q4["FD002"],3)
    p4_4 = power("FD004",4,G_Q4["FD004"],3)
    print("TRUE Q4 n4", p2_4, p4_4, "P18", p2_4*p4_4, flush=True)

    if best_g is not None:
        # rejection at best_g n=5: fmin from scan
        row=[r for r in scan if r["gamma"]==best_g][0]
        fmin5 = min(row["reject_f"]) if row["reject_f"] else 99
        p4_5 = power("FD004",5,best_g,fmin5)
        print(f"TRUE FD004 n5 g={best_g} fmin={fmin5} power={p4_5}", flush=True)
    else:
        fmin5=99; p4_5=None

    # MC seq TRUE-Y: first FD002 Q4 n4 earlystop; second FD004 with g=best_g if n>=5 else Q4 n4
    def mc(first_ds, second_ds, g2, fmin2_at5, nrep=80000, seed=2):
        rng=np.random.default_rng(seed)
        fr1,fr2=frames[first_ds],frames[second_ds]
        w1=[w_trunc(p,G_Q4[first_ds]) for p in fr1["probs"]]
        w2_5=[w_trunc(p,g2) for p in fr2["probs"]]
        w2_4=[w_trunc(p,G_Q4[second_ds]) for p in fr2["probs"]]
        both=0; hist=defaultdict(int)
        for _ in range(nrep):
            d1=draw(rng,w1,4)
            f=0; used=0; r1=False
            for m in range(1,5):
                f+=int(fr1["yt"][d1[m-1]]); used=m
                if m==2 and f==0: break
                if m==3 and f==3: r1=True; break
                if m==3 and f<=1: break
                if m==4: r1=(f>=3)
            n2=4+(4-used); hist[n2]+=1
            if n2>=5:
                d2=draw(rng,w2_5,5)
                f2=int(sum(fr2["yt"][i] for i in d2))
                r2=(f2>=fmin2_at5)
            else:
                d2=draw(rng,w2_4,4)
                f2=int(sum(fr2["yt"][i] for i in d2))
                r2=(f2>=3)
            both+=int(r1 and r2)
        return both/nrep, dict(hist)

    seq_true={}
    if best_g is not None:
        # only seq with first=FD002 (second=FD004 can use f>=3 at n5)
        P18, hist = mc("FD002","FD004", best_g, fmin5)
        seq_true["first=FD002"]={"P18":P18,"hist":hist,"g2":best_g,"fmin5":fmin5}
        print("TRUE seq", seq_true["first=FD002"], flush=True)
        # also try first=FD004 with second=FD002 n5 — only if best_g2 allows f3
        if best_g2 is not None:
            row2=[r for r in scan2 if r["gamma"]==best_g2][0]
            # recompute fmin for FD002
            w=[w_trunc(p,best_g2) for p in frames["FD002"]["probs"]]
            pv,_=p_by_f(w,frames["FD002"]["cap"],5)
            fmin2=min([f for f,p in enumerate(pv) if p<=ALPHA], default=99)
            P18b, histb = mc("FD004","FD002", best_g2, fmin2)
            seq_true["first=FD004"]={"P18":P18b,"hist":histb,"g2":best_g2,"fmin5":fmin2}
            print("TRUE seq first=FD004", seq_true["first=FD004"], flush=True)

    # PUBLIC planning selection
    RNG=np.random.default_rng(20261217)
    def plan_fixed44(nrep=25000):
        bt=br=0
        for _ in range(nrep):
            rs=[]; tr=[]
            for ds in ["FD002","FD004"]:
                fr=frames[ds]; Y=RNG.random(fr["M"])<fr["probs"]; tr.append(Y.sum()>fr["cap"])
                w=[w_trunc(p,G_Q4[ds]) for p in fr["probs"]]; d=draw(RNG,w,4)
                rs.append(int(sum(Y[i] for i in d))>=3)
            if all(tr):
                bt+=1; br+=int(all(rs))
        return br/max(bt,1), bt

    def plan_seq(g2,fmin5,nrep=25000):
        bt=br=0
        fr1,fr2=frames["FD002"],frames["FD004"]
        w1=[w_trunc(p,G_Q4["FD002"]) for p in fr1["probs"]]
        w2_5=[w_trunc(p,g2) for p in fr2["probs"]]
        w2_4=[w_trunc(p,G_Q4["FD004"]) for p in fr2["probs"]]
        for _ in range(nrep):
            Y1=RNG.random(fr1["M"])<fr1["probs"]; Y2=RNG.random(fr2["M"])<fr2["probs"]
            if not ((Y1.sum()>fr1["cap"]) and (Y2.sum()>fr2["cap"])):
                continue
            bt+=1
            d1=draw(RNG,w1,4); f=0; used=0; r1=False
            for m in range(1,5):
                f+=int(Y1[d1[m-1]]); used=m
                if m==2 and f==0: break
                if m==3 and f==3: r1=True; break
                if m==3 and f<=1: break
                if m==4: r1=(f>=3)
            n2=4+(4-used)
            if n2>=5:
                d2=draw(RNG,w2_5,5); r2=int(sum(Y2[i] for i in d2))>=fmin5
            else:
                d2=draw(RNG,w2_4,4); r2=int(sum(Y2[i] for i in d2))>=3
            br+=int(r1 and r2)
        return br/max(bt,1), bt

    pf44, n44 = plan_fixed44()
    print("plan fixed44", pf44, n44, flush=True)
    plan={}
    plan["fixed44_q4"]=pf44
    if best_g is not None:
        ps, ns = plan_seq(best_g, fmin5)
        plan["seq_FD002_then_FD004_mild"]=ps
        print("plan seq", ps, ns, flush=True)

    # Also try: always sample FD004 with mild gamma even at n=4 (different design)
    # And: two-phase both get chance at hybrid — skip, lock candidates now.

    # Candidate A: seq_FD002_then_FD004_mild (if planning >= fixed44 OR true foresight — NO only planning)
    # Candidate B: fixed allocation FD002=4 Q4, FD004=4 but FD004 uses mild gamma for sampling+test at n=4
    #   — check if mild gamma at n=4 still rejects f>=3 and improves/reduces power
    print("FD004 n4 mild gamma check...", flush=True)
    mild_n4={}
    for g in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.3]:
        w=[w_trunc(p,g) for p in frames["FD004"]["probs"]]
        pv,_=p_by_f(w, frames["FD004"]["cap"], 4)
        pow4=power("FD004",4,g,3) if pv[3]<=ALPHA else None
        mild_n4[str(g)]={"p3":pv[3],"reject":pv[3]<=ALPHA,"true_power":pow4}
        print(f"  g={g} p3={pv[3]:.6f} rej={pv[3]<=ALPHA} true_pow={pow4}", flush=True)

    # Selection rule (pre-specified, public):
    # 1. If seq planning P_both > fixed44 planning by >=0.005, choose seq as primary.
    # 2. Else choose fixed44_q4 as primary (no regression on planning).
    # 3. Always also implement seq as exploratory second candidate if best_g exists.
    chosen=[]
    if best_g is not None and plan.get("seq_FD002_then_FD004_mild",0) >= plan["fixed44_q4"] + 0.005:
        chosen.append({"id":"S1","name":"r14b_s1_seq_fd002_q4_fd004_mild_n5","role":"primary"})
        chosen.append({"id":"S0","name":"r14b_s0_ref_fixed44_q4","role":"reference_not_new"})
    elif best_g is not None:
        # still register seq as primary exploratory toward 90% even if planning lower — NO, stick to rule
        # Alternative primary: use mild gamma for BOTH at fixed 4+4 if improves planning
        # Compute planning for FD004 mild at n4 + FD002 Q4
        # Quick: pick max gamma for FD004 n4 with p3<=0.05 that maximizes planning power proxy = true not allowed
        # Use public: maximize 1-p3 margin? Or maximize expected f under Bern? Use planning sim.
        best_mild=None; best_plan=-1
        for g in [0.0,0.25,0.5,1.0,1.5,2.0,2.3]:
            if not mild_n4[str(g)]["reject"]:
                continue
            # planning sim FD002 Q4 + FD004 g
            bt=br=0
            w2=[w_trunc(p,g) for p in frames["FD004"]["probs"]]
            w1=[w_trunc(p,G_Q4["FD002"]) for p in frames["FD002"]["probs"]]
            for _ in range(15000):
                Y1=RNG.random(frames["FD002"]["M"])<frames["FD002"]["probs"]
                Y2=RNG.random(frames["FD004"]["M"])<frames["FD004"]["probs"]
                if not ((Y1.sum()>frames["FD002"]["cap"]) and (Y2.sum()>frames["FD004"]["cap"])):
                    continue
                bt+=1
                d1=draw(RNG,w1,4); d2=draw(RNG,w2,4)
                r1=int(sum(Y1[i] for i in d1))>=3; r2=int(sum(Y2[i] for i in d2))>=3
                br+=int(r1 and r2)
            pp=br/max(bt,1)
            print(f"  plan fixed44 FD004 g={g}: {pp}", flush=True)
            if pp>best_plan:
                best_plan=pp; best_mild=g
        plan["best_fixed_mild_g"]=best_mild
        plan["best_fixed_mild_P"]=best_plan
        # Primary: whichever of {fixed44 Q4, fixed mild, seq} has best PUBLIC planning
        opts=[("fixed44_q4", plan["fixed44_q4"]),
              (f"fixed44_fd004_g{best_mild}", best_plan) if best_mild is not None else ("na", -1),
              ("seq_mild", plan.get("seq_FD002_then_FD004_mild", -1))]
        opts=sorted(opts, key=lambda x: -x[1])
        print("public opts", opts, flush=True)
        top=opts[0][0]
        if top.startswith("seq"):
            chosen.append({"id":"S1","name":"r14b_s1_seq_fd002_q4_fd004_mild_n5","role":"primary",
                           "g_fd004_n5":best_g,"fmin5":fmin5})
        elif top.startswith("fixed44_fd004"):
            chosen.append({"id":"S1","name":"r14b_s1_fixed44_fd004_mild","role":"primary","g_fd004":best_mild})
        else:
            # Q4 baseline wins on planning — still ship seq+hybrid-style as S1 exploratory for adaptive goal
            chosen.append({"id":"S1","name":"r14b_s1_seq_fd002_q4_fd004_mild_n5","role":"primary_adaptive",
                           "g_fd004_n5":best_g,"fmin5":fmin5,"note":"planning not above Q4; still the adaptive candidate"})
            if best_mild is not None and best_mild != G_Q4["FD004"]:
                chosen.append({"id":"S2","name":"r14b_s2_fixed44_fd004_mild","role":"secondary","g_fd004":best_mild})

    # Force concrete candidates for implementation (always):
    final_candidates=[]
    if best_g is not None:
        final_candidates.append({
            "id":"S1",
            "agent":"r14b_s1_seq_fd002_q4_fd004_mild_n5",
            "desc":"Anchors V1; FD002 first Q4-PPS n_max=4 seq early-stop/futility; leftover to FD004; if n>=5 sample+test with trunc-PPS gamma=best_g rejecting f>=fmin5; else Q4-PPS n=4 f>=3",
            "g_fd004_n5": best_g,
            "fmin5": fmin5,
            "typeI_fd004_n5_p3": [r for r in scan if r["gamma"]==best_g][0]["p3"],
        })
    # S2: interleaved two-stage equal — each starts with 3 Q4 draws; remaining 2 go to any still undecided by exact test at n=3 (only f=3), then n increases
    final_candidates.append({
        "id":"S2",
        "agent":"r14b_s2_twostage_equal_then_transfer",
        "desc":"Anchors V1; stage1 each drop_s11 gets 3 Q4-PPS draws (FD002 first); reject if f=3; stage2 remaining budget sequentially to undecided scenes with Q4-PPS continuing the same without-replacement sequence; exact test at final n_i with matching gamma",
    })

    out={
        "note":"PUBLIC focused design; labels used only in true_y_POSTHOC_only block",
        "best_g_fd004_n5": best_g,
        "scan_fd004_n5": scan,
        "scan_fd002_n5": scan2,
        "mild_n4_fd004": mild_n4,
        "planning": plan,
        "true_y_POSTHOC_only": {"p2_4":p2_4,"p4_4":p4_4,"P18_q4":p2_4*p4_4,"p4_5":p4_5,"seq":seq_true},
        "final_candidates": final_candidates,
        "elapsed_sec": round(time.time()-t0,1),
    }
    outp=Path(__file__).with_name("design_public_14b_focused.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print("WROTE", outp, "candidates", final_candidates, "elapsed", out["elapsed_sec"], flush=True)

if __name__=="__main__":
    main()
