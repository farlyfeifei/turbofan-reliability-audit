#!/usr/bin/env python3
"""Exact max TypeI for R16A A1/A2 frozen designs."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).parent)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup
from agents.r16a_common import C2,G2,C45,G45,C44,G44,T_STAR_FD002_N4_INV_W,T_STAR_FD004_N4_INV_W,size_trunc
from lib16a import ALPHA, CAP, build_table, max_typeI_count, max_typeI_enrich

def frame(ds, st, pf):
    s20=st.lost[(ds,"drop_s20")]
    anchor=min(s20, key=lambda u: (-n_scenarios_served(st,ds,u), u))
    fr=sorted(u for u in st.lost[(ds,"drop_s11")] if u!=anchor)
    return fr, [pf[(ds,u)] for u in fr]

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
    fr2,p2=frame("FD002",st,pf); fr4,p4=frame("FD004",st,pf)
    w2=[size_trunc(p,G2,C2) for p in p2]
    w45=[size_trunc(p,G45,C45) for p in p4]
    w44=[size_trunc(p,G44,C44) for p in p4]
    tab2=build_table(w2,4); tab45=build_table(w45,5); tab44=build_table(w44,4)
    ti2=max_typeI_count(tab2,5,3)
    ti45=max_typeI_count(tab45,4,3)
    ti44=max_typeI_count(tab44,4,3)
    sc2=[1.0/max(w,1e-15) for w in w2]
    sc4=[1.0/max(w,1e-15) for w in w44]
    ti2e=max_typeI_enrich(tab2,5,sc2,T_STAR_FD002_N4_INV_W)
    ti44e=max_typeI_enrich(tab44,4,sc4,T_STAR_FD004_N4_INV_W)
    # n=3 branch
    tab43=build_table(w44,3); ti43=max_typeI_count(tab43,4,3)
    checks={
        "FD002_n4_count": ti2<=ALPHA+1e-12,
        "FD004_n5_count": ti45<=ALPHA+1e-12,
        "FD004_n4_count": ti44<=ALPHA+1e-12,
        "FD004_n3_count": ti43<=ALPHA+1e-12,
        "FD002_n4_enrich": ti2e<=ALPHA+1e-12,
        "FD004_n4_enrich": ti44e<=ALPHA+1e-12,
    }
    out={
        "note":"Exact max TypeI under H0:|K|<=cap; k_prev=0",
        "alpha":ALPHA,
        "params":{"C2":C2,"G2":G2,"C45":C45,"G45":G45,"C44":C44,"G44":G44,
                  "T2":T_STAR_FD002_N4_INV_W,"T44":T_STAR_FD004_N4_INV_W},
        "FD002_n4_Qopt":{"typeI_count_fge3":ti2,"enrich_inv_w_typeI":ti2e},
        "FD004_n5_opt":{"typeI_count_fge3":ti45},
        "FD004_n4_opt":{"typeI_count_fge3":ti44,"enrich_inv_w_typeI":ti44e},
        "FD004_n3_opt":{"typeI_count_fge3":ti43},
        "checks":checks,
        "all_pass":all(checks.values()),
        "elapsed_sec":round(time.time()-t0,2),
    }
    Path(__file__).with_name("typeI_exact_16a.json").write_text(json.dumps(out,indent=2))
    print(json.dumps({"all_pass":out["all_pass"],"checks":checks,"ti":{k:out[k] for k in out if k.startswith("FD")}},default=str))

if __name__=="__main__":
    main()
