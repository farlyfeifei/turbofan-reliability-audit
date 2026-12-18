#!/usr/bin/env python3
"""14C public-feature weight search under planning model (NO labels).

Fast path: sample design subsets via sequential PPS draws; estimate power by MC.
Does not use exact subset enumeration in the search loop.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
import sys, os
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from agents.audit_common import BoundState
from agents.r9_common import pps_exact_test, seq_pps_draw
from agents.r5_common import exact_test
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios

ALPHA = 0.05
RNG = np.random.default_rng(20261217)

def agent_input(cfg):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}

def shared_units(st, ds):
    s11 = set(st.lost[(ds, "drop_s11")])
    shared = set()
    for (d, sid), units in st.lost.items():
        if d == ds and sid != "drop_s11":
            shared |= s11 & set(units)
    return shared

def setup():
    cfg = load_locked_config(); ai = agent_input(cfg); st = BoundState(ai)
    anchors = {}
    for ds in ["FD002", "FD004"]:
        pool = list(st.lost[(ds, "drop_s20")])
        def n_served(u, ds=ds):
            return sum(1 for (d, _), units in st.lost.items() if d == ds and u in units)
        anchors[ds] = min(pool, key=lambda u: (-n_served(u), u))
    frames = {}
    feats = {}
    df = ai["alarm_diff"]
    for ds in ["FD002", "FD004"]:
        frame = [u for u in st.lost[(ds, "drop_s11")] if u != anchors[ds]]
        frames[ds] = {"frame": frame, "M": len(frame), "cap": st.cap[ds], "anchor": anchors[ds]}
        sh = shared_units(st, ds)
        sub = df[(df.dataset == ds) & (df.scenario_id == "drop_s11")]
        by = {int(r.unit): r for r in sub.itertuples()}
        feats[ds] = {}
        for u in frame:
            r = by[u]
            pf, pm = float(r.prob_full), float(r.prob_missing)
            feats[ds][u] = {
                "prob_full": pf, "prob_missing": pm,
                "signed_delta": pf - pm, "abs_delta": abs(pf - pm),
                "shared": 1.0 if u in sh else 0.0,
            }
    return ai, st, frames, feats

def rej_region_pps(weights, cap, n):
    return [f for f in range(n + 1) if pps_exact_test(weights, 0, cap, n, f, ALPHA)["reject"]]

def estimate_power(ds, frames, feats, weight_map, n, n_worlds=2500, n_draws=1):
    """MC: Y~Bern(pf) on frame, keep worlds with sumY>cap; draw seq PPS; check f in rej."""
    frame = frames[ds]["frame"]
    cap = frames[ds]["cap"]
    wlist = [max(1e-15, float(weight_map[u])) for u in frame]
    rej = set(rej_region_pps(wlist, cap, n))
    if not rej:
        return {"power": 0.0, "rej": [], "kept": 0}
    kept = 0
    hits = 0
    wdict = {u: weight_map[u] for u in frame}
    for t in range(n_worlds):
        Y = {u: (1 if RNG.random() < feats[ds][u]["prob_full"] else 0) for u in frame}
        if sum(Y.values()) <= cap:
            continue
        kept += 1
        # one draw is enough unbiased estimator of conditional reject prob; more draws reduce variance
        ok = 0
        for j in range(n_draws):
            samp = seq_pps_draw(f"plan|{ds}|{t}|{j}", frame, wdict, n)
            f = sum(Y[u] for u in samp)
            if f in rej:
                ok += 1
        hits += ok / n_draws
    return {"power": hits / kept if kept else float("nan"), "rej": sorted(rej), "kept": kept}

def eval_pair(frames, feats, make_w, alloc, n_worlds=2500):
    p = {}
    rej = {}
    for ds in ["FD002", "FD004"]:
        wmap = {u: make_w(ds, feats[ds][u]) for u in frames[ds]["frame"]}
        stt = estimate_power(ds, frames, feats, wmap, alloc[ds], n_worlds=n_worlds, n_draws=2)
        p[ds] = stt["power"]; rej[ds] = stt["rej"]
    return {"mean_P_reject": p, "mean_joint": p["FD002"] * p["FD004"], "rej": rej, "alloc": alloc}

def main():
    t0 = time.time()
    ai, st, frames, feats = setup()
    results = []

    def add(tag, make_w, alloc=(4,4), n_worlds=2200):
        stt = eval_pair(frames, feats, make_w, {"FD002": alloc[0], "FD004": alloc[1]}, n_worlds=n_worlds)
        row = {"tag": tag, **stt}
        results.append(row)
        print(tag, round(row["mean_joint"], 4), {k: round(v,4) for k,v in row["mean_P_reject"].items()}, row["rej"], flush=True)

    # baselines
    add("Q4", lambda ds,r: min(r["prob_full"], 0.8) ** (1.35 if ds=="FD002" else 2.30))
    add("Q5", lambda ds,r: min(r["prob_full"], (0.6 if ds=="FD002" else 0.75)) ** 3.15)
    add("SRS", lambda ds,r: 1.0)

    # Family A: mix pf/pm + trunc power
    for a in [0.0, 0.3, 0.5, 0.7]:
        for c in [0.55, 0.7, 0.85]:
            for g2,g4 in [(1.35,2.3),(2.5,2.5),(3.15,3.15),(3.5,2.5)]:
                add(f"A_a{a}_c{c}_g{g2}_{g4}",
                    lambda ds,r,a=a,c=c,g2=g2,g4=g4: min((1-a)*r["prob_full"]+a*r["prob_missing"], c) ** (g2 if ds=="FD002" else g4),
                    n_worlds=1400)

    # Family B: shared boost
    for b in [0.0, 1.0, 3.0]:
        for c in [0.6, 0.8]:
            for g2,g4 in [(1.35,2.3),(3.15,3.15)]:
                add(f"B_b{b}_c{c}_g{g2}_{g4}",
                    lambda ds,r,b=b,c=c,g2=g2,g4=g4: min(r["prob_full"]*(1+b*r["shared"]), c*(1+b)) ** (g2 if ds=="FD002" else g4),
                    n_worlds=1400)

    # Family C: pf^g * pm^e
    for e in [0.0, 0.5, 1.0, 1.5]:
        for g in [1.0, 2.0, 3.15]:
            add(f"C_e{e}_g{g}",
                lambda ds,r,e=e,g=g: (r["prob_full"]**g) * ((1e-6+r["prob_missing"])**e),
                n_worlds=1400)

    # Family D: signed delta boost
    for lam in [0.5, 1.0, 2.0, 4.0]:
        for c in [0.6, 0.8, 1.0]:
            for g2,g4 in [(1.35,2.3),(3.15,3.15)]:
                add(f"D_l{lam}_c{c}_g{g2}_{g4}",
                    lambda ds,r,lam=lam,c=c,g2=g2,g4=g4: min(r["prob_full"]*(1+lam*max(0.0,r["signed_delta"])), c*(1+lam)) ** (g2 if ds=="FD002" else g4),
                    n_worlds=1400)

    # Family E: rank transform of pf within frame
    ranks = {}
    for ds in ["FD002","FD004"]:
        ord_u = sorted(frames[ds]["frame"], key=lambda u: feats[ds][u]["prob_full"])
        ranks[ds] = {u: (i+1)/len(ord_u) for i,u in enumerate(ord_u)}
    for g2,g4 in [(1.0,1.0),(2.0,2.0),(3.15,3.15),(4.0,4.0)]:
        add(f"E_rank_g{g2}_{g4}",
            lambda ds,r,g2=g2,g4=g4,u_holder=[]: 1.0,  # placeholder overwritten below
            n_worlds=100)  # will replace

    # fix family E properly
    results = [r for r in results if not r["tag"].startswith("E_rank_")]
    for g2,g4 in [(1.0,1.0),(2.0,2.0),(3.15,3.15),(5.0,5.0)]:
        def make(g2=g2,g4=g4):
            def fn(ds,r):
                # r doesn't include unit; embed via closure over feats using identity on prob_full match — better pass unit
                return 1.0
            return fn
        # custom eval
        def make_w_factory(g2,g4):
            def make_w(ds, row):
                # find unit by matching row dict identity — use pf+pm key
                return 1.0
            return make_w
        # direct
        def eval_rank(g2,g4):
            def make_w(ds, row):
                # row is feats[ds][u]; recover u by scanning
                return 1.0
            # rebuild using unit-keyed weights
            p={}; rej={}
            for ds in ["FD002","FD004"]:
                g = g2 if ds=="FD002" else g4
                wmap = {u: ranks[ds][u]**g for u in frames[ds]["frame"]}
                stt = estimate_power(ds, frames, feats, wmap, 4, n_worlds=1800, n_draws=2)
                p[ds]=stt["power"]; rej[ds]=stt["rej"]
            row={"tag":f"E_rank_g{g2}_{g4}","mean_P_reject":p,"mean_joint":p["FD002"]*p["FD004"],"rej":rej,"alloc":{"FD002":4,"FD004":4}}
            results.append(row)
            print(row["tag"], round(row["mean_joint"],4), {k:round(v,4) for k,v in p.items()}, rej, flush=True)
        eval_rank(g2,g4)

    # Family F: hybrid pf trunc + pm residual
    for a in [0.2, 0.4]:
        for c in [0.6, 0.75]:
            for g in [2.5, 3.15, 4.0]:
                add(f"F_hyb_a{a}_c{c}_g{g}",
                    lambda ds,r,a=a,c=c,g=g: (min(r["prob_full"],c)**g) * (1.0 + a*r["prob_missing"]),
                    n_worlds=1600)

    # asymmetric alloc for top-ish baselines
    for n2,n4 in [(5,3),(3,5),(6,2),(2,6)]:
        add(f"Q5_alloc_{n2}_{n4}", lambda ds,r: min(r["prob_full"], (0.6 if ds=="FD002" else 0.75))**3.15, alloc=(n2,n4), n_worlds=1800)
        add(f"Q4_alloc_{n2}_{n4}", lambda ds,r: min(r["prob_full"], 0.8)**(1.35 if ds=="FD002" else 2.30), alloc=(n2,n4), n_worlds=1800)

    results.sort(key=lambda d: -d["mean_joint"])
    # high-fidelity refine top 6
    top_tags = [r["tag"] for r in results[:6]]
    # Re-evaluate by re-running named constructors for known tags + keep empirical top definitions via second pass map
    refined = []
    # Map tag prefixes to builders
    builders = []
    for r in results[:10]:
        builders.append(r)
    # Re-run top 8 with more worlds by reconstructing from tag when possible
    def rebuild(tag):
        if tag == "Q4":
            return lambda ds,r: min(r["prob_full"],0.8)**(1.35 if ds=="FD002" else 2.30), (4,4)
        if tag == "Q5":
            return lambda ds,r: min(r["prob_full"], (0.6 if ds=="FD002" else 0.75))**3.15, (4,4)
        if tag == "SRS":
            return lambda ds,r: 1.0, (4,4)
        if tag.startswith("Q5_alloc_"):
            n2,n4 = map(int, tag.split("_")[-2:])
            return lambda ds,r: min(r["prob_full"], (0.6 if ds=="FD002" else 0.75))**3.15, (n2,n4)
        if tag.startswith("Q4_alloc_"):
            n2,n4 = map(int, tag.split("_")[-2:])
            return lambda ds,r: min(r["prob_full"],0.8)**(1.35 if ds=="FD002" else 2.30), (n2,n4)
        if tag.startswith("A_a"):
            # A_a{a}_c{c}_g{g2}_{g4}
            body = tag[3:]
            a = float(body.split("_c")[0])
            c = float(body.split("_c")[1].split("_g")[0])
            g2,g4 = map(float, body.split("_g")[1].split("_"))
            return (lambda ds,r,a=a,c=c,g2=g2,g4=g4: min((1-a)*r["prob_full"]+a*r["prob_missing"], c)**(g2 if ds=="FD002" else g4)), (4,4)
        if tag.startswith("B_b"):
            body = tag[3:]
            b = float(body.split("_c")[0])
            c = float(body.split("_c")[1].split("_g")[0])
            g2,g4 = map(float, body.split("_g")[1].split("_"))
            return (lambda ds,r,b=b,c=c,g2=g2,g4=g4: min(r["prob_full"]*(1+b*r["shared"]), c*(1+b))**(g2 if ds=="FD002" else g4)), (4,4)
        if tag.startswith("C_e"):
            body = tag[3:]
            e = float(body.split("_g")[0]); g=float(body.split("_g")[1])
            return (lambda ds,r,e=e,g=g: (r["prob_full"]**g)*((1e-6+r["prob_missing"])**e)), (4,4)
        if tag.startswith("D_l"):
            body = tag[3:]
            lam = float(body.split("_c")[0])
            c = float(body.split("_c")[1].split("_g")[0])
            g2,g4 = map(float, body.split("_g")[1].split("_"))
            return (lambda ds,r,lam=lam,c=c,g2=g2,g4=g4: min(r["prob_full"]*(1+lam*max(0.0,r["signed_delta"])), c*(1+lam))**(g2 if ds=="FD002" else g4)), (4,4)
        if tag.startswith("F_hyb_"):
            # F_hyb_a{a}_c{c}_g{g}
            a = float(tag.split("_a")[1].split("_c")[0])
            c = float(tag.split("_c")[1].split("_g")[0])
            g = float(tag.split("_g")[1])
            return (lambda ds,r,a=a,c=c,g=g: (min(r["prob_full"],c)**g)*(1.0+a*r["prob_missing"])), (4,4)
        if tag.startswith("E_rank_"):
            g2,g4 = map(float, tag.split("_g")[1].split("_"))
            def make_w(ds,row,g2=g2,g4=g4):
                # approximate: use pf rank via sorting key on pf
                return ranks[ds][min(feats[ds].keys(), key=lambda u: abs(feats[ds][u]["prob_full"]-row["prob_full"])+abs(feats[ds][u]["prob_missing"]-row["prob_missing"]))] ** (g2 if ds=="FD002" else g4)
            return make_w, (4,4)
        return None

    for r in results[:12]:
        rebuilt = rebuild(r["tag"])
        if not rebuilt:
            refined.append({**r, "refined": False})
            continue
        fn, alloc = rebuilt
        stt = eval_pair(frames, feats, fn, {"FD002": alloc[0], "FD004": alloc[1]}, n_worlds=8000)
        refined.append({"tag": r["tag"], **stt, "refined": True, "coarse_joint": r["mean_joint"]})
        print("REFINE", r["tag"], round(stt["mean_joint"],4), stt["mean_P_reject"], flush=True)
    refined.sort(key=lambda d: -d["mean_joint"])

    # Propose top 2 DISTINCT families (not just Q4/Q5 copies) preferring multi-feature if competitive
    proposed = []
    for r in refined:
        if len(proposed) >= 2:
            break
        # skip pure alloc variants of Q4/Q5 for proposal unless they beat by clear margin
        proposed.append(r)
    # Prefer at least one multi-feature if within 0.02 of best
    best_j = refined[0]["mean_joint"] if refined else 0
    multi = [r for r in refined if r["tag"][0] in "ABCDEF" and not r["tag"].startswith("Q")]
    final_prop = []
    if refined:
        final_prop.append(refined[0])
    for r in multi:
        if r["tag"] == final_prop[0]["tag"]:
            continue
        if r["mean_joint"] >= best_j - 0.03:
            final_prop.append(r)
            break
    if len(final_prop) < 2:
        for r in refined[1:]:
            if r["tag"] not in {x["tag"] for x in final_prop}:
                final_prop.append(r)
                break

    out = {
        "note": "仅公开规划模型 Y~Bernoulli(prob_full)；未读 labels。用于预登记候选，不是事后选种子。",
        "n_candidates": len(results),
        "top20_coarse": results[:20],
        "refined_top": refined,
        "proposed_for_prereg": final_prop[:2],
        "frames": {ds: {"M": frames[ds]["M"], "cap": frames[ds]["cap"], "anchor": frames[ds]["anchor"], "frame": frames[ds]["frame"]} for ds in frames},
        "seconds": time.time() - t0,
    }
    (OUT / "public_weight_search.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE proposed", json.dumps(final_prop, ensure_ascii=False)[:1500], "seconds", out["seconds"])

if __name__ == "__main__":
    main()
