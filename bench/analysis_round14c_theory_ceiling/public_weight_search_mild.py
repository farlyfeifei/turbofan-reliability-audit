#!/usr/bin/env python3
"""14C: mild multi-feature search that preserves f*=3 rejection; exact refine; NO labels."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
import sys, os
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from agents.audit_common import BoundState
from agents.r9_common import pps_exact_test, seq_pps_draw, subset_probabilities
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

def setup():
    cfg = load_locked_config(); ai = agent_input(cfg); st = BoundState(ai)
    anchors = {}
    for ds in ["FD002", "FD004"]:
        pool = list(st.lost[(ds, "drop_s20")])
        def n_served(u, ds=ds):
            return sum(1 for (d, _), units in st.lost.items() if d == ds and u in units)
        anchors[ds] = min(pool, key=lambda u: (-n_served(u), u))
    frames, feats = {}, {}
    df = ai["alarm_diff"]
    for ds in ["FD002", "FD004"]:
        s11 = set(st.lost[(ds, "drop_s11")])
        shared = set()
        for (d, sid), units in st.lost.items():
            if d == ds and sid != "drop_s11":
                shared |= s11 & set(units)
        frame = [u for u in st.lost[(ds, "drop_s11")] if u != anchors[ds]]
        frames[ds] = {"frame": frame, "M": len(frame), "cap": st.cap[ds], "anchor": anchors[ds]}
        sub = df[(df.dataset == ds) & (df.scenario_id == "drop_s11")]
        by = {int(r.unit): r for r in sub.itertuples()}
        feats[ds] = {}
        for u in frame:
            r = by[u]; pf, pm = float(r.prob_full), float(r.prob_missing)
            feats[ds][u] = {"prob_full": pf, "prob_missing": pm, "signed_delta": pf - pm,
                            "shared": 1.0 if u in shared else 0.0}
        # ranks
        ord_u = sorted(frame, key=lambda u: feats[ds][u]["prob_full"])
        for i, u in enumerate(ord_u):
            feats[ds][u]["rank_pf"] = (i + 1) / len(ord_u)
    return frames, feats

def p_value_fixed_A(probs_masks, A_idx, f_obs):
    am = 0
    for i in A_idx:
        am |= 1 << i
    return sum(p for mask, p in probs_masks.items() if bin(mask & am).count("1") >= f_obs)

def approx_rej(weights, cap, n):
    probs = subset_probabilities(weights, n)
    order = sorted(range(len(weights)), key=lambda i: -weights[i])
    cands = [tuple(order[:cap])]
    for j in range(cap, min(len(weights), cap + 5)):
        for k in range(cap):
            A = order[:cap][:]
            A[k] = order[j]
            cands.append(tuple(sorted(set(A))))
    uniq, seen = [], set()
    for A in cands:
        if len(A) == cap and A not in seen:
            seen.add(A); uniq.append(A)
    rej = []
    for f in range(n + 1):
        best = max(p_value_fixed_A(probs, A, f) for A in uniq)
        if best <= ALPHA:
            rej.append(f)
    return rej

def exact_rej(weights, cap, n):
    return [f for f in range(n + 1) if pps_exact_test(list(weights), 0, cap, n, f, ALPHA)["reject"]]

def mc_power(frames, feats, ds, wmap, n, rej, n_worlds=3000, n_draws=2):
    frame = frames[ds]["frame"]; cap = frames[ds]["cap"]
    if not rej:
        return 0.0
    kept = hits = 0.0
    for t in range(n_worlds):
        Y = {u: 1 if RNG.random() < feats[ds][u]["prob_full"] else 0 for u in frame}
        if sum(Y.values()) <= cap:
            continue
        kept += 1
        ok = 0
        for j in range(n_draws):
            samp = seq_pps_draw(f"p|{ds}|{t}|{j}", frame, wmap, n)
            if sum(Y[u] for u in samp) in rej:
                ok += 1
        hits += ok / n_draws
    return hits / kept if kept else float("nan")

def eval_design(frames, feats, make_w, alloc, exact=False, n_worlds=3000):
    power, rej = {}, {}
    for ds in ["FD002", "FD004"]:
        frame = frames[ds]["frame"]
        wmap = {u: max(1e-15, float(make_w(ds, feats[ds][u]))) for u in frame}
        wlist = [wmap[u] for u in frame]
        n = alloc[ds]
        rej[ds] = exact_rej(wlist, frames[ds]["cap"], n) if exact else approx_rej(wlist, frames[ds]["cap"], n)
        power[ds] = mc_power(frames, feats, ds, wmap, n, set(rej[ds]), n_worlds=n_worlds)
    return {"rej": rej, "power": power, "joint": power["FD002"] * power["FD004"]}

def keeps_f3(rej):
    return all(3 in rej.get(ds, []) for ds in ["FD002", "FD004"])

def main():
    t0 = time.time()
    frames, feats = setup()
    specs = []  # (tag, make_w, alloc_tuple)

    def add(tag, make_w, alloc=(4, 4)):
        specs.append((tag, make_w, alloc))

    # baselines
    add("Q4", lambda ds, r: min(r["prob_full"], 0.8) ** (1.35 if ds == "FD002" else 2.30))
    add("Q5", lambda ds, r: min(r["prob_full"], (0.6 if ds == "FD002" else 0.75)) ** 3.15)

    # Mild mix with tiny a so f*=3 likely preserved
    for a in [0.05, 0.1, 0.15, 0.2]:
        for c2, c4 in [(0.6, 0.75), (0.7, 0.8), (0.55, 0.7)]:
            for g2, g4 in [(3.15, 3.15), (2.5, 2.8), (1.35, 2.3)]:
                add(f"A_a{a}_c{c2}_{c4}_g{g2}_{g4}",
                    lambda ds, r, a=a, c2=c2, c4=c4, g2=g2, g4=g4: min((1-a)*r["prob_full"]+a*r["prob_missing"], (c2 if ds=="FD002" else c4))**(g2 if ds=="FD002" else g4))

    # Mild shared boost
    for b in [0.05, 0.1, 0.2, 0.4]:
        for c2, c4 in [(0.6, 0.75), (0.8, 0.8)]:
            for g2, g4 in [(3.15, 3.15), (1.35, 2.3)]:
                add(f"B_b{b}_c{c2}_{c4}_g{g2}_{g4}",
                    lambda ds, r, b=b, c2=c2, c4=c4, g2=g2, g4=g4: min(r["prob_full"]*(1+b*r["shared"]), (c2 if ds=="FD002" else c4)*(1+b))**(g2 if ds=="FD002" else g4))

    # Mild pm multiplicative
    for a in [0.05, 0.1, 0.2]:
        for c2, c4 in [(0.6, 0.75), (0.7, 0.8)]:
            for g in [3.15, 2.5]:
                add(f"F_a{a}_c{c2}_{c4}_g{g}",
                    lambda ds, r, a=a, c2=c2, c4=c4, g=g: (min(r["prob_full"], (c2 if ds=="FD002" else c4))**g) * (1.0 + a * r["prob_missing"]))

    # Blend trunc(pf) with rank
    for lam in [0.05, 0.1, 0.2]:
        for c2, c4 in [(0.6, 0.75)]:
            for g in [3.15]:
                add(f"R_l{lam}_c{c2}_{c4}_g{g}",
                    lambda ds, r, lam=lam, c2=c2, c4=c4, g=g: ((1-lam)*min(r["prob_full"], (c2 if ds=="FD002" else c4)) + lam*r["rank_pf"])**g)

    # Mild signed_delta
    for lam in [0.1, 0.25, 0.5]:
        for c2, c4 in [(0.6, 0.75), (0.8, 0.8)]:
            for g2, g4 in [(3.15, 3.15), (1.35, 2.3)]:
                add(f"D_l{lam}_c{c2}_{c4}_g{g2}_{g4}",
                    lambda ds, r, lam=lam, c2=c2, c4=c4, g2=g2, g4=g4: min(r["prob_full"]*(1+lam*max(0.0,r["signed_delta"])), (c2 if ds=="FD002" else c4)*(1+lam))**(g2 if ds=="FD002" else g4))

    coarse = []
    for tag, make_w, alloc in specs:
        st = eval_design(frames, feats, make_w, {"FD002": alloc[0], "FD004": alloc[1]}, exact=False, n_worlds=2000)
        row = {"tag": tag, "make_w": make_w, "alloc_t": alloc, "joint": st["joint"], "power": st["power"], "rej": st["rej"], "keeps_f3": keeps_f3(st["rej"])}
        coarse.append(row)
        if row["keeps_f3"] or tag in ("Q4", "Q5"):
            print("COARSE", tag, round(row["joint"], 4), {k: round(v, 4) for k, v in row["power"].items()}, row["rej"], flush=True)

    # Prefer keeps_f3; among them sort by joint
    keepers = [r for r in coarse if r["keeps_f3"]]
    keepers.sort(key=lambda d: -d["joint"])
    print("N keepers", len(keepers), "top", [(r["tag"], round(r["joint"], 4)) for r in keepers[:12]], flush=True)

    # Exact refine: Q5 + top 4 multi-feature keepers (exclude pure Q4/Q5 duplicates if a=0 only)
    refine_list = []
    seen = set()
    for r in keepers:
        if r["tag"] in seen:
            continue
        # skip exact Q4/Q5 clones for multi slot but keep Q5 as baseline compare
        refine_list.append(r)
        seen.add(r["tag"])
        if len(refine_list) >= 6:
            break

    refined = []
    for row in refine_list:
        print("EXACT", row["tag"], flush=True)
        st = eval_design(frames, feats, row["make_w"], {"FD002": row["alloc_t"][0], "FD004": row["alloc_t"][1]}, exact=True, n_worlds=6000)
        refined.append({
            "tag": row["tag"],
            "joint_exact_MC": st["joint"],
            "power": st["power"],
            "rej_exact": st["rej"],
            "keeps_f3_exact": keeps_f3(st["rej"]),
            "alloc": {"FD002": row["alloc_t"][0], "FD004": row["alloc_t"][1]},
            "joint_coarse": row["joint"],
        })
        print(" ->", round(st["joint"], 4), st["power"], st["rej"], flush=True)
    refined.sort(key=lambda d: (-int(d["keeps_f3_exact"]), -d["joint_exact_MC"]))

    # Propose 2 NEW multi-feature strategies (not Q4/Q5 names), best under planning among keepers
    multi = [r for r in refined if r["tag"] not in ("Q4", "Q5") and r["keeps_f3_exact"]]
    if len(multi) < 2:
        multi = [r for r in refined if r["tag"] not in ("Q4", "Q5")]
    proposed = multi[:2]
    # If fewer than 2 multi, fill with best refined non-duplicate
    while len(proposed) < 2 and len(refined) > len(proposed):
        for r in refined:
            if r["tag"] not in {p["tag"] for p in proposed} and r["tag"] not in ("Q4", "Q5"):
                proposed.append(r)
                break
        else:
            break

    out = {
        "note": "公开规划模型 only；优先保留近似/精确拒绝域含 f=3 的温和多特征族。未读 labels。",
        "n_specs": len(specs),
        "n_keepers_coarse": len(keepers),
        "top15_keepers_coarse": [{"tag": r["tag"], "joint": r["joint"], "power": r["power"], "rej": r["rej"]} for r in keepers[:15]],
        "refined_exact": [{k: v for k, v in r.items()} for r in refined],
        "proposed_for_prereg": proposed,
        "q5_baseline_exact": next((r for r in refined if r["tag"] == "Q5"), None),
        "seconds": time.time() - t0,
    }
    (OUT / "public_weight_search.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE proposed", [p["tag"] for p in proposed], "seconds", out["seconds"])

if __name__ == "__main__":
    main()
