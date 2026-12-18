#!/usr/bin/env python3
"""14C fast public weight search + exact refine of top candidates (NO labels)."""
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
    return frames, feats

def p_value_fixed_A(probs_masks, M, A_idx, f_obs):
    am = 0
    for i in A_idx:
        am |= 1 << i
    tot = 0.0
    for mask, p in probs_masks.items():
        if bin(mask & am).count("1") >= f_obs:
            tot += p
    return tot

def approx_rej_region(weights, cap, n, n_extra_A=8):
    """Fast rejection region: p-value approx = max over a small family of candidate H0 sets
    (top-cap weights and a few swaps). Conservative enough for ranking; exact refine later."""
    M = len(weights)
    probs = subset_probabilities(weights, n)
    order = sorted(range(M), key=lambda i: -weights[i])
    candidates = [tuple(order[:cap])]
    # swap in next few
    for j in range(cap, min(M, cap + n_extra_A)):
        for k in range(cap):
            A = order[:cap][:]
            A[k] = order[j]
            candidates.append(tuple(sorted(set(A))))
    # also a random-ish spread set: lowest weights (sometimes worst for anti-PPS? rarely for upper tail)
    candidates.append(tuple(sorted(order[-cap:])))
    uniq = []
    seen = set()
    for A in candidates:
        if A not in seen and len(A) == cap:
            seen.add(A); uniq.append(A)
    rej = []
    for f in range(0, n + 1):
        best = 0.0
        for A in uniq:
            best = max(best, p_value_fixed_A(probs, M, A, f))
        if best <= ALPHA:
            rej.append(f)
    return rej, probs

def exact_rej_region(weights, cap, n):
    return [f for f in range(n + 1) if pps_exact_test(weights, 0, cap, n, f, ALPHA)["reject"]]

def mc_power(frames, feats, ds, wmap, n, rej, n_worlds=4000, n_draws=3):
    frame = frames[ds]["frame"]; cap = frames[ds]["cap"]
    if not rej:
        return 0.0, 0
    kept = hits = 0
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
    return (hits / kept if kept else float("nan")), kept

def eval_design(frames, feats, make_w, alloc, exact=False, n_worlds=4000):
    out = {"alloc": alloc, "rej": {}, "power": {}, "exact": exact}
    for ds in ["FD002", "FD004"]:
        frame = frames[ds]["frame"]
        wmap = {u: max(1e-15, float(make_w(ds, feats[ds][u]))) for u in frame}
        wlist = [wmap[u] for u in frame]
        n = alloc[ds]
        if exact:
            rej = exact_rej_region(wlist, frames[ds]["cap"], n)
        else:
            rej, _ = approx_rej_region(wlist, frames[ds]["cap"], n)
        p, kept = mc_power(frames, feats, ds, wmap, n, set(rej), n_worlds=n_worlds)
        out["rej"][ds] = rej
        out["power"][ds] = p
        out["kept_" + ds] = kept
    out["joint"] = out["power"]["FD002"] * out["power"]["FD004"]
    return out

def main():
    t0 = time.time()
    frames, feats = setup()
    cands = []

    def add(tag, make_w, alloc=(4, 4), n_worlds=3500):
        st = eval_design(frames, feats, make_w, {"FD002": alloc[0], "FD004": alloc[1]}, exact=False, n_worlds=n_worlds)
        row = {"tag": tag, "joint": st["joint"], "power": st["power"], "rej": st["rej"], "alloc": st["alloc"]}
        cands.append((tag, make_w, alloc, row))
        print("COARSE", tag, round(st["joint"], 4), {k: round(v, 4) for k, v in st["power"].items()}, st["rej"], flush=True)

    add("Q4", lambda ds, r: min(r["prob_full"], 0.8) ** (1.35 if ds == "FD002" else 2.30))
    add("Q5", lambda ds, r: min(r["prob_full"], (0.6 if ds == "FD002" else 0.75)) ** 3.15)
    add("SRS", lambda ds, r: 1.0)

    for a in [0.0, 0.35, 0.6]:
        for c in [0.55, 0.7, 0.85]:
            for g2, g4 in [(1.35, 2.3), (3.15, 3.15), (4.0, 2.5)]:
                add(f"A_a{a}_c{c}_g{g2}_{g4}",
                    lambda ds, r, a=a, c=c, g2=g2, g4=g4: min((1 - a) * r["prob_full"] + a * r["prob_missing"], c) ** (g2 if ds == "FD002" else g4),
                    n_worlds=2200)

    for b in [0.0, 1.5, 4.0]:
        for c in [0.6, 0.8]:
            for g2, g4 in [(1.35, 2.3), (3.15, 3.15)]:
                add(f"B_b{b}_c{c}_g{g2}_{g4}",
                    lambda ds, r, b=b, c=c, g2=g2, g4=g4: min(r["prob_full"] * (1 + b * r["shared"]), c * (1 + b)) ** (g2 if ds == "FD002" else g4),
                    n_worlds=2200)

    for e in [0.0, 0.75, 1.5]:
        for g in [1.5, 3.15]:
            add(f"C_e{e}_g{g}",
                lambda ds, r, e=e, g=g: (r["prob_full"] ** g) * ((1e-6 + r["prob_missing"]) ** e),
                n_worlds=2200)

    for lam in [1.0, 2.5, 5.0]:
        for c in [0.7, 1.0]:
            for g2, g4 in [(1.35, 2.3), (3.15, 3.15)]:
                add(f"D_l{lam}_c{c}_g{g2}_{g4}",
                    lambda ds, r, lam=lam, c=c, g2=g2, g4=g4: min(r["prob_full"] * (1 + lam * max(0.0, r["signed_delta"])), c * (1 + lam)) ** (g2 if ds == "FD002" else g4),
                    n_worlds=2200)

    for a in [0.25, 0.5]:
        for c in [0.6, 0.75]:
            for g in [2.5, 3.15, 4.5]:
                add(f"F_a{a}_c{c}_g{g}",
                    lambda ds, r, a=a, c=c, g=g: (min(r["prob_full"], c) ** g) * (1.0 + a * r["prob_missing"]),
                    n_worlds=2200)

    # ranks
    ranks = {}
    for ds in frames:
        ord_u = sorted(frames[ds]["frame"], key=lambda u: feats[ds][u]["prob_full"])
        ranks[ds] = {u: (i + 1) / len(ord_u) for i, u in enumerate(ord_u)}
    for g2, g4 in [(2.0, 2.0), (4.0, 4.0), (6.0, 6.0)]:
        add(f"E_rank_g{g2}_{g4}",
            lambda ds, r, g2=g2, g4=g4: ranks[ds][min(feats[ds], key=lambda u: abs(feats[ds][u]["prob_full"] - r["prob_full"]) + abs(feats[ds][u]["prob_missing"] - r["prob_missing"]))] ** (g2 if ds == "FD002" else g4),
            n_worlds=2200)

    for n2, n4 in [(5, 3), (3, 5), (6, 2)]:
        add(f"Q5_alloc_{n2}_{n4}", lambda ds, r: min(r["prob_full"], (0.6 if ds == "FD002" else 0.75)) ** 3.15, alloc=(n2, n4), n_worlds=2500)

    cands.sort(key=lambda x: -x[3]["joint"])
    print("TOP10 coarse:", [(t, round(r["joint"], 4)) for t, _, _, r in cands[:10]], flush=True)

    # Exact refine top 6 unique
    refined = []
    for tag, make_w, alloc, coarse in cands[:8]:
        print("EXACT refine", tag, flush=True)
        st = eval_design(frames, feats, make_w, {"FD002": alloc[0], "FD004": alloc[1]}, exact=True, n_worlds=10000)
        refined.append({"tag": tag, "joint_exact_MC": st["joint"], "power": st["power"], "rej_exact": st["rej"],
                        "alloc": st["alloc"], "joint_coarse": coarse["joint"], "rej_coarse": coarse["rej"]})
        print("  ->", round(st["joint"], 4), st["power"], st["rej"], flush=True)
    refined.sort(key=lambda d: -d["joint_exact_MC"])

    # Choose 2 for prereg: best overall + best multi-feature (A-F) if different
    proposed = [refined[0]]
    for r in refined[1:]:
        if r["tag"][0] in "ABCDEF" and r["tag"] != proposed[0]["tag"]:
            proposed.append(r)
            break
    if len(proposed) < 2 and len(refined) > 1:
        proposed.append(refined[1])

    # Store callable specs for prereg (parseable tags)
    out = {
        "note": "公开规划模型 only；粗搜用 top-weight H0 近似拒绝域，入围后用完整 pps_exact_test 复核。未读 labels。",
        "n_candidates": len(cands),
        "top15_coarse": [ {**r, "tag": t, "alloc": {"FD002": a[0], "FD004": a[1]}} for t, _, a, r in cands[:15] ],
        "refined_exact": refined,
        "proposed_for_prereg": proposed,
        "seconds": time.time() - t0,
    }
    (OUT / "public_weight_search.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", OUT / "public_weight_search.json", "proposed", [p["tag"] for p in proposed], "seconds", out["seconds"])

if __name__ == "__main__":
    main()
