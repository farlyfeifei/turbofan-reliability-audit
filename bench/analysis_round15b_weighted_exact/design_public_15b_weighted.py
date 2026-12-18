#!/usr/bin/env python3
"""PUBLIC Round-15B design search — streaming Type I (low memory)."""
from __future__ import annotations
import itertools, json, math, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, subset_probabilities

ALPHA = 0.05
C = 0.8
OUT = Path(__file__).with_name("design_public_15b_weighted.json")


def size_trunc(p, gamma):
    return min(float(p), C) ** gamma


def build_subset_arrays(weights, n):
    probs = subset_probabilities(list(weights), n)
    masks = list(probs.keys())
    pv = np.array([probs[m] for m in masks], dtype=np.float64)
    M = len(weights)
    contains = np.zeros((M, len(masks)), dtype=np.float64)
    for j, m in enumerate(masks):
        bits = m; i = 0
        while bits:
            if bits & 1:
                contains[i, j] = 1.0
            bits >>= 1; i += 1
    return pv, contains


def first_order_inclusion(contains, pv):
    return contains @ pv


def max_typeI_count(contains, pv, K0, fmin):
    M = contains.shape[0]
    best = 0.0
    for kk in range(1, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            f = contains[list(A)].sum(axis=0)
            pr = float(pv[f >= fmin].sum())
            if pr > best:
                best = pr
    return best


def max_typeI_enrich(contains, pv, scores, K0, f_base, t_star):
    M = contains.shape[0]
    best = 0.0
    sc = scores.reshape(-1, 1) * contains
    for kk in range(1, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            A = list(A)
            f = contains[A].sum(axis=0)
            T = sc[A].sum(axis=0)
            rej = (f >= f_base) | ((f == (f_base - 1)) & (T >= t_star))
            pr = float(pv[rej].sum())
            if pr > best:
                best = pr
    return best


def max_typeI_rearrange(contains, pv, scores, K0, t3, t2):
    M = contains.shape[0]
    best = 0.0
    sc = scores.reshape(-1, 1) * contains
    for kk in range(1, K0 + 1):
        for A in itertools.combinations(range(M), kk):
            A = list(A)
            f = contains[A].sum(axis=0)
            T = sc[A].sum(axis=0)
            rej = (f >= 4) | ((f == 3) & (T >= t3)) | ((f == 2) & (T >= t2))
            pr = float(pv[rej].sum())
            if pr > best:
                best = pr
    return best


def plan_power_count(contains, pv, yt_prob, fmin, n_mc, rng):
    Y = (rng.random((n_mc, len(yt_prob))) < yt_prob).astype(np.float64)
    F = Y @ contains
    return float(((F >= fmin) * pv).sum(axis=1).mean())


def plan_power_enrich(contains, pv, yt_prob, scores, f_base, t_star, n_mc, rng):
    Y = (rng.random((n_mc, len(yt_prob))) < yt_prob).astype(np.float64)
    F = Y @ contains
    T = (Y * scores) @ contains
    rej = (F >= f_base) | ((F == (f_base - 1)) & (T >= t_star))
    return float((rej * pv).sum(axis=1).mean())


def plan_power_rearrange(contains, pv, yt_prob, scores, t3, t2, n_mc, rng):
    Y = (rng.random((n_mc, len(yt_prob))) < yt_prob).astype(np.float64)
    F = Y @ contains
    T = (Y * scores) @ contains
    rej = (F >= 4) | ((F == 3) & (T >= t3)) | ((F == 2) & (T >= t2))
    return float((rej * pv).sum(axis=1).mean())


def enrich_search(contains, pv, scores, K0, f_base=3):
    ti_count = max_typeI_count(contains, pv, K0, f_base)
    if ti_count > ALPHA + 1e-12:
        return {"ok": False, "reason": "count_exceeds", "typeI_count": ti_count}
    M = len(scores)
    cand = sorted({float(scores[list(A)].sum()) for A in itertools.combinations(range(M), f_base - 1)})
    ti_all = max_typeI_enrich(contains, pv, scores, K0, f_base, cand[0])
    if ti_all <= ALPHA + 1e-12:
        return {"ok": True, "t_star": cand[0], "typeI": ti_all, "typeI_count": ti_count,
                "slack_count": ALPHA - ti_count, "n_pair_ge": len(cand), "n_pair_total": len(cand),
                "includes_all_f2": True}
    lo, hi = 0, len(cand)
    ans_t, ans_ti = None, ti_count
    while lo < hi:
        mid = (lo + hi) // 2
        t = cand[mid]
        ti = max_typeI_enrich(contains, pv, scores, K0, f_base, t)
        if ti <= ALPHA + 1e-12:
            ans_t, ans_ti = t, ti
            hi = mid
        else:
            lo = mid + 1
    if ans_t is None:
        return {"ok": True, "t_star": None, "typeI": ti_count, "typeI_count": ti_count,
                "slack_count": ALPHA - ti_count, "n_pair_ge": 0, "n_pair_total": len(cand),
                "includes_all_f2": False, "note": "no_f2_fits"}
    n_ge = sum(1 for x in cand if x >= ans_t - 1e-15)
    return {"ok": True, "t_star": ans_t, "typeI": ans_ti, "typeI_count": ti_count,
            "slack_count": ALPHA - ti_count, "n_pair_ge": n_ge, "n_pair_total": len(cand),
            "includes_all_f2": False}


def rearrange_search(contains, pv, scores, K0, yt_prob, rng, n_mc=2000, n_t=6):
    M = len(scores)
    pair_T = sorted({float(scores[list(A)].sum()) for A in itertools.combinations(range(M), 2)})
    trip_T = sorted({float(scores[list(A)].sum()) for A in itertools.combinations(range(M), 3)})
    def pick(arr, k):
        if len(arr) <= k: return list(arr)
        idx = np.linspace(0, len(arr)-1, k).astype(int)
        return [arr[i] for i in idx]
    # Focus on HIGH thresholds (selective) + inf
    t3_grid = pick(trip_T[len(trip_T)//2:], n_t) + [math.inf]
    t2_grid = pick(pair_T[len(pair_T)//2:], n_t) + [math.inf]
    best = {"ok": False, "plan_power": -1.0}
    for t3 in t3_grid:
        for t2 in t2_grid:
            ti = max_typeI_rearrange(contains, pv, scores, K0, t3, t2)
            if ti > ALPHA + 1e-12:
                continue
            pw = plan_power_rearrange(contains, pv, yt_prob, scores, t3, t2, n_mc, rng)
            if pw > best["plan_power"]:
                best = {"ok": True, "t3": t3, "t2": t2, "typeI": ti, "plan_power": pw}
    return best


def scan(ds, probs, K0, n, gammas, score_kinds, rng, do_rearrange=False):
    rows = []
    yt_prob = np.asarray(probs, float)
    M = len(probs)
    print(f"=== {ds} n={n} M={M} K0={K0} ===", flush=True)
    for g in gammas:
        t0 = time.time()
        w = np.array([size_trunc(p, g) for p in probs], float)
        pv, contains = build_subset_arrays(w, n)
        ti3 = max_typeI_count(contains, pv, K0, 3)
        pow3 = plan_power_count(contains, pv, yt_prob, 3, 4000, rng) if ti3 <= ALPHA + 1e-12 else 0.0
        pi = first_order_inclusion(contains, pv)
        print(f"  g={g:.2f} ti3={ti3:.6f} slack={ALPHA-ti3:.6f} pow3={pow3:.4f} [{time.time()-t0:.1f}s]", flush=True)
        score_map = {
            "inv_w": 1.0 / np.maximum(w, 1e-15),
            "inv_pihat": 1.0 / np.maximum(pi, 1e-15),
            "neglog_w": -np.log(np.maximum(w, 1e-15)),
            "w_sum": w.copy(),
        }
        for sk in score_kinds:
            scores = score_map[sk]
            # Skip enrich binary search if slack tiny and we only care about measurable gains:
            # still run — but for Q4-tight cases it will quickly conclude no_f2_fits
            en = enrich_search(contains, pv, scores, K0, 3) if ti3 <= ALPHA + 1e-12 else {"ok": False, "reason": "count_exceeds", "typeI_count": ti3}
            if en.get("ok") and en.get("t_star") is not None:
                en["plan_power"] = plan_power_enrich(contains, pv, yt_prob, scores, 3, en["t_star"], 4000, rng)
                en["plan_power_delta"] = en["plan_power"] - pow3
            else:
                en["plan_power"] = pow3
                en["plan_power_delta"] = 0.0
            rea = {"ok": False}
            # rearrange only for mild gammas with slack>=0.005 and one score kind to save time
            if do_rearrange and sk == "inv_w" and (ALPHA - ti3) >= 0.004 and ti3 <= ALPHA + 1e-12:
                rea = rearrange_search(contains, pv, scores, K0, yt_prob, rng)
            rows.append({
                "dataset": ds, "n": n, "gamma": float(g), "score_kind": sk,
                "typeI_fge3": ti3, "slack_fge3": ALPHA - ti3,
                "can_reject_f3": ti3 <= ALPHA + 1e-12,
                "plan_power_fge3": pow3,
                "enrich_ok": en.get("ok"), "enrich_t_star": en.get("t_star"),
                "enrich_typeI": en.get("typeI"), "enrich_plan_power": en.get("plan_power"),
                "enrich_delta": en.get("plan_power_delta"),
                "enrich_n_pair_ge": en.get("n_pair_ge"), "enrich_note": en.get("note"),
                "rea_ok": rea.get("ok"), "rea_t3": rea.get("t3"), "rea_t2": rea.get("t2"),
                "rea_typeI": rea.get("typeI"), "rea_plan_power": rea.get("plan_power"),
            })
            if en.get("plan_power_delta", 0) and en["plan_power_delta"] > 5e-4:
                print(f"    ENRICH+ {sk} dP={en['plan_power_delta']:.4f} t={en.get('t_star')} ti={en.get('typeI')}", flush=True)
            if rea.get("ok") and rea.get("plan_power", 0) > pow3 + 5e-4:
                print(f"    REARR+ {sk} P={rea['plan_power']:.4f}", flush=True)
    return rows


def main():
    t0 = time.time()
    cfg = load_locked_config(); hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai = {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
          "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
          "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
          "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
          "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
          "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}
    st = BoundState(ai); pf = prob_full_lookup(ai)
    frames = {}
    for ds in ["FD002", "FD004"]:
        s20 = st.lost[(ds, "drop_s20")]
        anchor = min(s20, key=lambda u: (-n_scenarios_served(st, ds, u), u))
        frame = sorted(u for u in st.lost[(ds, "drop_s11")] if u != anchor)
        frames[ds] = {"probs": [pf[(ds, u)] for u in frame], "cap": st.cap[ds],
                      "frame": frame, "anchor": anchor}

    rng = np.random.default_rng(20261217)
    kinds = ["inv_w", "inv_pihat", "neglog_w", "w_sum"]
    # Tighter grids; rearrange only on FD002 mild
    rows = []
    rows += scan("FD002", frames["FD002"]["probs"], frames["FD002"]["cap"], 4,
                 [0.0, 0.6, 0.9, 1.1, 1.25, 1.35], kinds, rng, do_rearrange=True)
    rows += scan("FD004", frames["FD004"]["probs"], frames["FD004"]["cap"], 4,
                 [0.0, 1.5, 2.0, 2.3], kinds, rng, do_rearrange=False)
    rows += scan("FD004", frames["FD004"]["probs"], frames["FD004"]["cap"], 5,
                 [0.0, 0.3, 0.45, 0.5], kinds, rng, do_rearrange=False)

    def best_of(ds, n, key):
        sub = [r for r in rows if r["dataset"] == ds and r["n"] == n]
        if key == "count":
            cands = [r for r in sub if r["can_reject_f3"]]
            return max(cands, key=lambda r: r["plan_power_fge3"]) if cands else None
        if key == "enrich":
            cands = [r for r in sub if r.get("enrich_ok") and r.get("enrich_plan_power") is not None]
            return max(cands, key=lambda r: r["enrich_plan_power"]) if cands else None
        if key == "rearrange":
            cands = [r for r in sub if r.get("rea_ok")]
            return max(cands, key=lambda r: r["rea_plan_power"]) if cands else None
        return None

    summary = []
    for ds, n in [("FD002", 4), ("FD004", 4), ("FD004", 5)]:
        bc, be, br = best_of(ds, n, "count"), best_of(ds, n, "enrich"), best_of(ds, n, "rearrange")
        summary.append({
            "dataset": ds, "n": n,
            "best_count": None if not bc else {"gamma": bc["gamma"], "plan_power": bc["plan_power_fge3"], "typeI": bc["typeI_fge3"]},
            "best_enrich": None if not be else {k: be[k] for k in
                ["gamma", "score_kind", "enrich_t_star", "enrich_typeI", "enrich_plan_power", "enrich_delta", "typeI_fge3", "enrich_n_pair_ge"]},
            "best_rearrange": None if not br else {k: br[k] for k in
                ["gamma", "score_kind", "rea_t3", "rea_t2", "rea_typeI", "rea_plan_power", "plan_power_fge3"]},
        })
        print("SUMMARY", ds, n, json.dumps(summary[-1], ensure_ascii=False, default=str), flush=True)

    # Recommend W1 params from public planning: maximize FD002 enrich/count * FD004
    # Compare S1-like: FD002@g + FD004 mild n5 / q4 n4
    recs = []
    for r2 in rows:
        if r2["dataset"] != "FD002" or r2["n"] != 4 or not r2["can_reject_f3"]:
            continue
        p2 = r2.get("enrich_plan_power") if (r2.get("enrich_delta") or 0) > 1e-6 else r2["plan_power_fge3"]
        use_enr = (r2.get("enrich_delta") or 0) > 1e-6 and r2.get("enrich_t_star") is not None
        for r4 in rows:
            if r4["dataset"] != "FD004" or r4["n"] != 5 or not r4["can_reject_f3"]:
                continue
            p4 = r4.get("enrich_plan_power") if (r4.get("enrich_delta") or 0) > 1e-6 else r4["plan_power_fge3"]
            use_enr4 = (r4.get("enrich_delta") or 0) > 1e-6 and r4.get("enrich_t_star") is not None
            # crude joint (ignores sequential transfer benefit)
            recs.append({
                "P_prod": p2 * p4,
                "FD002": {"gamma": r2["gamma"], "score": r2["score_kind"], "enrich": use_enr,
                          "t_star": r2.get("enrich_t_star") if use_enr else None,
                          "plan": p2, "typeI": r2.get("enrich_typeI") if use_enr else r2["typeI_fge3"]},
                "FD004_n5": {"gamma": r4["gamma"], "score": r4["score_kind"], "enrich": use_enr4,
                             "t_star": r4.get("enrich_t_star") if use_enr4 else None,
                             "plan": p4, "typeI": r4.get("enrich_typeI") if use_enr4 else r4["typeI_fge3"]},
            })
    recs.sort(key=lambda x: -x["P_prod"])
    out = {
        "note": "PUBLIC design streaming TypeI; enrich R={f>=3}U{f=2,T>=t*}",
        "alpha": ALPHA, "elapsed_sec": round(time.time() - t0, 1),
        "frames": {ds: {"M": len(frames[ds]["frame"]), "cap": frames[ds]["cap"],
                        "anchor": frames[ds]["anchor"]} for ds in frames},
        "summary": summary,
        "top_joint_plan_prod": recs[:12],
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print("WROTE", OUT, out["elapsed_sec"], flush=True)
    print("TOP joint", json.dumps(recs[:5], ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
