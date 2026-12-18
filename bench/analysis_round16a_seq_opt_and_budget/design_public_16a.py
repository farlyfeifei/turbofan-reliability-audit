#!/usr/bin/env python3
"""PUBLIC-ONLY coarse→fine search for sequential joint weights (16A). No labels/."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)

from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup
from lib16a import (
    ALPHA, CAP, build_table, max_typeI_count, min_fmin_ok, plan_power_count,
    seq_plan_masses, size_trunc, find_tstar_enrich,
)

OUT = Path(__file__).with_name("design_public_16a.json")


def frames_public():
    cfg = load_locked_config(); hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai = {
        "bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
        "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
        "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
        "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
        "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
        "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg),
    }
    st = BoundState(ai); pf = prob_full_lookup(ai)
    out = {}
    for ds in ["FD002", "FD004"]:
        s20 = st.lost[(ds, "drop_s20")]
        anchor = min(s20, key=lambda u: (-n_scenarios_served(st, ds, u), u))
        fr = sorted(u for u in st.lost[(ds, "drop_s11")] if u != anchor)
        out[ds] = {
            "units": fr,
            "pf": np.array([pf[(ds, u)] for u in fr], float),
            "anchor": anchor,
            "K0": CAP[ds],
        }
    return out, ai


def w_of(pf, c, g):
    return [size_trunc(float(p), g, c) for p in pf]


def eval_branch(ds, frinfo, n, c, g, want_fmin=None):
    w = w_of(frinfo["pf"], c, g)
    tab = build_table(w, n)
    if want_fmin is None:
        fmin, ti = min_fmin_ok(tab, frinfo["K0"])
    else:
        fmin = want_fmin
        ti = max_typeI_count(tab, frinfo["K0"], fmin)
        if ti > ALPHA + 1e-12:
            return None
    if fmin is None:
        return None
    # For joint we need fmin==3 for n=4/5 paths used in S1; skip if forced higher
    pp = plan_power_count(tab, frinfo["pf"], fmin)
    return {"c": c, "gamma": g, "n": n, "fmin": fmin, "typeI": ti, "plan_power": pp, "ok_f3": fmin <= 3}


def main():
    t0 = time.time()
    frs, _ = frames_public()
    res = {"note": "public-only; no labels", "alpha": ALPHA}

    # ---- Branch grids (coarse) ----
    # FD004 n=5: need fmin=3; known mild g=0.50 at c=0.8 is near boundary
    c_grid = [0.70, 0.75, 0.80, 0.85, 0.90, 1.0]
    # gamma grids
    g45_coarse = [round(x, 2) for x in np.linspace(0.05, 0.80, 16)]
    g44_coarse = [round(x, 2) for x in np.linspace(0.5, 3.5, 16)]
    g2_coarse = [round(x, 2) for x in np.linspace(0.5, 2.5, 17)]

    print("scan FD004 n=5", flush=True)
    rows45 = []
    for c in c_grid:
        for g in g45_coarse:
            r = eval_branch("FD004", frs["FD004"], 5, c, g, want_fmin=3)
            if r and r["ok_f3"]:
                rows45.append(r)
            elif r is None:
                # try without forcing — record skip
                pass
    rows45.sort(key=lambda r: -r["plan_power"])
    res["FD004_n5_feasible_top"] = rows45[:15]
    best45 = rows45[0] if rows45 else {"c": 0.8, "gamma": 0.50, "typeI": 0.04991, "plan_power": None, "fmin": 3}
    print("best45", best45, "n_feas", len(rows45), flush=True)

    print("scan FD004 n=4", flush=True)
    rows44 = []
    for c in c_grid:
        for g in g44_coarse:
            r = eval_branch("FD004", frs["FD004"], 4, c, g, want_fmin=3)
            if r and r["ok_f3"]:
                rows44.append(r)
    rows44.sort(key=lambda r: -r["plan_power"])
    res["FD004_n4_feasible_top"] = rows44[:15]
    best44 = rows44[0] if rows44 else {"c": 0.8, "gamma": 2.30, "fmin": 3}
    print("best44", best44, "n_feas", len(rows44), flush=True)

    print("scan FD002 n=4 + seq masses", flush=True)
    rows2 = []
    for c in c_grid:
        for g in g2_coarse:
            w = w_of(frs["FD002"]["pf"], c, g)
            tab = build_table(w, 4)
            ti = max_typeI_count(tab, frs["FD002"]["K0"], 3)
            if ti > ALPHA + 1e-12:
                continue
            masses = seq_plan_masses(w, frs["FD002"]["pf"])
            pp = plan_power_count(tab, frs["FD002"]["pf"], 3)
            rows2.append({
                "c": c, "gamma": g, "typeI": ti, "plan_power_n4": pp,
                **masses,
            })
    print("FD002 feasible", len(rows2), flush=True)

    # Fine refine around tops
    def refine_branch(ds, n, seed_rows, g_span=0.15, c_span=0.05, want_fmin=3):
        refined = []
        seen = set()
        for s in seed_rows[:5]:
            for c in sorted(set([round(s["c"] + d, 3) for d in np.linspace(-c_span, c_span, 5)] + [s["c"]])):
                if c < 0.55 or c > 1.0:
                    continue
                for g in sorted(set([round(s["gamma"] + d, 3) for d in np.linspace(-g_span, g_span, 9)] + [s["gamma"]])):
                    if g <= 0:
                        continue
                    key = (c, g)
                    if key in seen:
                        continue
                    seen.add(key)
                    r = eval_branch(ds, frs[ds], n, c, g, want_fmin=want_fmin)
                    if r and r["ok_f3"]:
                        refined.append(r)
        refined.sort(key=lambda r: -r["plan_power"])
        return refined

    print("refine FD004 n5/n4", flush=True)
    ref45 = refine_branch("FD004", 5, rows45, g_span=0.12, c_span=0.06)
    ref44 = refine_branch("FD004", 4, rows44, g_span=0.25, c_span=0.06)
    best45 = ref45[0] if ref45 else best45
    best44 = ref44[0] if ref44 else best44
    res["FD004_n5_refined_top"] = ref45[:10]
    res["FD004_n4_refined_top"] = ref44[:10]

    # Joint J over FD002 candidates × fixed best45/best44 (and top-3 of each)
    print("joint J", flush=True)
    cands45 = (ref45[:3] or rows45[:3] or [best45])
    cands44 = (ref44[:3] or rows44[:3] or [best44])
    # Also refine FD002 around top-by-J with baseline powers
    p45_base = best45["plan_power"]
    p44_base = best44["plan_power"]
    for r in rows2:
        r["J_base"] = r["P_f3_3"] * p45_base + r["P_f3_2_y4_1"] * p44_base
    rows2.sort(key=lambda r: -r["J_base"])
    res["FD002_n4_top_by_Jbase"] = rows2[:15]

    # Fine FD002
    rows2_ref = []
    seen = set()
    for s in rows2[:6]:
        for c in sorted(set([round(s["c"] + d, 3) for d in np.linspace(-0.06, 0.06, 5)] + [s["c"]])):
            if c < 0.55 or c > 1.0: continue
            for g in sorted(set([round(s["gamma"] + d, 3) for d in np.linspace(-0.2, 0.2, 9)] + [s["gamma"]])):
                if g <= 0: continue
                key = (c, g)
                if key in seen: continue
                seen.add(key)
                w = w_of(frs["FD002"]["pf"], c, g)
                ti = max_typeI_count(build_table(w, 4), frs["FD002"]["K0"], 3)
                if ti > ALPHA + 1e-12: continue
                masses = seq_plan_masses(w, frs["FD002"]["pf"])
                rows2_ref.append({"c": c, "gamma": g, "typeI": ti, **masses})
    joint = []
    for r2 in rows2_ref:
        for a in cands45:
            for b in cands44:
                J = r2["P_f3_3"] * a["plan_power"] + r2["P_f3_2_y4_1"] * b["plan_power"]
                joint.append({
                    "J": J,
                    "FD002": {"c": r2["c"], "gamma": r2["gamma"], "typeI": r2["typeI"],
                              "P_f3_3": r2["P_f3_3"], "P_f3_2_y4_1": r2["P_f3_2_y4_1"]},
                    "FD004_n5": {"c": a["c"], "gamma": a["gamma"], "typeI": a["typeI"], "plan_power": a["plan_power"]},
                    "FD004_n4": {"c": b["c"], "gamma": b["gamma"], "typeI": b["typeI"], "plan_power": b["plan_power"]},
                })
    joint.sort(key=lambda x: -x["J"])
    res["joint_top"] = joint[:20]
    best = joint[0]
    print("BEST J", best["J"], best, flush=True)

    # Baseline S1 J for reference
    w2_s1 = w_of(frs["FD002"]["pf"], 0.8, 1.35)
    w45_s1 = w_of(frs["FD004"]["pf"], 0.8, 0.50)
    w44_s1 = w_of(frs["FD004"]["pf"], 0.8, 2.30)
    m_s1 = seq_plan_masses(w2_s1, frs["FD002"]["pf"])
    p45_s1 = plan_power_count(build_table(w45_s1, 5), frs["FD004"]["pf"], 3)
    p44_s1 = plan_power_count(build_table(w44_s1, 4), frs["FD004"]["pf"], 3)
    J_s1 = m_s1["P_f3_3"] * p45_s1 + m_s1["P_f3_2_y4_1"] * p44_s1
    res["S1_baseline_plan"] = {"masses": m_s1, "p45": p45_s1, "p44": p44_s1, "J": J_s1}
    res["selected_A1"] = best

    # Enrich t* for A2 on selected weights (n=4 branches only)
    print("enrich t*", flush=True)
    sel = best
    w2 = w_of(frs["FD002"]["pf"], sel["FD002"]["c"], sel["FD002"]["gamma"])
    w44 = w_of(frs["FD004"]["pf"], sel["FD004_n4"]["c"], sel["FD004_n4"]["gamma"])
    tab2 = build_table(w2, 4)
    tab44 = build_table(w44, 4)
    sc2 = [1.0 / max(x, 1e-15) for x in w2]
    sc4 = [1.0 / max(x, 1e-15) for x in w44]
    t2, ti2e = find_tstar_enrich(tab2, frs["FD002"]["K0"], sc2)
    t4, ti4e = find_tstar_enrich(tab44, frs["FD004"]["K0"], sc4)
    res["enrich_A2"] = {
        "FD002_n4_inv_w_tstar": t2, "FD002_typeI": ti2e,
        "FD004_n4_inv_w_tstar": t4, "FD004_typeI": ti4e,
        "note": "None tstar means count-only (no f=2 pair fits)",
    }
    print("enrich", res["enrich_A2"], flush=True)

    res["elapsed_sec"] = round(time.time() - t0, 2)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print("WROTE", OUT, "elapsed", res["elapsed_sec"], flush=True)
    print(json.dumps({"selected_A1": best, "J_s1": J_s1, "deltaJ": best["J"] - J_s1, "enrich": res["enrich_A2"]}, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
