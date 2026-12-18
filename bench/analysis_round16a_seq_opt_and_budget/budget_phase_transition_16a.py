#!/usr/bin/env python3
"""Ultra-fast budget phase B=8..14. n=3..8; full grid only for n<=4; sparse for n>=5."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)

from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup
from lib16a import (
    ALPHA, CAP, build_table, posthoc_power_count, ordered_paths_probs, size_trunc,
    h0_matrix, max_typeI_count_vec, min_fmin_ok_vec,
)

OUT = Path(__file__).resolve().with_name("budget_phase_transition_16a.json")
N_MAX = 8


def main():
    t0 = time.time()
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
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}

    frames, Hcache = {}, {}
    for ds in ["FD002", "FD004"]:
        s20 = st.lost[(ds, "drop_s20")]
        anchor = min(s20, key=lambda u: (-n_scenarios_served(st, ds, u), u))
        fr = sorted(u for u in st.lost[(ds, "drop_s11")] if u != anchor)
        frames[ds] = {
            "pf": np.array([pf[(ds, u)] for u in fr], float),
            "yt": np.array([Y[(ds, u)] for u in fr], int),
            "K0": CAP[ds], "M": len(fr),
        }
        Hcache[ds] = h0_matrix(len(fr), CAP[ds])
        print(ds, "M", len(fr), "H0", Hcache[ds].shape[0], flush=True)

    cache = {}

    def grids_for(n):
        if n <= 4:
            return [(c, g) for c in (0.8, 1.0) for g in (0.1, 0.3, 0.5, 0.8, 1.0, 1.35, 2.0, 2.3, 3.0)]
        if n <= 6:
            return [(0.8, g) for g in (0.3, 0.5, 1.0, 1.35, 2.0)]
        return []  # n>=7: PPS skipped; caller uses SRS

    def get_design(ds, n, kind):
        key = (ds, n, kind)
        if key in cache:
            return cache[key]
        fr = frames[ds]; H = Hcache[ds]
        best = None
        if kind == "PPS" and n >= 7:
            # Too costly; reuse SRS (exact TypeI, slightly lower power — conservative for phase transition)
            cache[key] = get_design(ds, n, "SRS")
            return cache[key]
        if kind == "SRS":
            cand_w = [(1.0, 0.0, [1.0] * fr["M"])]
        else:
            cand_w = [(c, g, [size_trunc(float(p), g, c) for p in fr["pf"]]) for c, g in grids_for(n)]
        for c, g, w in cand_w:
            tab = build_table(w, n)
            # Fast path: probe likely fmin first
            # try f from 3..n until TypeI ok; avoid full curve when possible
            fmin = None; ti = None
            for f in range(3, n + 1):
                tif = max_typeI_count_vec(tab, fr["K0"], f, H=H)
                if tif <= ALPHA + 1e-12:
                    fmin, ti = f, tif
                    break
            if fmin is None:
                continue
            pow_ = float(posthoc_power_count(tab, fr["yt"], fmin))
            row = {"c": c, "gamma": g, "fmin": int(fmin), "typeI": float(ti), "power": pow_, "w": w}
            if best is None or (fmin, -pow_) < (best["fmin"], -best["power"]):
                best = row
        cache[key] = best
        return best

    print("precompute", flush=True)
    for ds in ["FD002", "FD004"]:
        for n in range(3, N_MAX + 1):
            for kind in ("SRS", "PPS"):
                r = get_design(ds, n, kind)
                print(f"  {ds} n={n} {kind}:",
                      None if r is None else (r["fmin"], round(r["typeI"], 5), round(r["power"], 5)),
                      "t", round(time.time() - t0, 1), flush=True)
    print("precompute done", round(time.time() - t0, 2), flush=True)

    def seq_P18(B_rem, w2, n_max2, d4_by_n, fmin2_terminal):
        yt2 = frames["FD002"]["yt"]
        paths = ordered_paths_probs(w2, n_max2)
        p_both = p_r1 = 0.0
        for order, p in paths:
            f = 0; used = 0; r1 = False
            for m, i in enumerate(order, 1):
                f += int(yt2[i]); used = m
                if n_max2 == 4:
                    if m == 2 and f == 0: break
                    if m == 3 and f == 3: r1 = True; break
                    if m == 3 and f <= 1: break
                    if m == 4: r1 = (f >= fmin2_terminal)
                else:
                    if m == 2 and f == 0: break
                    need = max(3, fmin2_terminal)
                    if m >= 3 and f >= need and m < n_max2: r1 = True; break
                    if m == n_max2: r1 = (f >= fmin2_terminal)
            if not r1: continue
            des = get_design("FD002", used, "PPS")
            if des is not None and f < des["fmin"]:
                continue
            p_r1 += p
            n4 = B_rem - used
            pow4 = 0.0
            for k in range(min(n4, N_MAX), 2, -1):
                if k in d4_by_n:
                    pow4 = d4_by_n[k]; break
            p_both += p * pow4
        return float(p_both), float(p_r1)

    results = {
        "note": "事后预算敏感性；不改 locked.json。主盘 B=10。n=3..8；n<=4 全网格，n>=5 稀疏网格；分块 TypeI。",
        "locked_B": 10, "L_rate": 0.02, "alpha": ALPHA,
        "n_range": [3, N_MAX], "by_B": {},
    }

    for B in range(8, 15):
        B_rem = B - 2
        print(f"=== B={B} ===", flush=True)
        row = {"B": B, "B_rem": B_rem}
        best_srs = best_pps = None
        for n2 in range(3, min(N_MAX, B_rem - 3) + 1):
            n4 = B_rem - n2
            if n4 < 3: continue
            n4_eff = min(n4, N_MAX)
            for kind, holder in (("SRS", "best_srs"), ("PPS", "best_pps")):
                d2 = get_design("FD002", n2, kind)
                d4 = get_design("FD004", n4_eff, kind)
                if not d2 or not d4: continue
                P = d2["power"] * d4["power"]
                cand = {"n2": n2, "n4": n4, "n4_eff": n4_eff, "fmin2": d2["fmin"], "fmin4": d4["fmin"],
                        "typeI2": d2["typeI"], "typeI4": d4["typeI"], "P18": P}
                if kind == "PPS":
                    cand.update({"g2": d2["gamma"], "c2": d2["c"], "g4": d4["gamma"], "c4": d4["c"]})
                cur = best_srs if kind == "SRS" else best_pps
                if cur is None or P > cur["P18"]:
                    if kind == "SRS": best_srs = cand
                    else: best_pps = cand
        row["static_SRS_best"] = best_srs
        row["static_PPS_best"] = best_pps

        d4_by_n = {n: get_design("FD004", n, "PPS")["power"]
                   for n in range(3, N_MAX + 1) if get_design("FD004", n, "PPS")}
        best_seq = None
        for n_max2 in [n for n in (3, 4) if n <= B_rem - 3]:
            d2 = get_design("FD002", n_max2, "PPS")
            if not d2: continue
            P18, pr1 = seq_P18(B_rem, d2["w"], n_max2, d4_by_n, d2["fmin"])
            cand = {"n_max_FD002": n_max2, "g2": d2["gamma"], "c2": d2["c"], "fmin2": d2["fmin"],
                    "P_FD002": pr1, "P18": P18}
            if best_seq is None or P18 > best_seq["P18"]:
                best_seq = cand
        if B_rem >= 7:
            w2a = [size_trunc(float(p), 2.0, 0.7) for p in frames["FD002"]["pf"]]
            if max_typeI_count_vec(build_table(w2a, 4), 5, 3, H=Hcache["FD002"]) <= ALPHA + 1e-12:
                d4_a = dict(d4_by_n)
                w45 = [size_trunc(float(p), 0.81, 0.7) for p in frames["FD004"]["pf"]]
                tab45 = build_table(w45, 5)
                if max_typeI_count_vec(tab45, 4, 3, H=Hcache["FD004"]) <= ALPHA + 1e-12:
                    d4_a[5] = posthoc_power_count(tab45, frames["FD004"]["yt"], 3)
                w44 = [size_trunc(float(p), 3.688, 0.73) for p in frames["FD004"]["pf"]]
                tab44 = build_table(w44, 4)
                if max_typeI_count_vec(tab44, 4, 3, H=Hcache["FD004"]) <= ALPHA + 1e-12:
                    d4_a[4] = posthoc_power_count(tab44, frames["FD004"]["yt"], 3)
                P18, pr1 = seq_P18(B_rem, w2a, 4, d4_a, 3)
                cand = {"n_max_FD002": 4, "g2": 2.0, "c2": 0.7, "fmin2": 3,
                        "P_FD002": pr1, "P18": P18, "tag": "A1_weights"}
                if best_seq is None or P18 > best_seq["P18"]:
                    best_seq = cand
        row["sequential_best"] = best_seq
        results["by_B"][str(B)] = row
        print("  SRS", None if not best_srs else round(best_srs["P18"], 4),
              "PPS", None if not best_pps else round(best_pps["P18"], 4),
              "SEQ", None if not best_seq else round(best_seq["P18"], 4), flush=True)

    def first_cross(th, key):
        for B in range(8, 15):
            r = results["by_B"][str(B)].get(key)
            if r and r["P18"] >= th - 1e-15:
                return {"B": B, "P18": r["P18"], "detail": r}
        return None

    results["first_B_ge_90pct"] = {
        "static_SRS": first_cross(0.90, "static_SRS_best"),
        "static_PPS": first_cross(0.90, "static_PPS_best"),
        "sequential": first_cross(0.90, "sequential_best"),
    }
    results["first_B_ge_95pct"] = {
        "static_SRS": first_cross(0.95, "static_SRS_best"),
        "static_PPS": first_cross(0.95, "static_PPS_best"),
        "sequential": first_cross(0.95, "sequential_best"),
    }
    results["elapsed_sec"] = round(time.time() - t0, 2)
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float))
    print("WROTE", OUT, results["elapsed_sec"], flush=True)
    print(json.dumps({"ge90": results["first_B_ge_90pct"], "ge95": results["first_B_ge_95pct"]},
                     ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
