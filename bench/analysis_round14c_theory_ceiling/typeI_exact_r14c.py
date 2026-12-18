#!/usr/bin/env python3
"""Fast exact type-I size check for r14c M1/M2 (posthoc; uses public weights only for size)."""
from __future__ import annotations
import itertools, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
import sys, os
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from agents.audit_common import BoundState
from agents.r9_common import subset_probabilities, pps_exact_test
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios
import importlib

ALPHA = 0.05

def agent_input(cfg):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}

def main():
    t0 = time.time()
    cfg = load_locked_config(); ai = agent_input(cfg)
    from bench.protocol import make_session
    out = importlib.import_module("agents.r14c_m1_mix_pm_trunc").run(ai, make_session(cfg))
    frames = {}
    for sc in out["scenarios"]:
        if sc["scenario_id"] != "drop_s11":
            continue
        d = sc["diagnostics"]; ds = sc["dataset"]
        frames[ds] = {"frame": d["r14c_frame"], "n": d["r14c_n"], "cap": d["cap"], "a": d["r14c_a_mix"], "c": d["r14c_c"], "g": d["r14c_gamma"]}
    df = ai["alarm_diff"]
    pf, pm = {}, {}
    for r in df.itertuples():
        pf[(str(r.dataset), int(r.unit))] = float(r.prob_full)
        pm[(str(r.dataset), int(r.unit))] = float(r.prob_missing)

    def wlist(ds, a, c, g):
        return [min((1-a)*pf[(ds,u)] + a*pm[(ds,u)], c)**g for u in frames[ds]["frame"]]

    report = {}
    for kind, a, cmap in [("M1", 0.1, {"FD002":0.55,"FD004":0.7}), ("M2", 0.05, {"FD002":0.55,"FD004":0.7})]:
        report[kind] = {}
        for ds, info in frames.items():
            frame = info["frame"]; n = info["n"]; cap = info["cap"]
            w = wlist(ds, a, cmap[ds], 3.15)
            # rejection via exact
            rej = [f for f in range(n+1) if pps_exact_test(w, 0, cap, n, f, ALPHA)["reject"]]
            probs = subset_probabilities(w, n)
            masks = list(probs.keys()); pv = [probs[m] for m in masks]
            # precompute popcount intersections via bits
            max_size = 0.0
            M = len(frame)
            # For each A, compute quickly
            for kk in range(0, cap+1):
                for A in itertools.combinations(range(M), kk):
                    am = 0
                    for i in A: am |= 1 << i
                    p = 0.0
                    for m, pr in zip(masks, pv):
                        if (m & am).bit_count() >= 0:  # always
                            f = (m & am).bit_count()
                            if f in rej:
                                p += pr
                    if p > max_size:
                        max_size = p
                        if max_size > ALPHA + 1e-9:
                            break
                if max_size > ALPHA + 1e-9:
                    break
            # Actually we must finish full max — don't break early for reporting max
            # Recompute full max properly without early break
            max_size = 0.0
            for kk in range(0, cap+1):
                for A in itertools.combinations(range(M), kk):
                    am = 0
                    for i in A: am |= 1 << i
                    p = 0.0
                    for m, pr in zip(masks, pv):
                        if (m & am).bit_count() in rej:
                            p += pr
                    if p > max_size:
                        max_size = p
            report[kind][ds] = {"rej": rej, "max_typeI": max_size, "within_alpha": max_size <= ALPHA + 1e-12}
            print(kind, ds, report[kind][ds], flush=True)
    report["seconds"] = time.time()-t0
    (OUT/"typeI_exact_r14c.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("WROTE", report["seconds"])

if __name__ == "__main__":
    main()
