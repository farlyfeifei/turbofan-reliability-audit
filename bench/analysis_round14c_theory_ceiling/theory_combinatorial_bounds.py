#!/usr/bin/env python3
"""14C theory: combinatorial size bounds for design-based exact tests (public only)."""
from __future__ import annotations
import json, math, time
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
import sys, os
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from agents.audit_common import BoundState
from agents.r5_common import exact_test
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios

ALPHA = 0.05

def agent_input(cfg):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}

def anchors_and_frames(st):
    anchors = {}
    for ds in ["FD002", "FD004"]:
        pool = list(st.lost[(ds, "drop_s20")])
        def n_served(u):
            return sum(1 for (d, _), units in st.lost.items() if d == ds and u in units)
        anchors[ds] = min(pool, key=lambda u: (-n_served(u), u))
    frames = {}
    for ds in ["FD002", "FD004"]:
        frame = [u for u in st.lost[(ds, "drop_s11")] if u != anchors[ds]]
        frames[ds] = {"anchor": anchors[ds], "frame": frame, "M": len(frame), "cap": st.cap[ds]}
    return anchors, frames

def hyper_tail(M, K, n, fstar):
    if fstar > n or fstar > K or n > M:
        return 0.0
    denom = comb(M, n)
    if denom == 0:
        return 1.0
    s = 0
    for x in range(fstar, min(n, K) + 1):
        s += comb(K, x) * comb(M - K, n - x)
    return s / denom

def main():
    t0 = time.time()
    cfg = load_locked_config(); ai = agent_input(cfg); st = BoundState(ai)
    anchors, frames = anchors_and_frames(st)
    report = {
        "note": "公开信息 only；不读 labels。核心结论：对任意无放回 n-子集设计，max_{|A|<=cap} P(|S∩A|>=f*) >= Hypergeometric_tail(M,K=cap,n,f*)（对 A 均匀平均）。因此若该下界 > alpha，则不存在任何设计能在临界值 f* 上把第一类错误率压到 <= alpha。",
        "alpha": ALPHA,
        "anchors_public": anchors,
        "frames": {ds: {"M": frames[ds]["M"], "cap": frames[ds]["cap"], "anchor": frames[ds]["anchor"]} for ds in frames},
        "caps": dict(st.cap),
        "B_rem": st.B - 2,
    }
    table = {}
    for ds, info in frames.items():
        M, cap = info["M"], info["cap"]
        table[ds] = {}
        for n in range(1, 9):
            row = {"srs_rej_region": [], "fstar_feasible": {}}
            for fstar in range(0, n + 1):
                if exact_test(M, 0, cap, n, fstar, ALPHA)["reject"]:
                    row["srs_rej_region"].append(fstar)
            for fstar in range(1, n + 1):
                lb = hyper_tail(M, cap, n, fstar)
                row["fstar_feasible"][str(fstar)] = {
                    "avg_over_A_equals_hyper_tail": lb,
                    "impossible_for_all_designs": lb > ALPHA,
                }
            # min feasible f*
            mf = None
            for fstar in range(1, n + 1):
                if not row["fstar_feasible"][str(fstar)]["impossible_for_all_designs"]:
                    mf = fstar
                    break
            row["min_feasible_fstar_any_design"] = mf
            table[ds][str(n)] = row
    report["feasibility_table"] = table

    # Implications for 90% under planning: even with perfect ranking of failures,
    # if min f*=3 for n=4, power <= P(Hypergeom >=3 | K failures). Without labels K random.
    # Absolute combinatorial optimistic bound for a FIXED known failure set of size K:
    # power <= 1 if there exists a level-alpha test that rejects on some subsets intersecting F enough.
    implications = {
        "FD002_n4": {
            "min_feasible_fstar": table["FD002"]["4"]["min_feasible_fstar_any_design"],
            "srs_region": table["FD002"]["4"]["srs_rej_region"],
            "meaning": "n=4,cap=5,M=20 时任意设计都不可能在 f*=2 上控型 I；至少需要 f>=3 才能有可能。",
        },
        "FD004_n4": {
            "min_feasible_fstar": table["FD004"]["4"]["min_feasible_fstar_any_design"],
            "srs_region": table["FD004"]["4"]["srs_rej_region"],
            "meaning": "n=4,cap=4,M=19 时同样 f*=2 对所有设计不可行；临界至少 f>=3。",
        },
        "joint_90_percent_fixed_split_n4_4": {
            "requirement": "若两边独立且均需 f>=3 才拒绝，则 P18 = P2(F>=3)*P4(F>=3)。要 >=0.90，需要每边约 >=0.949（对称时）。",
            "srs_upper_if_K_known_formula": "P(F>=3) = Hypergeom_tail(M,K,n=4,f=3)；K 越大越高，但 K 受真实结局约束。",
        },
    }
    # For each n, can f*=2 ever work?
    f2 = {}
    for ds, info in frames.items():
        f2[ds] = {str(n): table[ds][str(n)]["fstar_feasible"].get("2") for n in range(2, 9)}
    report["fstar2_possibility"] = f2
    report["implications"] = implications
    report["seconds"] = time.time() - t0
    (OUT / "theory_combinatorial_bounds.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(implications, ensure_ascii=False, indent=2))
    print("seconds", report["seconds"])

if __name__ == "__main__":
    main()
