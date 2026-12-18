#!/usr/bin/env python3
"""Round-5 POST-HOC audit (after strategies were run). Reads labels/ via bench.protocol.make_session,
which is only acceptable after the fact; strategies themselves never read it.

For each round-5 version, replace agent_input['random_seed'] by 0..N-1 (the sampling seed only; the
locked config file is not modified), run the agent in-process with a fresh session, score with
bench.score, and tabulate the distribution of the four metrics over sampling seeds.
Also computes the exact probability over the SRS design by enumeration where the schedule before
sampling is deterministic (V1, V2).
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score

N_SEEDS = 2000


def agent_input(cfg, seed=None):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {
        "bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
        "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
        "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
        "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
        "hypothesis_warning": hyp["warning"],
        "random_seed": cfg["random_seed"] if seed is None else seed,
        "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg),
    }


def run(cfg, mod, seed=None):
    s = make_session(cfg)
    out = mod.run(agent_input(cfg, seed), s)
    return score(out, s.reveals_used, cfg)


def metrics(sc):
    p = sc["primary"]
    return (p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], sc["secondary"]["n_false_over_alarm"])


def main():
    cfg = load_locked_config()
    res = {"note": "POST-HOC audit; reads hidden outcomes through the evaluator session; sampling seed varied, locked config unchanged",
           "n_seeds": N_SEEDS, "versions": {}}
    for name in ["agents.r5_v1_anchor_srs_split", "agents.r5_v2_conservative_then_srs", "agents.r5_v3_anytime_srs"]:
        mod = importlib.import_module(name)
        locked = metrics(run(cfg, mod))
        cnt = Counter()
        insuff = Counter()
        for seed in range(N_SEEDS):
            sc = run(cfg, mod, seed)
            cnt[metrics(sc)] += 1
            insuff[tuple(sorted((p["dataset"], p["scenario_id"]) for p in sc["per_scenario"] if p["decision"] == "证据不足"))] += 1
        dist = {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(cnt.items())}
        res["versions"][name] = {
            "locked_seed": cfg["random_seed"], "locked_metrics": locked,
            "distribution_over_seeds": dist,
            "share_correct_18": sum(v for k, v in cnt.items() if k[0] == 18) / N_SEEDS,
            "share_dangerous_gt0": sum(v for k, v in cnt.items() if k[1] > 0) / N_SEEDS,
            "share_false_over_gt0": sum(v for k, v in cnt.items() if k[3] > 0) / N_SEEDS,
            "insufficient_scenarios": {";".join(f"{a}/{b}" for a, b in k) or "(none)": v for k, v in insuff.items()},
        }
        print(name, "locked", locked, dist)

    # Exact enumeration for V1 and V2 (schedule before sampling does not depend on sampling seed).
    import pandas as pd
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    scen = {(s["dataset"], s["scenario_id"]): sorted(s["lost_alarm_units"]) for s in load_public_scenarios(cfg)}
    sys.path.insert(0, str(ROOT))
    from agents.r5_common import exact_test

    def exact_reject_prob(ds, sid, pre, n, alpha=0.05):
        lost = scen[(ds, sid)]
        rem = [u for u in lost if u not in pre]
        k_prev = sum(Y[(ds, u)] for u in pre)
        cap = {"FD002": 5, "FD004": 4}[ds]
        tot = 0
        rej = 0
        for S in combinations(rem, n):
            tot += 1
            f = sum(Y[(ds, u)] for u in S)
            if exact_test(len(rem), k_prev, cap, n, f, alpha)["reject"]:
                rej += 1
        return rej / tot, rej, tot

    ex = {}
    # V1: anchors FD002 62, FD004 67 (from locked run trace); 4 + 4 samples
    p2, r2, t2 = exact_reject_prob("FD002", "drop_s11", [62], 4)
    p4, r4, t4 = exact_reject_prob("FD004", "drop_s11", [67], 4)
    ex["V1"] = {"P_reject_FD002_s11": p2, "P_reject_FD004_s11": p4, "P_correct_18": p2 * p4,
                "P_correct_17": p2 * (1 - p4) + (1 - p2) * p4, "P_correct_16": (1 - p2) * (1 - p4),
                "counts": {"FD002": [r2, t2], "FD004": [r4, t4]}}
    # V2: d10 schedule reveals FD002 41 before sampling; n=3
    p2b, r2b, t2b = exact_reject_prob("FD002", "drop_s11", [41], 3)
    ex["V2"] = {"P_reject_FD002_s11": p2b, "counts": [r2b, t2b],
                "assumption": "FD004/drop_s11 conservatively proved and all other scenarios settled, as in locked run"}
    res["exact_enumeration"] = ex
    print(json.dumps(ex, indent=1))
    (Path(__file__).parent / "posthoc_seed_sensitivity.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
