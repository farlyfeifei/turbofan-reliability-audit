#!/usr/bin/env python3
"""Round-5 POST-HOC check of the argument about guaranteed decisions (reads labels/ and frozen truth
statistics; only for after-the-fact auditing, never used by strategies).

Questions:
 A. Conservative decisions: minimal number of reveals returning 1 needed to prove each drop_s11 超限.
 B. Exact hypergeometric SRS test at alpha: minimal n such that "all sampled = 1" rejects H0 K <= cap,
    and the minimal number of returned 1s among those n (critical f), for the remaining population after
    removing the engines actually revealed before sampling.
 C. Budget: reveals returning 0 that are needed to settle drop_s20 scenarios (public lost lists + outcomes).
 D. Does the argument depend on B and L_rate? Recompute A-C on a grid (sensitivity, not locked scores).
"""
from __future__ import annotations

import json
import math
from itertools import combinations
from math import comb
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def cap_of(N, L):
    c = int(math.floor(L * N + 1e-12))
    while (c + 1) / N <= L:
        c += 1
    while c / N > L:
        c -= 1
    return c


def tail_ge(M, K, n, f):
    if K <= 0:
        return 1.0 if f <= 0 else 0.0
    return sum(comb(K, x) * comb(M - K, n - x) for x in range(f, min(n, K) + 1) if 0 <= n - x <= M - K) / comb(M, n)


def main():
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
    L = {(s["dataset"], s["scenario_id"]): sorted(s["lost_alarm_units"]) for s in scen}
    stats = json.loads((ROOT / "frozen/all_scenario_stats.json").read_text())
    truth = {(s["dataset"], s["scenario_id"]): s for s in stats}
    N = {"FD002": 259, "FD004": 248}
    res = {"note": "POST-HOC argument check; reads hidden outcomes"}

    def analyse(B, Lr, alpha=0.05):
        out = {"B": B, "L_rate": Lr, "alpha": alpha, "scenarios": {}}
        need_pos_total = 0
        zero_needed = 0
        for ds in ["FD002", "FD004"]:
            cap = cap_of(N[ds], Lr)
            for sid in sorted({s for (d, s) in L if d == ds}):
                lost = L[(ds, sid)]
                K = sum(Y[(ds, u)] for u in lost)
                t = "超限" if K / N[ds] > Lr else "未超限"
                out["scenarios"][f"{ds}/{sid}"] = {"M": len(lost), "K_posthoc": K, "cap": cap, "truth_posthoc": t}
        for ds in ["FD002", "FD004"]:
            cap = cap_of(N[ds], Lr)
            s = out["scenarios"][f"{ds}/drop_s11"]
            if s["truth_posthoc"] == "超限":
                need_pos_total += cap + 1
            # SRS: min n with all-ones rejection, and min critical f over n
            M = s["M"]
            best = None
            rows = []
            for n in range(1, min(B, M) + 1):
                crit = None
                for f in range(0, n + 1):
                    if tail_ge(M, cap, n, f) <= alpha:
                        crit = f
                        break
                rows.append({"n": n, "crit_f": crit})
                if crit is not None and best is None:
                    best = {"n": n, "crit_f": crit}
            s["srs_rows"] = rows
            s["srs_min_n_rejectable"] = best
            # drop_s20: conservative 未超限 needs upper count <= cap -> number of Y=0 needed
            s20 = out["scenarios"][f"{ds}/drop_s20"]
            if s20["truth_posthoc"] == "未超限" and s20["M"] > cap:
                zeros_avail = s20["M"] - s20["K_posthoc"]
                s20["zeros_needed_for_conservative_not_over"] = s20["M"] - cap
                s20["zeros_available_posthoc"] = zeros_avail
                zero_needed += s20["M"] - cap
        out["conservative_min_ones_to_prove_all_true_over_drop_s11"] = need_pos_total
        out["conservative_zero_reveals_needed_for_drop_s20"] = zero_needed
        out["conservative_budget_needed_lower_bound"] = need_pos_total + zero_needed
        out["conservative_18_possible_by_budget"] = need_pos_total + zero_needed <= B
        return out

    res["locked"] = analyse(10, 0.02)
    grid = []
    for B in [8, 10, 12, 14]:
        for Lr in [0.01, 0.02, 0.03, 0.05]:
            a = analyse(B, Lr)
            true_over = [k for k, v in a["scenarios"].items() if v["truth_posthoc"] == "超限"]
            grid.append({"B": B, "L_rate": Lr, "true_over_posthoc": true_over,
                         "min_ones_prove_true_over": a["conservative_min_ones_to_prove_all_true_over_drop_s11"],
                         "zero_reveals_for_drop_s20": a["conservative_zero_reveals_needed_for_drop_s20"],
                         "conservative_budget_lower_bound": a["conservative_budget_needed_lower_bound"],
                         "conservative_all_correct_possible_by_budget": a["conservative_budget_needed_lower_bound"] <= B,
                         "srs_min": {k: v.get("srs_min_n_rejectable") for k, v in a["scenarios"].items() if k.endswith("drop_s11")}})
    res["grid_sensitivity_not_locked"] = grid
    (OUT / "argument_check_round5.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    lk = res["locked"]
    for k, v in lk["scenarios"].items():
        if v["M"] >= 5:
            print(k, {kk: vv for kk, vv in v.items() if kk != "srs_rows"})
    print({k: v for k, v in lk.items() if k.startswith("conservative")})
    for g in grid:
        print(g)


if __name__ == "__main__":
    main()
