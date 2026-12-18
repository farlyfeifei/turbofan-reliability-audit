"""Round-11 PUBLIC-ONLY design calculation (reads only public/ files; no labels, no frozen truth).
Dataset-specific gamma for sequential PPS without replacement, size w = prob_full ** gamma.
Reuses the round-9 public evaluator. Conditional on both V1 anchors returning 0, n = 4 per dataset.
For each dataset, grid gamma in {0.00, 0.05, ..., 1.20}; choose the gamma maximising that dataset's planning
P(drop_s11 correctly judged 超限); ties -> smaller gamma. Planning power is not a guarantee.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis_round9"))
from pps_gamma_public_round9 import evaluate

GRID = [round(0.05 * i, 2) for i in range(25)]
if __name__ == "__main__":
    t0 = time.time()
    res = {"note": "public-only; conditional on both anchors returning 0; planning model Bernoulli(prob_full)", "grid": GRID}
    for ds in ["FD002", "FD004"]:
        for g in GRID:
            r = evaluate(ds, 4, g, 0)
            res[f"{ds}|gamma={g}"] = r
        print(ds, "done", "%.0fs" % (time.time() - t0), flush=True)
    sel = {}
    for ds in ["FD002", "FD004"]:
        best = None
        for g in GRID:
            v = res[f"{ds}|gamma={g}"]["plan_P_correct"]
            if best is None or v > best[1] + 1e-12:
                best = (g, v)
        sel[ds] = {"gamma": best[0], "plan_P_correct": best[1], "rejection_region_f": res[f"{ds}|gamma={best[0]}"]["rejection_region_f"]}
    res["selected"] = sel
    res["plan_joint_selected"] = sel["FD002"]["plan_P_correct"] * sel["FD004"]["plan_P_correct"]
    for ds in ["FD002", "FD004"]:
        print(ds, [(g, res[f"{ds}|gamma={g}"]["rejection_region_f"], round(res[f"{ds}|gamma={g}"]["plan_P_correct"], 4)) for g in GRID])
    print(json.dumps(sel), res["plan_joint_selected"])
    out = Path(__file__).with_suffix(".json")
    assert not out.exists()
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
