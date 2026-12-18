"""Round-10 PUBLIC-ONLY design calculation (reads only public/ files; no labels, no frozen truth).
Reuses the round-9 public evaluator (analysis_round9/pps_gamma_public_round9.evaluate): sequential PPS without
replacement, size w = prob_full ** gamma, exact design-based test, planning model Bernoulli(public prob_full),
conditional on both V1 anchors returning 0, n = 4 per dataset.
Candidate gamma values: 0.30, 0.35, ..., 0.95 (step 0.05); round-9 grid values 0, 0.25, 0.5, 1 recomputed for reference.
Planning power is not a guarantee.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis_round9"))
from pps_gamma_public_round9 import evaluate

GRID = [round(0.30 + 0.05 * i, 2) for i in range(14)]
REF = [0, 0.25, 0.5, 1]
if __name__ == "__main__":
    t0 = time.time()
    res = {"note": "public-only; conditional on both anchors returning 0; planning model Bernoulli(prob_full)", "grid": GRID}
    joint = {}
    for g in sorted(set(GRID + REF)):
        a = evaluate("FD002", 4, g, 0); b = evaluate("FD004", 4, g, 0)
        res[f"FD002|gamma={g}"] = a; res[f"FD004|gamma={g}"] = b
        joint[str(g)] = a["plan_P_correct"] * b["plan_P_correct"]
        print(g, "FD002", a["rejection_region_f"], round(a["plan_P_correct"], 4), "FD004", b["rejection_region_f"],
              round(b["plan_P_correct"], 4), "joint", round(joint[str(g)], 4), "%.0fs" % (time.time() - t0), flush=True)
    res["plan_joint_correct_both"] = joint
    out = Path(__file__).with_suffix(".json")
    assert not out.exists()
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
