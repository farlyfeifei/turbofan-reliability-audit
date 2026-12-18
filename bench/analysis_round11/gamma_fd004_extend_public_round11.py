"""Round-11 PUBLIC-ONLY design calculation (reads only public/ files; no labels, no frozen truth).
Extension of gamma_by_dataset_public_round11: FD004 planning P(correct) was still increasing at the grid edge 1.20,
so FD004 is evaluated for gamma in {1.25, 1.30, ..., 3.00} to find where its rejection region shrinks.
Same selection rule: maximise FD004 planning P(drop_s11 correctly judged 超限) over the union of both grids; ties -> smaller gamma.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis_round9"))
from pps_gamma_public_round9 import evaluate

EXT = [round(1.25 + 0.05 * i, 2) for i in range(36)]
if __name__ == "__main__":
    t0 = time.time()
    base = json.loads(Path(__file__).with_name("gamma_by_dataset_public_round11.json").read_text())
    res = {"note": "public-only; FD004 extension; conditional on both anchors returning 0", "grid_extension": EXT}
    for g in EXT:
        r = evaluate("FD004", 4, g, 0)
        res[f"FD004|gamma={g}"] = r
    allg = [(g, base[f"FD004|gamma={g}"]) for g in base["grid"]] + [(g, res[f"FD004|gamma={g}"]) for g in EXT]
    best = None
    for g, r in allg:
        if best is None or r["plan_P_correct"] > best[1]["plan_P_correct"] + 1e-12:
            best = (g, r)
    res["selected_FD004"] = {"gamma": best[0], "plan_P_correct": best[1]["plan_P_correct"], "rejection_region_f": best[1]["rejection_region_f"]}
    print([(g, r["rejection_region_f"], round(r["plan_P_correct"], 4)) for g, r in allg if g >= 1.0])
    print(res["selected_FD004"], "%.0fs" % (time.time() - t0))
    out = Path(__file__).with_suffix(".json")
    assert not out.exists()
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
