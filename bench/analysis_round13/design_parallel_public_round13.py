"""Round-13 PUBLIC-ONLY design calculation, parallel driver (new file). Uses evaluate_w from
design_vec3c_public_round13.py (vectorised, checked against the round-12 evaluator). Same candidates, splits and
planning model as design_public_round13.py. Each (dataset, n) block is computed in a separate process and written to
analysis_round13/parts_round13/<ds>_n<n>.json (new files); then combined into design_parallel_public_round13.json.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design_vec3c_public_round13 as D

PARTS = HERE / "parts_round13"
SPLITS = D.SPLITS


def block(args):
    ds, n = args
    t0 = time.time()
    out = {}
    for fam, par, w in D.candidates(ds):
        r = D.evaluate_w(ds, n, w)
        out[f"{ds}|n={n}|{fam}|{json.dumps(par, sort_keys=True)}"] = {"family": fam, "params": par, "n": n, **r}
    p = PARTS / f"{ds}_n{n}.json"
    assert not p.exists()
    p.write_text(json.dumps(out, ensure_ascii=False))
    return ds, n, round(time.time() - t0)


if __name__ == "__main__":
    PARTS.mkdir(exist_ok=False)
    jobs = [(ds, n) for n in [6, 5, 4, 3, 2] for ds in ["FD002", "FD004"]]
    with Pool(6) as pool:
        for r in pool.imap_unordered(block, jobs):
            print("block", r, flush=True)
    table = {}
    res = {"note": __doc__}
    for f in sorted(PARTS.glob("*.json")):
        for k, v in json.loads(f.read_text()).items():
            res[k] = v
            ds, nn, fam, par = k.split("|")
            table[(ds, int(nn[2:]), fam, par)] = v
    summary = {}
    for n2, n4 in SPLITS:
        row = {"split": [n2, n4]}
        row["Q4_size_joint"] = table[("FD002", n2, "Q4", json.dumps({"c": 0.8, "gamma": 1.35}, sort_keys=True))]["plan_P_correct"] * \
             table[("FD004", n4, "Q4", json.dumps({"c": 0.8, "gamma": 2.3}, sort_keys=True))]["plan_P_correct"]
        best = {}
        for ds, n in [("FD002", n2), ("FD004", n4)]:
            xs = [(k, v) for k, v in table.items() if k[0] == ds and k[1] == n]
            k, v = max(xs, key=lambda kv: (round(kv[1]["plan_P_correct"], 12), kv[0][2] == "Q4"))
            best[ds] = {"family": k[2], "params": json.loads(k[3]), "plan_P_correct": v["plan_P_correct"], "rejection_region_f": v["rejection_region_f"]}
        row["best_per_dataset"] = best
        row["best_joint"] = best["FD002"]["plan_P_correct"] * best["FD004"]["plan_P_correct"]
        summary[f"{n2}-{n4}"] = row
        print(json.dumps(row, ensure_ascii=False), flush=True)
    res["summary_by_split"] = summary
    out = HERE / "design_parallel_public_round13.json"
    assert not out.exists()
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
