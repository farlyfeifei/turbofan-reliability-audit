#!/usr/bin/env python3
"""Round 4 POST-HOC AUDIT (part 6): why the PPI lower bound under-covers at n=5.
Compares the sample residual SD of subsets whose lower bound exceeds the true K with that of
subsets that cover. POST-HOC ONLY: reads labels/. No strategy reads this script."""
import itertools, json, math, statistics, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis_round4"))
import audit_d9_validity as a
cfg = json.loads((ROOT / "config/locked.json").read_text())
scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
ad = pd.read_csv(ROOT / "public/alarm_diff_table.csv"); lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
y_all = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
pf_all = {(r.dataset, int(r.unit)): float(r.prob_full) for r in ad.drop_duplicates(["dataset", "unit"]).itertuples()}
out = {"note": "事后审计；读取隐藏结局。策略运行时未读取。", "n": 5, "scenarios": {}}
for sc in scen:
    if sc["scenario_id"] != "drop_s11":
        continue
    ds = sc["dataset"]; lost = sorted(map(int, sc["lost_alarm_units"])); M = len(lost)
    pf = {u: pf_all[(ds, u)] for u in lost}; y = {u: y_all[(ds, u)] for u in lost}
    K = sum(y.values()); n = 5
    bad, good = [], []
    for S in itertools.combinations(lost, n):
        r = a.ppi(lost, pf, y, list(S))
        sd = r["se"] / (M / math.sqrt(n)) / math.sqrt(1 - n / M)
        (bad if r["K_lower"] > K else good).append(sd)
    out["scenarios"][f"{ds}/drop_s11"] = {
        "population_residual_sd": round(statistics.pstdev([y[u] - pf[u] for u in lost]), 3),
        "n_subsets_lower_gt_trueK": len(bad),
        "median_sample_residual_sd_when_lower_gt_trueK": round(statistics.median(bad), 3),
        "median_sample_residual_sd_when_covered": round(statistics.median(good), 3)}
(ROOT / "analysis_round4/audit_d9_mechanism.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
