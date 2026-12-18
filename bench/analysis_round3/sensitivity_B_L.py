#!/usr/bin/env python3
"""敏感性分析，非锁定评测分数 (sensitivity analysis, NOT locked evaluation scores).

Does not modify config/locked.json or the evaluator. For each (B, L_rate) pair it writes a
COPY of locked.json with only budget_and_limit_HYPOTHESIS.B_total_reveals / L_rate changed
into analysis_round3/sensitivity/configs/, then runs agents in-process with that config
(equivalent to `python3 -m bench.run --config <copy>`), scoring with the bench's own
scorer. Outputs: analysis_round3/sensitivity/sensitivity_results.json and .csv
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score

LOCKED = ROOT / "config" / "locked.json"
OUT = ROOT / "analysis_round3" / "sensitivity"
CFG_DIR = OUT / "configs"

AGENTS = [
    "agents.baseline_random",
    "agents.conservative_no_review",
    "agents.shared_hard_priority",
    "agents.shared_highprob_fd002_focus",
    "agents.r3_d10_lookahead_confirm",
    "agents.r3_d9_ppi_more_labels",
]
B_GRID = [0, 2, 4, 5, 6, 8, 10, 12, 14, 16, 20, 30]
L_GRID = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05]


def agent_input(cfg):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {
        "bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
        "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
        "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
        "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
        "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
        "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg),
    }


def run(cfg, name):
    mod = importlib.import_module(name)
    sess = make_session(cfg)
    out = mod.run(agent_input(cfg), sess)
    return score(out, sess.reveals_used, cfg)


def main():
    sha_before = hashlib.sha256(LOCKED.read_bytes()).hexdigest()
    base = load_locked_config(LOCKED)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for B in B_GRID:
        for L in L_GRID:
            cfg = copy.deepcopy(base)
            cfg["budget_and_limit_HYPOTHESIS"]["B_total_reveals"] = B
            cfg["budget_and_limit_HYPOTHESIS"]["L_rate"] = L
            cfg["sensitivity_note"] = "敏感性分析，非锁定评测分数"
            cp = CFG_DIR / f"cfg_B{B}_L{L}.json"
            cp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            cfg = load_locked_config(cp)
            for name in AGENTS:
                try:
                    sc = run(cfg, name)
                    p = sc["primary"]
                    hard = [(x["dataset"], x["scenario_id"], x["truth"], x["decision"]) for x in sc["per_scenario"]
                            if x["decision"] != x["truth"] or x["decision"] == "证据不足"]
                    rows.append({
                        "label": "敏感性分析，非锁定评测分数",
                        "B": B, "L_rate": L, "agent": name,
                        "n_scenarios": sc["n_scenarios"], "n_true_over": sc["n_true_over"],
                        "n_correct_definite": p["n_correct_definite"],
                        "n_dangerous_misjudge": p["n_dangerous_misjudge"],
                        "n_insufficient": p["n_insufficient"],
                        "n_false_over_alarm": sc["secondary"]["n_false_over_alarm"],
                        "reveals_used": sc["reveals_used"],
                        "not_correct_or_insufficient": hard,
                        "structural_errors": sc["structural_errors"],
                    })
                except Exception as e:  # record failures rather than hide them
                    rows.append({"label": "敏感性分析，非锁定评测分数", "B": B, "L_rate": L, "agent": name, "error": repr(e)})
    sha_after = hashlib.sha256(LOCKED.read_bytes()).hexdigest()
    res = {"label": "敏感性分析，非锁定评测分数",
           "locked_sha256_before": sha_before, "locked_sha256_after": sha_after,
           "locked_unchanged": sha_before == sha_after,
           "B_grid": B_GRID, "L_grid": L_GRID, "agents": AGENTS, "rows": rows}
    (OUT / "sensitivity_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "sensitivity_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["标注", "B", "L_rate", "agent", "真超限场景数", "正确确定结论", "危险误判", "证据不足", "误报超限", "复核次数"])
        for r in rows:
            if "error" in r:
                w.writerow([r["label"], r["B"], r["L_rate"], r["agent"], "ERROR", r["error"]])
            else:
                w.writerow([r["label"], r["B"], r["L_rate"], r["agent"], r["n_true_over"], r["n_correct_definite"],
                            r["n_dangerous_misjudge"], r["n_insufficient"], r["n_false_over_alarm"], r["reveals_used"]])
    print("locked unchanged:", sha_before == sha_after, sha_after)
    print("rows", len(rows), "errors", sum("error" in r for r in rows))


if __name__ == "__main__":
    main()
