#!/usr/bin/env python3
"""Rerun consistency for r15a agents (same seed => identical JSON fields)."""
from __future__ import annotations
import importlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session

AGENTS = [
    "agents.r15a_a1_seq_fd004_first_fd002_n5",
    "agents.r15a_b1_stage3_then_transfer2",
    "agents.r15a_c1_seq_fd002_regionC_fd004_mild",
]

def canon(out):
    # stable comparable slice
    return json.dumps(out["scenarios"], sort_keys=True, ensure_ascii=False)

def main():
    cfg = load_locked_config(); hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai = {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
          "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
          "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
          "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
          "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
          "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}
    report = {}
    all_ok = True
    for name in AGENTS:
        mod = importlib.import_module(name)
        outs = []
        for _ in range(2):
            s = make_session(cfg)
            outs.append(mod.run(ai, s))
        ok = canon(outs[0]) == canon(outs[1])
        # also match saved result decisions
        saved = json.loads((ROOT / f"results/{name.split('.')[-1]}.json").read_text())
        saved_dec = [(x["dataset"], x["scenario_id"], x["decision"]) for x in saved["agent_output"]["scenarios"]]
        run_dec = [(x["dataset"], x["scenario_id"], x["decision"]) for x in outs[0]["scenarios"]]
        match_saved = saved_dec == run_dec
        report[name] = {"rerun_identical": ok, "matches_saved_result": match_saved}
        all_ok = all_ok and ok and match_saved
        print(name, report[name], flush=True)
    out = {"all_pass": all_ok, "agents": report}
    outp = Path(__file__).with_name("rerun_consistency_15a.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("WROTE", outp, "all_pass", all_ok)

if __name__ == "__main__":
    main()
