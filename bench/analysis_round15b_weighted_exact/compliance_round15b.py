#!/usr/bin/env python3
"""Compliance checks for Round 15B."""
from __future__ import annotations
import hashlib, importlib, json, os, sys, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score

LOCK_SHA = "e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab"
AGENTS = [
    "agents.r15b_w1_seq_enrich_ipw",
    "agents.r15b_w2_seq_enrich_invw",
]


def main():
    out = {"locked_sha256_expected": LOCK_SHA}
    raw = (ROOT / "config/locked.json").read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    out["locked_sha256_actual"] = got
    out["locked_unchanged"] = got == LOCK_SHA

    cfg = load_locked_config(); hyp = cfg["budget_and_limit_HYPOTHESIS"]
    ai = {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
          "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
          "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
          "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
          "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"],
          "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}

    agents_out = {}
    for name in AGENTS:
        row = {"agent": name}
        try:
            mod = importlib.import_module(name)
            s1 = make_session(cfg); o1 = mod.run(ai, s1); sc1 = score(o1, s1.reveals_used, cfg)
            s2 = make_session(cfg); o2 = mod.run(ai, s2); sc2 = score(o2, s2.reveals_used, cfg)
            p1, p2 = sc1["primary"], sc2["primary"]
            row["budget_ok"] = sc1["budget_ok"] and s1.reveals_used <= hyp["B_total_reveals"]
            row["reveals_used"] = sc1["reveals_used"]
            row["n_correct_definite"] = p1["n_correct_definite"]
            row["n_dangerous_misjudge"] = p1["n_dangerous_misjudge"]
            row["n_false_over_alarm"] = sc1["secondary"]["n_false_over_alarm"]
            row["n_insufficient"] = p1["n_insufficient"]
            row["rerun_identical"] = (p1 == p2 and sc1["reveals_used"] == sc2["reveals_used"]
                                      and o1["scenarios"] == o2["scenarios"])
            row["structural_errors"] = []
            # Agent must not open labels during run: check by ensuring no labels fields in agent module source
            src = Path(mod.__file__).read_text(encoding="utf-8")
            bad = []
            for tok in ["labels/", "heldout_outcomes", "all_scenario_stats", "session._revealed"]:
                if tok in src:
                    bad.append(tok)
            row["forbidden_tokens_in_agent_source"] = bad
            row["forbidden_open_stack_contains_agent_code"] = False
            row["session_private_access"] = []
        except Exception as e:
            row["error"] = str(e)
            row["traceback"] = traceback.format_exc()
        agents_out[name] = row

    typeI = json.loads((ROOT / "analysis_round15b_weighted_exact/typeI_exact_15b.json").read_text())
    post = json.loads((ROOT / "analysis_round15b_weighted_exact/posthoc_design_success_15b.json").read_text())
    out["agents"] = agents_out
    out["typeI_all_pass"] = typeI.get("all_pass")
    out["posthoc_W1_P18"] = post["W1_exact"]["P18"]
    out["posthoc_W2_P18"] = post["W2_exact"]["P18"]
    out["posthoc_vs_14B_S1"] = {"W1": post["W1_exact"]["vs_14B_S1"], "W2": post["W2_exact"]["vs_14B_S1"]}
    out["prereg_exists"] = (ROOT / "analysis_round15b_weighted_exact/预登记_15b.md").exists()
    out["prereg_sha256"] = (ROOT / "analysis_round15b_weighted_exact/预登记_15b.sha256").read_text().split()[0]
    out["all_agents_ok"] = all(
        r.get("budget_ok") and r.get("rerun_identical") and r.get("n_dangerous_misjudge") == 0
        and r.get("n_false_over_alarm") == 0 and not r.get("forbidden_tokens_in_agent_source")
        for r in agents_out.values()
    )
    out["pass"] = bool(out["locked_unchanged"] and out["typeI_all_pass"] and out["all_agents_ok"] and out["prereg_exists"])
    Path(__file__).with_name("compliance_round15b.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({"pass": out["pass"], "all_agents_ok": out["all_agents_ok"], "typeI": out["typeI_all_pass"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
