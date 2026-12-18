#!/usr/bin/env python3
"""Self-checks for isolation, over-budget failure, and determinism."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.protocol import BudgetExceededError, load_locked_config, make_session
from bench.score import score
from agents import baseline_random
from bench.protocol import load_public_alarm_diff, load_public_scenarios


def check_agent_cannot_need_labels() -> dict:
    """Public package paths used by agents must not include labels truth columns."""
    cfg = load_locked_config()
    public_csv = ROOT / cfg["paths"]["public_alarm_diff"]
    public_json = ROOT / cfg["paths"]["public_scenarios"]
    text_csv = public_csv.read_text(encoding="utf-8")
    text_json = public_json.read_text(encoding="utf-8")
    forbidden_tokens = [
        "y_fail_within_horizon",
        "new_false_negatives",
        "R_s",
        "recovered_true_positives",
    ]
    leaks = [t for t in forbidden_tokens if t in text_csv or t in text_json]
    return {
        "name": "public_inputs_have_no_outcome_fields",
        "pass": len(leaks) == 0,
        "leaks": leaks,
    }


def check_over_budget_fails() -> dict:
    cfg = load_locked_config()
    session = make_session(cfg)
    B = session.budget_B
    # Pick B+1 distinct existing units from public scenarios
    scenes = load_public_scenarios(cfg)
    units = []
    for sc in scenes:
        for u in sc["lost_alarm_units"]:
            key = (sc["dataset"], int(u))
            if key not in units:
                units.append(key)
            if len(units) > B:
                break
        if len(units) > B:
            break
    assert len(units) > B, "need more than B candidates for this check"
    failed = False
    err = None
    for i, (ds, u) in enumerate(units):
        try:
            session.reveal(ds, u)
        except BudgetExceededError as e:
            failed = True
            err = str(e)
            break
    return {
        "name": "over_budget_reveal_fails",
        "pass": failed and session.reveals_used == B,
        "reveals_used": session.reveals_used,
        "B": B,
        "error": err,
    }


def check_determinism() -> dict:
    cfg = load_locked_config()

    def once():
        session = make_session(cfg)
        agent_input = {
            "bench_id": cfg["bench_id"],
            "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"],
            "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"],
            "scenarios_ids": cfg["scenarios"],
            "N": cfg["N"],
            "B_total_reveals": cfg["budget_and_limit_HYPOTHESIS"]["B_total_reveals"],
            "L_rate": cfg["budget_and_limit_HYPOTHESIS"]["L_rate"],
            "hypothesis_warning": cfg["budget_and_limit_HYPOTHESIS"]["warning"],
            "random_seed": cfg["random_seed"],
            "scenarios": load_public_scenarios(cfg),
            "alarm_diff": load_public_alarm_diff(cfg),
        }
        out = baseline_random.run(agent_input, session)
        sc = score(out, session.reveals_used, cfg)
        # strip non-deterministic wall-clock-free but log-order sensitive fields for compare
        slim = {
            "primary": sc["primary"],
            "secondary": sc["secondary"],
            "per_scenario": [
                {
                    "dataset": p["dataset"],
                    "scenario_id": p["scenario_id"],
                    "decision": p["decision"],
                    "truth": p["truth"],
                }
                for p in sc["per_scenario"]
            ],
            "review": out["review_units_global"],
            "reveals_used": sc["reveals_used"],
        }
        return slim

    a = once()
    b = once()
    return {
        "name": "same_config_rerun_identical",
        "pass": a == b,
        "a_primary": a["primary"],
        "b_primary": b["primary"],
    }


def check_labels_path_not_in_public_tree() -> dict:
    public_root = ROOT / "public"
    found = list(public_root.rglob("*outcome*")) + list(public_root.rglob("*heldout*"))
    return {
        "name": "labels_not_under_public",
        "pass": len(found) == 0,
        "found": [str(p) for p in found],
    }


def main() -> int:
    checks = [
        check_agent_cannot_need_labels(),
        check_labels_path_not_in_public_tree(),
        check_over_budget_fails(),
        check_determinism(),
    ]
    out = {"checks": checks, "all_pass": all(c["pass"] for c in checks)}
    out_path = ROOT / "selfcheck" / "selfcheck_report.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("all_pass=", out["all_pass"])
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
