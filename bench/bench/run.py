#!/usr/bin/env python3
"""Run an audit agent against the locked local bench.

Usage:
  python -m bench.run --agent agents.baseline_random --out results/baseline_random.json
  python -m bench.run --agent agents.baseline_random --out results/baseline_random.json --compare results/other.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import compare_scores, score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turbofan audit agent bench runner")
    parser.add_argument("--agent", required=True, help="Python module path with run(agent_input, session)")
    parser.add_argument("--out", required=True, help="Score JSON output path")
    parser.add_argument("--compare", default=None, help="Optional previous score JSON to compare")
    parser.add_argument("--config", default=None, help="Override locked config path (default config/locked.json)")
    args = parser.parse_args(argv)

    cfg = load_locked_config(Path(args.config) if args.config else None)
    hyp = cfg["budget_and_limit_HYPOTHESIS"]

    agent_input = {
        "bench_id": cfg["bench_id"],
        "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
        "threshold": cfg["model"]["threshold"],
        "fill_rule": cfg["model"]["fill_rule"],
        "datasets": cfg["datasets"],
        "scenarios_ids": cfg["scenarios"],
        "N": cfg["N"],
        "B_total_reveals": hyp["B_total_reveals"],
        "L_rate": hyp["L_rate"],
        "hypothesis_warning": hyp["warning"],
        "random_seed": cfg["random_seed"],
        "scenarios": load_public_scenarios(cfg),
        "alarm_diff": load_public_alarm_diff(cfg),
    }

    session = make_session(cfg)
    mod = importlib.import_module(args.agent)
    if not hasattr(mod, "run"):
        raise SystemExit(f"agent module {args.agent} must define run(agent_input, session)")

    agent_output = mod.run(agent_input, session)
    # Attach global review list if agent provided only per-scenario
    if "review_units_global" not in agent_output:
        seen = []
        keys = set()
        for sc in agent_output.get("scenarios", []):
            for u in sc.get("review_units", []):
                key = (sc["dataset"], int(u))
                if key not in keys:
                    keys.add(key)
                    seen.append({"dataset": sc["dataset"], "unit": int(u)})
        agent_output["review_units_global"] = seen

    result = score(agent_output, reveals_used=session.reveals_used, config=cfg)
    result["agent"] = args.agent
    result["reveal_log"] = session.log_as_dicts()
    result["agent_output"] = agent_output

    if args.compare:
        old = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        result["comparison_to"] = str(args.compare)
        result["comparison"] = compare_scores(old, result)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    p = result["primary"]
    print("=== turbofan-audit-bench ===")
    print("agent:", args.agent)
    print("disclaimer:", cfg["reconstruction_disclaimer"])
    print(f"LOCKED HYPOTHESIS (not from teacher): B={hyp['B_total_reveals']} L_rate={hyp['L_rate']}")
    print(f"reveals_used={result['reveals_used']} budget_ok={result['budget_ok']}")
    print(
        f"primary: n_correct_definite={p['n_correct_definite']}/{p['n_definite']} "
        f"dangerous={p['n_dangerous_misjudge']} "
        f"dangerous_rate={p['dangerous_misjudge_rate']:.4f} "
        f"insufficient={p['n_insufficient']}"
    )
    if result.get("structural_errors"):
        print("structural_errors:", result["structural_errors"])
    if "comparison" in result:
        print("comparison:", result["comparison"])
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
