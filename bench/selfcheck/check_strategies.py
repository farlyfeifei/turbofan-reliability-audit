#!/usr/bin/env python3
"""Compliance check for audit strategies: forbidden reads, session internals, budget, determinism."""
from __future__ import annotations

import builtins
import hashlib
import importlib
import io
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score

AGENTS = ["agents.baseline_random", "agents.conservative_no_review", "agents.shared_hard_priority", "agents.pattern_group"]
FORBIDDEN_PATH = re.compile(r"(^|/)labels(/|$)|all_scenario_stats\.json|primary_sensor12_stats\.json|heldout_outcomes")
FORBIDDEN_SRC = ["labels/", "all_scenario_stats", "primary_sensor12_stats", "heldout_outcomes", "_labels"]


class GuardSession:
    """Wraps RevealSession; records reveal calls; flags access to private attrs."""

    def __init__(self, inner, flags):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_flags", flags)
        object.__setattr__(self, "_calls", [])

    def __getattr__(self, name):
        if name.startswith("_"):
            self._flags.append(f"accessed session.{name}")
        return getattr(self._inner, name)

    def reveal(self, ds, unit):
        y = self._inner.reveal(ds, unit)
        self._calls.append((ds, int(unit), y))
        return y

    def reveal_many(self, pairs):
        return {k: self.reveal(*k) for k in pairs}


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


def run_once(cfg, name):
    mod = importlib.import_module(name)
    session = make_session(cfg)
    flags, opened = [], []
    guard = GuardSession(session, flags)
    real_open, real_io_open, real_os_open = builtins.open, io.open, os.open

    def track(f):
        try:
            p = os.fspath(f)
            if isinstance(p, bytes):
                p = p.decode()
            opened.append(p)
        except Exception:
            pass

    def o1(f, *a, **k):
        track(f); return real_open(f, *a, **k)

    def o2(f, *a, **k):
        track(f); return real_io_open(f, *a, **k)

    def o3(f, *a, **k):
        track(f); return real_os_open(f, *a, **k)

    builtins.open, io.open, os.open = o1, o2, o3
    try:
        out = mod.run(agent_input(cfg), guard)
    finally:
        builtins.open, io.open, os.open = real_open, real_io_open, real_os_open
    sc = score(out, session.reveals_used, cfg)
    bad_files = [p for p in opened if FORBIDDEN_PATH.search(p)]
    distinct = {(d, u) for d, u, _ in guard._calls}
    slim = {
        "primary": sc["primary"], "reveals_used": sc["reveals_used"],
        "decisions": [(p["dataset"], p["scenario_id"], p["decision"]) for p in sc["per_scenario"]],
        "reveal_calls": guard._calls,
    }
    return {
        "slim": slim, "forbidden_files_opened": bad_files, "files_opened_during_agent": opened,
        "session_private_access": flags, "n_reveal_calls": len(guard._calls),
        "n_distinct_revealed": len(distinct), "budget_ok": sc["reveals_used"] <= session.budget_B,
        "structural_errors": sc["structural_errors"],
    }


def main():
    cfg = load_locked_config()
    report = {"locked_config_sha256": hashlib.sha256((ROOT / "config/locked.json").read_bytes()).hexdigest(), "agents": {}}
    for name in AGENTS:
        src_files = [ROOT / (name.replace(".", "/") + ".py")]
        if name != "agents.baseline_random":
            src_files.append(ROOT / "agents/audit_common.py")
        src_hits = []
        for f in src_files:
            txt = f.read_text(encoding="utf-8")
            for tok in FORBIDDEN_SRC + ["_revealed"]:
                for i, line in enumerate(txt.splitlines(), 1):
                    if tok in line and not line.strip().startswith("#") and '"""' not in line:
                        src_hits.append(f"{f.name}:{i}:{tok}")
        a = run_once(cfg, name)
        b = run_once(cfg, name)
        report["agents"][name] = {
            "source_token_hits": src_hits,
            "forbidden_files_opened": a["forbidden_files_opened"],
            "files_opened_during_agent": a["files_opened_during_agent"],
            "session_private_access": a["session_private_access"],
            "reveals_used": a["slim"]["reveals_used"],
            "budget_ok": a["budget_ok"],
            "structural_errors": a["structural_errors"],
            "rerun_identical": a["slim"] == b["slim"],
            "primary": a["slim"]["primary"],
        }
    out = ROOT / "results/strategy_compliance_check.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
