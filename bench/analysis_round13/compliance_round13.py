#!/usr/bin/env python3
"""Round-13 compliance check (copy of analysis_round12/compliance_round12.py with round-13 agent list) (new file; does not overwrite earlier compliance reports).

For each checked agent:
  - wrap session to flag access to private attributes (e.g. _revealed, _labels)
  - track files opened during agent.run (labels/, frozen truth stats)
  - static scan of agent source + imported r3 helpers for forbidden tokens
  - budget and structural errors
  - determinism: two runs identical
Writes analysis_round13/compliance_round13.json
"""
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

AGENTS = [
    "agents.r13_q5_anchor_pps_fine_truncated_size",
    "agents.r12_q4_anchor_pps_truncated_size",
    "agents.r11_q3_anchor_pps_by_dataset_gamma",
    "agents.r10_q2_anchor_pps_gamma065",
    "agents.r9_q1_anchor_pps_gamma05",
    "agents.r5_v1_anchor_srs_split",
    "agents.r7_s1_anchor_stratified",
    "agents.r8_s3_exclusive_only_srs",
    "agents.shared_hard_priority",
]
FORBIDDEN_PATH = re.compile(r"(^|/)labels(/|$)|all_scenario_stats\.json|primary_sensor12_stats\.json|heldout_outcomes|unit_audit_table")
TOKENS = ["labels/", "all_scenario_stats", "primary_sensor12_stats", "heldout_outcomes", "_labels", "_revealed", "unit_audit_table", "results/"]


class GuardSession:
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
    flags, opened, stacks = [], [], []
    guard = GuardSession(session, flags)
    real_open, real_io_open, real_os_open = builtins.open, io.open, os.open

    def track(f):
        try:
            p = os.fspath(f)
            if isinstance(p, bytes):
                p = p.decode()
            opened.append(p)
            if FORBIDDEN_PATH.search(p):
                import traceback
                stacks.append([l.strip() for l in traceback.format_stack()[-6:-1]])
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
    bad = [p for p in opened if FORBIDDEN_PATH.search(p)]
    agent_frames = [s for s in stacks if any("/agents/" in fr for fr in s)]
    slim = {
        "primary": sc["primary"], "reveals_used": sc["reveals_used"],
        "decisions": [(p["dataset"], p["scenario_id"], p["decision"]) for p in sc["per_scenario"]],
        "reveal_calls": guard._calls,
    }
    return {"slim": slim, "forbidden_files_opened": bad, "forbidden_open_from_agent_code": agent_frames,
            "session_private_access": flags, "budget_ok": sc["reveals_used"] <= session.budget_B,
            "structural_errors": sc["structural_errors"], "false_over_alarm": sc["secondary"]["n_false_over_alarm"]}


def src_scan(name):
    files = [ROOT / (name.replace(".", "/") + ".py"), ROOT / "agents/audit_common.py", ROOT / "agents/r3_common.py",
             ROOT / "agents/r3_d7_anytime_hypergeom.py", ROOT / "agents/r3_d9_ppi_residual.py", ROOT / "agents/r3_d9_ppi_more_labels.py",
             ROOT / "agents/r5_common.py", ROOT / "agents/r3_d10_lookahead_confirm.py",
             ROOT / "agents/r6_common.py", ROOT / "agents/r5_v1_anchor_srs_split.py",
             ROOT / "agents/r7_common.py", ROOT / "agents/r7_s1_anchor_stratified.py",
             ROOT / "agents/r7_s2_stratified_anchor_in_sample.py", ROOT / "agents/r7_c1_split_check_ppi.py",
             ROOT / "agents/r9_common.py", ROOT / "agents/r12_q4_anchor_pps_truncated_size.py",
             ROOT / "agents/r13_q5_anchor_pps_fine_truncated_size.py"]
    hits = []
    for f in files:
        if not f.exists():
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            st = line.strip()
            for tok in TOKENS:
                if tok in line:
                    kind = "comment_or_docstring" if (st.startswith("#") or st.startswith('"""') or "Never reads" in line or "never" in line) else "code"
                    hits.append(f"{f.name}:{i}:{tok}:{kind}")
    return hits


def main():
    cfg = load_locked_config()
    report = {"note": "round-13 compliance check", "locked_config_sha256": hashlib.sha256((ROOT / "config/locked.json").read_bytes()).hexdigest(), "agents": {}}
    for name in AGENTS:
        a = run_once(cfg, name)
        b = run_once(cfg, name)
        report["agents"][name] = {
            "source_token_hits": src_scan(name),
            "forbidden_files_opened_during_run": a["forbidden_files_opened"],
            "forbidden_open_stack_contains_agent_code": bool(a["forbidden_open_from_agent_code"]),
            "session_private_access": a["session_private_access"],
            "reveals_used": a["slim"]["reveals_used"],
            "budget_ok": a["budget_ok"],
            "structural_errors": a["structural_errors"],
            "rerun_identical": a["slim"] == b["slim"],
            "primary": a["slim"]["primary"],
            "matches_saved_results_decisions": a["slim"]["decisions"] == [
                (p["dataset"], p["scenario_id"], p["decision"]) for p in json.loads((ROOT / "results" / (name.split(".")[1] + ".json")).read_text())["per_scenario"]],
            "n_false_over_alarm": a["false_over_alarm"],
        }
    out = ROOT / "analysis_round13/compliance_round13.json"
    assert not out.exists()
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in report["agents"].items():
        print(k, "priv=", v["session_private_access"], "agent_open=", v["forbidden_open_stack_contains_agent_code"],
              "budget=", v["reveals_used"], v["budget_ok"], "same=", v["rerun_identical"], "saved=", v["matches_saved_results_decisions"], "false_over=", v["n_false_over_alarm"],
              "code_hits=", [h for h in v["source_token_hits"] if h.endswith(":code")])
    print("sha", report["locked_config_sha256"])


if __name__ == "__main__":
    main()
