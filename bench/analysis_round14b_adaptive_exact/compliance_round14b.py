#!/usr/bin/env python3
"""Compliance checks for round 14B."""
from __future__ import annotations
import ast, hashlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

AGENTS = [
    "agents/r14b_common.py",
    "agents/r14b_s1_seq_fd002_q4_fd004_mild_n5.py",
    "agents/r14b_s2_twostage_equal_then_transfer.py",
]
FORBIDDEN = ["labels/", "frozen/all_scenario_stats", "frozen/primary_sensor12", "session._", "heldout_outcomes"]

def main():
    out = {"locked_sha256": hashlib.sha256((ROOT/"config/locked.json").read_bytes()).hexdigest()}
    out["locked_ok"] = out["locked_sha256"] == "e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab"
    out["prereg_sha256"] = hashlib.sha256((ROOT/"analysis_round14b_adaptive_exact/预登记_14b.md").read_bytes()).hexdigest()
    src_ok = True
    details = []
    for rel in AGENTS:
        text = (ROOT/rel).read_text()
        bad = [f for f in FORBIDDEN if f in text]
        # allow mentions in comments of 预登记 path only
        bad = [b for b in bad if b not in ("labels/",) or "不读" not in text]
        # stricter: parse and ensure no open of labels
        hits = []
        for f in FORBIDDEN:
            if f in text and not (f == "labels/" and "不读 labels" in text.replace(" ", "")):
                # count occurrences not in the notes strings about 不读
                if f in text:
                    hits.append(f)
        # manual: these agents should not contain labels/ or frozen stats paths as code
        code_hits = []
        for line in text.splitlines():
            ls = line.strip()
            if ls.startswith("#") or ls.startswith('"""') or "预登记" in ls or "不读" in ls or "notes" in ls:
                continue
            for f in FORBIDDEN:
                if f in ls:
                    code_hits.append((ls[:120], f))
        details.append({"file": rel, "code_hits": code_hits})
        if code_hits:
            src_ok = False
    out["source_isolation_ok"] = src_ok
    out["source_details"] = details
    out["results_exist"] = {
        "s1": (ROOT/"results/r14b_s1_seq_fd002_q4_fd004_mild_n5.json").exists(),
        "s2": (ROOT/"results/r14b_s2_twostage_equal_then_transfer.json").exists(),
    }
    # typeI
    ti = json.loads((ROOT/"analysis_round14b_adaptive_exact/typeI_exact_14b.json").read_text())
    out["typeI_all_pass"] = ti.get("all_pass", False)
    out["all_pass"] = out["locked_ok"] and out["source_isolation_ok"] and out["typeI_all_pass"] and all(out["results_exist"].values())
    outp = Path(__file__).with_name("compliance_round14b.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False)[:3000])
    print("WROTE", outp)

if __name__ == "__main__":
    main()
