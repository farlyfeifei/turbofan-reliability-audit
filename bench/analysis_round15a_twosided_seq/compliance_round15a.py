#!/usr/bin/env python3
"""Compliance self-check for round 15A."""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

LOCKED_SHA = "e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab"
AGENTS = [
    "agents/r15a_common.py",
    "agents/r15a_a1_seq_fd004_first_fd002_n5.py",
    "agents/r15a_b1_stage3_then_transfer2.py",
    "agents/r15a_c1_seq_fd002_regionC_fd004_mild.py",
]
FORBIDDEN = ["labels/", "frozen/", "session._revealed"]

def main():
    out = {}
    locked = (ROOT / "config/locked.json").read_bytes()
    out["locked_sha256"] = hashlib.sha256(locked).hexdigest()
    out["locked_ok"] = out["locked_sha256"] == LOCKED_SHA
    prereg = ROOT / "analysis_round15a_twosided_seq/预登记_15a.md"
    out["prereg_sha256"] = hashlib.sha256(prereg.read_bytes()).hexdigest()
    sha_file = (ROOT / "analysis_round15a_twosided_seq/预登记_15a.sha256").read_text().split()[0]
    out["prereg_sha_match"] = out["prereg_sha256"] == sha_file

    src_ok = True
    details = []
    for rel in AGENTS:
        text = (ROOT / rel).read_text()
        code_hits = []
        for line in text.splitlines():
            ls = line.strip()
            if ls.startswith("#") or ls.startswith('"""') or ls.startswith("'''"):
                continue
            if "预登记" in ls or "不读" in ls or "事后" in ls:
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
        "a1": (ROOT / "results/r15a_a1_seq_fd004_first_fd002_n5.json").exists(),
        "b1": (ROOT / "results/r15a_b1_stage3_then_transfer2.json").exists(),
        "c1": (ROOT / "results/r15a_c1_seq_fd002_regionC_fd004_mild.json").exists(),
    }
    ti = json.loads((ROOT / "analysis_round15a_twosided_seq/typeI_exact_15a.json").read_text())
    out["typeI_all_pass"] = ti.get("all_pass", False)
    ph = json.loads((ROOT / "analysis_round15a_twosided_seq/posthoc_design_success_15a.json").read_text())
    locked_m = ph.get("locked_seed_metrics", {})
    dang = []
    false_over = []
    for k, v in locked_m.items():
        if "r15a" in k:
            dang.append(v[1]); false_over.append(v[3])
    out["dangerous_misjudge"] = dang
    out["false_over_alarm"] = false_over
    out["zero_dangerous"] = all(x == 0 for x in dang)
    out["zero_false_over"] = all(x == 0 for x in false_over)
    out["all_pass"] = (
        out["locked_ok"] and out["prereg_sha_match"] and out["source_isolation_ok"]
        and out["typeI_all_pass"] and all(out["results_exist"].values())
        and out["zero_dangerous"] and out["zero_false_over"]
    )
    outp = Path(__file__).with_name("compliance_round15a.json")
    outp.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False)[:4000])
    print("WROTE", outp)

if __name__ == "__main__":
    main()
