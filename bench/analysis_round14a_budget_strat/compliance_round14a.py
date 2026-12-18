#!/usr/bin/env python3
"""14A compliance checks (new file)."""
from __future__ import annotations
import ast, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AGENTS = [
    "agents/r14a_a1_plain_best44.py",
    "agents/r14a_a2_excl_pps44.py",
    "agents/r14a_a3_asym35.py",
]
FORBIDDEN_ATTR = ("_outcomes", "_labels", "_truth", "_heldout", "_rng_state")
FORBIDDEN_SUBSTR = ("labels/", "frozen/all_scenario_stats", "frozen/primary_sensor12", "session._")

def check_source(path: Path):
    text = path.read_text()
    hits = [s for s in FORBIDDEN_SUBSTR if s in text]
    tree = ast.parse(text)
    priv = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "session":
            if n.attr.startswith("_"):
                priv.append(n.attr)
    return {"forbidden_substr": hits, "private_session_attrs": priv, "ok": not hits and not priv}

def main():
    out = {"agents": {}}
    for a in AGENTS:
        p = ROOT / a
        c = check_source(p)
        res = json.loads((ROOT / "results" / (p.stem + ".json")).read_text())
        c["reveals_used"] = res["secondary"]["reveals_used"]
        c["budget_ok"] = res["budget_ok"]
        c["structural_errors"] = res["structural_errors"]
        c["n_dangerous"] = res["primary"]["n_dangerous_misjudge"]
        c["n_false_over"] = res["secondary"]["n_false_over_alarm"]
        c["n_correct"] = res["primary"]["n_correct_definite"]
        c["n_insufficient"] = res["primary"]["n_insufficient"]
        c["pass"] = c["ok"] and c["budget_ok"] and not c["structural_errors"] and c["n_dangerous"] == 0 and c["n_false_over"] == 0 and c["reveals_used"] <= 10
        out["agents"][p.stem] = c
        print(p.stem, c["pass"], c)
    out["all_pass"] = all(v["pass"] for v in out["agents"].values())
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("all_pass", out["all_pass"])

if __name__ == "__main__":
    main()
