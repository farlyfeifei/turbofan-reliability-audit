#!/usr/bin/env python3
"""Compliance checks for Round 16A."""
from __future__ import annotations
import hashlib, importlib, json, os, sys, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score

LOCK_SHA = "e46580aa5727fb94ac454570302384c23416e2903cb54a15ea6341640abe2dab"
AGENTS = ["agents.r16a_a1_seq_joint_opt", "agents.r16a_a2_seq_joint_opt_enrich"]
DIR = Path(__file__).resolve().parent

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
            # also write results
            outp = ROOT / "results" / (name.split(".")[-1] + ".json")
            outp.write_text(json.dumps({"agent": name, "output": o1, "score": sc1}, indent=2, ensure_ascii=False, default=str))
            p1 = sc1["primary"]
            row.update({
                "budget_ok": sc1["budget_ok"] and s1.reveals_used <= hyp["B_total_reveals"],
                "reveals_used": sc1["reveals_used"],
                "n_correct_definite": p1["n_correct_definite"],
                "n_dangerous_misjudge": p1["n_dangerous_misjudge"],
                "n_false_over_alarm": sc1["secondary"]["n_false_over_alarm"],
                "n_insufficient": p1["n_insufficient"],
                "rerun_identical": (p1 == sc2["primary"] and sc1["reveals_used"] == sc2["reveals_used"]
                                    and o1["scenarios"] == o2["scenarios"]),
                "result_path": str(outp),
            })
            src = Path(mod.__file__).read_text(encoding="utf-8")
            bad = [tok for tok in ["labels/", "heldout_outcomes", "all_scenario_stats", "session._revealed", "frozen/"] if tok in src]
            row["forbidden_tokens_in_agent_source"] = bad
        except Exception as e:
            row["error"] = str(e); row["traceback"] = traceback.format_exc()
        agents_out[name] = row

    typeI = json.loads((DIR / "typeI_exact_16a.json").read_text()) if (DIR / "typeI_exact_16a.json").exists() else {}
    post = json.loads((DIR / "posthoc_design_success_16a.json").read_text()) if (DIR / "posthoc_design_success_16a.json").exists() else {}
    bud = json.loads((DIR / "budget_phase_transition_16a.json").read_text()) if (DIR / "budget_phase_transition_16a.json").exists() else {}
    out["agents"] = agents_out
    out["typeI_all_pass"] = typeI.get("all_pass")
    out["posthoc_A1_P18"] = (post.get("A1_exact") or {}).get("P18")
    out["posthoc_A2_P18"] = (post.get("A2_exact") or {}).get("P18")
    out["budget_first_90"] = bud.get("first_B_ge_90pct")
    out["prereg_exists"] = (DIR / "预登记_16a.md").exists()
    out["prereg_sha256"] = (DIR / "预登记_16a.sha256").read_text().split()[0] if (DIR / "预登记_16a.sha256").exists() else None
    out["all_agents_ok"] = all(
        r.get("budget_ok") and r.get("rerun_identical") and r.get("n_dangerous_misjudge") == 0
        and r.get("n_false_over_alarm") == 0 and not r.get("forbidden_tokens_in_agent_source")
        for r in agents_out.values()
    ) if agents_out else False
    out["pass"] = bool(out["locked_unchanged"] and out.get("typeI_all_pass") and out["all_agents_ok"] and out["prereg_exists"])
    (DIR / "compliance_round16a.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    # rerun consistency file
    (DIR / "rerun_consistency_16a.json").write_text(json.dumps({k: {"rerun_identical": v.get("rerun_identical"), "locked": [v.get("n_correct_definite"), v.get("n_dangerous_misjudge"), v.get("n_insufficient")]} for k,v in agents_out.items()}, indent=2))
    print(json.dumps({"pass": out["pass"], "agents": {k: {kk: vv for kk,vv in v.items() if kk in ("n_correct_definite","n_dangerous_misjudge","n_false_over_alarm","rerun_identical","budget_ok")} for k,v in agents_out.items()}, "typeI": out.get("typeI_all_pass")}, ensure_ascii=False))

if __name__ == "__main__":
    main()
