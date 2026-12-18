#!/usr/bin/env python3
"""Independent read-only verification of the 14B post-hoc design success (new file, new directory).
Does not modify anything in analysis_round14b_adaptive_exact/. Reads labels/ (post-hoc only).

Method: actually run the 14B agents in-process (agents.r14b_s1..., agents.r14b_s2...) for random_seed 0..N-1 with the
locked config otherwise unchanged, score with bench.score, and tabulate (correct, dangerous, insufficient, false_over).
Also reruns the locked seed 20261217 and compares with saved results. Seed frequencies are a finite-seed check, not the
exact design probability; the exact value reported by 14B is recomputed separately only if feasible.
"""
import importlib, json, sys, os, time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
OUT = Path(__file__).with_name(f"verify_14b_posthoc_round15_n{N}.json")
assert not OUT.exists()

cfg = load_locked_config()
hyp = cfg["budget_and_limit_HYPOTHESIS"]
def ai(seed):
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": seed,
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}

res = {"note": __doc__, "n_seeds": N, "agents": {}}
t0 = time.time()
for name, saved in [("agents.r14b_s1_seq_fd002_q4_fd004_mild_n5", "results/r14b_s1_seq_fd002_q4_fd004_mild_n5.json"),
                    ("agents.r14b_s2_twostage_equal_then_transfer", "results/r14b_s2_twostage_equal_then_transfer.json"),
                    ("agents.r12_q4_anchor_pps_truncated_size", "results/r12_q4_anchor_pps_truncated_size.json")]:
    mod = importlib.import_module(name)
    s = make_session(cfg); out = mod.run(ai(cfg["random_seed"]), s); sc = score(out, s.reveals_used, cfg)
    sv = json.loads((ROOT / saved).read_text())
    same = [(q["dataset"], q["scenario_id"], q["decision"]) for q in sc["per_scenario"]] == [(q["dataset"], q["scenario_id"], q["decision"]) for q in sv["per_scenario"]]
    cnt = Counter(); alloc = Counter()
    for seed in range(N):
        s = make_session(cfg); out = mod.run(ai(seed), s); sc2 = score(out, s.reveals_used, cfg)
        p = sc2["primary"]
        cnt[(p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], sc2["secondary"]["n_false_over_alarm"])] += 1
        if "allocation" in out:
            alloc[json.dumps(out["allocation"], sort_keys=True)] += 1
    res["agents"][name] = {
        "locked_seed_matches_saved_decisions": same,
        "locked_seed": [sc["primary"]["n_correct_definite"], sc["primary"]["n_dangerous_misjudge"], sc["primary"]["n_insufficient"], sc["secondary"]["n_false_over_alarm"], sc["reveals_used"]],
        "distribution_over_seeds": {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(cnt.items())},
        "share_correct_18": sum(v for k, v in cnt.items() if k[0] == 18) / N,
        "share_dangerous_gt0": sum(v for k, v in cnt.items() if k[1] > 0) / N,
        "share_false_over_gt0": sum(v for k, v in cnt.items() if k[3] > 0) / N,
        "allocation_counts": dict(alloc),
    }
    print(name, json.dumps(res["agents"][name], ensure_ascii=False), round(time.time() - t0), flush=True)
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("wrote", OUT)
