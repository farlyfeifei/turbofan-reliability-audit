#!/usr/bin/env python3
"""Round-8 POST-HOC audit of S3 (run after S3 was run on the locked bench). Reads labels/heldout_outcomes.csv
(only acceptable after the fact; the strategy never reads it).
Exact enumeration of all exclusive-stratum sampling outcomes for S3 (deterministic anchors have fixed real outcomes),
seed sensitivity over random_seed 0..1999, and size check of the exclusive-stratum test (no labels needed).
Reported SEPARATELY from the locked-seed score; no seed is selected.
"""
from __future__ import annotations
import importlib, itertools, json, os, sys
from collections import Counter
from math import comb
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score
from agents.r8_common import exclusive_test, exclusive_stratum
from agents.audit_common import BoundState

N_SEEDS = 2000


def agent_input(cfg, seed=None):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"] if seed is None else seed,
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}


def cons(st0, key, known, cap):
    ds = key[0]
    L = st0.lost[key]
    k = sum(known[(ds, u)] for u in L if (ds, u) in known)
    un = sum(1 for u in L if (ds, u) not in known)
    if k > cap[ds]: return "超限"
    if k + un <= cap[ds]: return "未超限"
    return "证据不足"


def main():
    cfg = load_locked_config()
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    st0 = BoundState(agent_input(cfg))
    cap = dict(st0.cap)
    mod = importlib.import_module("agents.r8_s3_exclusive_only_srs")
    s = make_session(cfg); out = mod.run(agent_input(cfg), s); sc = score(out, s.reveals_used, cfg)
    truth = {(p["dataset"], p["scenario_id"]): p["truth"] for p in sc["per_scenario"]}
    p = sc["primary"]
    res = {"note": "事后审计；读取 labels/ 只为枚举设计下的结果与评分。策略运行时没有读取。设计下成功率与锁定种子分数分开报告。",
           "locked_seed_metrics": [p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], sc["secondary"]["n_false_over_alarm"], sc["reveals_used"]]}
    anchors = {ds: (out["anchors"][ds]["unit"]) for ds in out["anchors"]}
    known_det = {(ds, u): Y[(ds, u)] for ds, u in anchors.items()}
    res["anchors_posthoc"] = {ds: {"unit": u, "y": Y[(ds, u)]} for ds, u in anchors.items()}
    alloc = {tuple(k.split("/")): v for k, v in out["allocation"].items()}
    info = {}
    for key, n in alloc.items():
        ds = key[0]
        pre = [u for u in st0.lost[key] if (ds, u) in known_det]
        cands = [u for u in exclusive_stratum(st0, ds) if (ds, u) not in known_det]
        info[key] = {"pre": pre, "cands": cands, "n": n, "k_known": sum(known_det[(ds, u)] for u in pre),
                     "K_excl_posthoc": sum(Y[(ds, u)] for u in cands)}
    res["S3_sampling"] = {f"{a}/{b}": v for (a, b), v in info.items()}
    keys = sorted(info)
    combos = [list(itertools.combinations(info[k]["cands"], info[k]["n"])) for k in keys]
    dist = Counter(); dang = fo = 0; tot = 0; per = Counter()
    for choice in itertools.product(*combos):
        known = dict(known_det)
        ch = dict(zip(keys, choice))
        for k, S in ch.items():
            for u in S:
                known[(k[0], u)] = Y[(k[0], u)]
        c = d = f = 0
        for skey, t in truth.items():
            dd = cons(st0, skey, known, cap)
            if skey in info and dd == "证据不足":
                ds = skey[0]
                fv = sum(Y[(ds, u)] for u in ch[skey])
                if exclusive_test(len(info[skey]["cands"]), info[skey]["k_known"], cap[ds], info[skey]["n"], fv)["reject"]:
                    dd = "超限"
            if skey in info:
                per[(skey, dd == t and dd != "证据不足")] += 1
            if dd in ("超限", "未超限") and dd == t: c += 1
            if t == "超限" and dd == "未超限": d += 1
            if t == "未超限" and dd == "超限": f += 1
        dist[c] += 1; tot += 1; dang += d > 0; fo += f > 0
    res["S3_exact"] = {"total_design_outcomes": tot,
                       "distribution_correct": {str(k): v / tot for k, v in sorted(dist.items())},
                       "counts": {str(k): v for k, v in sorted(dist.items())},
                       "P_dangerous_gt0": dang / tot, "P_false_over_gt0": fo / tot,
                       "P_drop_s11_correct": {f"{a}/{b}": per[((a, b), True)] / tot for (a, b) in keys}}
    # seed sensitivity
    cnt = Counter()
    for seed in range(N_SEEDS):
        ss = make_session(cfg); o = mod.run(agent_input(cfg, seed), ss); scc = score(o, ss.reveals_used, cfg)
        pp = scc["primary"]
        cnt[(pp["n_correct_definite"], pp["n_dangerous_misjudge"], pp["n_insufficient"], scc["secondary"]["n_false_over_alarm"])] += 1
    res["seed_sensitivity"] = {"n_seeds": N_SEEDS,
                               "distribution_over_seeds": {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(cnt.items())},
                               "share_correct_18": sum(v for k, v in cnt.items() if k[0] == 18) / N_SEEDS,
                               "share_dangerous_gt0": sum(v for k, v in cnt.items() if k[1] > 0) / N_SEEDS,
                               "share_false_over_gt0": sum(v for k, v in cnt.items() if k[3] > 0) / N_SEEDS}
    size = {}
    for key, v in info.items():
        ds = key[0]; M = len(v["cands"]); n = v["n"]
        rej = [f for f in range(n + 1) if exclusive_test(M, v["k_known"], cap[ds], n, f)["reject"]]
        mx = 0.0
        for KE in range(0, max(0, cap[ds] - v["k_known"]) + 1):
            if KE > M: break
            pr = sum(comb(KE, x) * comb(M - KE, n - x) / comb(M, n) for x in rej if 0 <= x <= KE and 0 <= n - x <= M - KE)
            mx = max(mx, pr)
        size[f"{key[0]}/{key[1]}"] = {"M_E": M, "n": n, "k_known": v["k_known"], "rejection_region_f": rej, "max_type1_over_H0prime": mx}
    res["size_check_exclusive_test"] = size
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
