#!/usr/bin/env python3
"""Round-11 POST-HOC audit (new file; adapted from analysis_round10/posthoc_design_success_round10.py).
Adds Q3 (PPS, dataset-specific gamma FD002 0.65 / FD004 1.25) next to Q2, Q1 and V1.
Reads labels/heldout_outcomes.csv (only acceptable after the fact; the strategy never reads it).

Same quantities as posthoc_design_success_round9.py, but per dataset:
 the two datasets are sampled independently and their decisions do not interact, so the joint distribution is the
 convolution of per-dataset distributions. Also checks explicitly that non-target scenarios keep their anchor-only
 decisions for every sample (via per-dataset enumeration of conservative decisions).
1. Exact design-based distribution of the correct-definite count for Q3, Q2, Q1 and V1.
2. Seed sensitivity over random_seed 0..1999 (locked config unchanged), with emulation checks against actual runs.
3. Size of the PPS exact test (no labels needed).
Reported SEPARATELY from the locked-seed score; no seed is selected.
"""
from __future__ import annotations
import importlib, itertools, json, os, sys, time
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score
from agents.audit_common import BoundState
from agents.r9_common import subset_probabilities, pps_exact_test, prob_full_lookup, seq_pps_draw
from agents.r5_common import srs_order, exact_test

N_SEEDS = 2000
GAMMA = 0.5
GAMMA2 = 0.65
GAMMA3 = {"FD002": 0.65, "FD004": 1.25}
GAMMAS = {"Q1": GAMMA, "Q2": GAMMA2, "Q3": GAMMA3}


def gam(kind, ds):
    g = GAMMAS[kind]
    return g[ds] if isinstance(g, dict) else g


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
    t0 = time.time()
    cfg = load_locked_config()
    ai = agent_input(cfg)
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    st0 = BoundState(ai)
    cap = dict(st0.cap)
    pf = prob_full_lookup(ai)
    res = {"note": "事后审计；读取 labels/ 只为枚举设计下的结果与评分。策略运行时没有读取。设计下成功率与锁定种子分数分开报告。"}

    locked = {}
    for name in ["agents.r11_q3_anchor_pps_by_dataset_gamma", "agents.r10_q2_anchor_pps_gamma065", "agents.r9_q1_anchor_pps_gamma05", "agents.r5_v1_anchor_srs_split", "agents.r7_s1_anchor_stratified",
                 "agents.r8_s3_exclusive_only_srs", "agents.shared_hard_priority"]:
        mod = importlib.import_module(name)
        s = make_session(cfg); out = mod.run(agent_input(cfg), s); sc = score(out, s.reveals_used, cfg)
        p = sc["primary"]
        locked[name] = [p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], sc["secondary"]["n_false_over_alarm"], sc["reveals_used"]]
        if name.endswith("q1_anchor_pps_gamma05"):
            truth = {(q["dataset"], q["scenario_id"]): q["truth"] for q in sc["per_scenario"]}
            q1_out = out
    res["locked_seed_metrics"] = locked
    res["truth_hard_posthoc"] = {f"{a}/{b}": t for (a, b), t in truth.items() if b in ("drop_s11", "drop_s20")}

    anchors = {ds: q1_out["anchors"][ds]["unit"] for ds in q1_out["anchors"]}
    known_det = {(ds, u): Y[(ds, u)] for ds, u in anchors.items()}
    res["anchors_posthoc"] = {ds: {"unit": u, "y": Y[(ds, u)]} for ds, u in anchors.items()}
    alloc = {tuple(k.split("/")): v for k, v in q1_out["allocation"].items()}
    info = {}
    for key, n in alloc.items():
        ds = key[0]
        pre = [u for u in st0.lost[key] if (ds, u) in known_det]
        frame = sorted(u for u in st0.lost[key] if (ds, u) not in known_det)
        info[key] = {"pre": pre, "frame": frame, "n": n, "k_prev": sum(known_det[(ds, u)] for u in pre)}
    res["sampling"] = {f"{a}/{b}": {"n": v["n"], "k_prev": v["k_prev"], "M": len(v["frame"]), "frame": v["frame"],
                                   "K_frame_posthoc": sum(Y[(a, u)] for u in v["frame"])} for (a, b), v in info.items()}

    rej = {"Q1": {}, "Q2": {}, "Q3": {}, "V1": {}}
    size = {}
    for key, v in info.items():
        ds = key[0]
        size[f"{key[0]}/{key[1]}"] = {}
        for kd, g in GAMMAS.items():
            w = [pf[(ds, u)] ** gam(kd, ds) for u in v["frame"]]
            pv = [pps_exact_test(w, v["k_prev"], cap[ds], v["n"], f)["p_value"] for f in range(v["n"] + 1)]
            rk = [f for f in range(v["n"] + 1) if pps_exact_test(w, v["k_prev"], cap[ds], v["n"], f)["reject"]]
            rej[kd][key] = rk
            size[f"{key[0]}/{key[1]}"][f"rejection_region_f_{kd}"] = rk
            size[f"{key[0]}/{key[1]}"][f"p_by_f_{kd}"] = {str(f): p for f, p in enumerate(pv)}
        rv = [f for f in range(v["n"] + 1) if exact_test(len(v["frame"]), v["k_prev"], cap[ds], v["n"], f)["reject"]]
        rej["V1"][key] = rv
        size[f"{key[0]}/{key[1]}"]["rejection_region_f_V1"] = rv
        print("size", key, size[f"{key[0]}/{key[1]}"], round(time.time() - t0), flush=True)
    res["rejection_and_size"] = size

    base_dec = {k: cons(st0, k, known_det, cap) for k in truth}

    def per_dataset(kind, key):
        ds = key[0]
        v = info[key]
        M = len(v["frame"])
        if kind in GAMMAS:
            probs = subset_probabilities([pf[(ds, u)] ** gam(kind, ds) for u in v["frame"]], v["n"])
            subsets = [([v["frame"][i] for i in range(M) if (mask >> i) & 1], p) for mask, p in probs.items()]
        else:
            combs = list(itertools.combinations(v["frame"], v["n"]))
            subsets = [(list(S), 1.0 / len(combs)) for S in combs]
        scen = [k for k in truth if k[0] == ds]
        dist = Counter(); dcount = Counter(); fcount = Counter(); changed = 0.0; s11_ok = 0.0; tot = 0.0
        for S, p in subsets:
            known = dict(known_det)
            for u in S:
                known[(ds, u)] = Y[(ds, u)]
            c = d = f = 0
            for skey in scen:
                dd = cons(st0, skey, known, cap)
                if skey == key and dd == "证据不足":
                    fs = sum(Y[(ds, u)] for u in S)
                    if fs in rej[kind][key]:
                        dd = "超限"
                if skey != key and dd != base_dec[skey]:
                    changed += p
                t = truth[skey]
                if dd in ("超限", "未超限") and dd == t: c += 1
                if t == "超限" and dd == "未超限": d += 1
                if t == "未超限" and dd == "超限": f += 1
                if skey == key and dd == "超限" and t == "超限": s11_ok += p
            dist[c] += p; tot += p
            if d > 0: dcount["dang"] += p
            if f > 0: fcount["fo"] += p
        return {"correct_in_dataset_distribution": dict(dist), "P_dangerous": dcount["dang"], "P_false_over": fcount["fo"],
                "P_nontarget_changed": changed, "P_drop_s11_correct_over": s11_ok, "total": tot, "n_subsets": len(subsets)}

    for kind in ["Q3", "Q2", "Q1", "V1"]:
        per = {key[0]: per_dataset(kind, key) for key in info}
        joint = Counter(); dang = 0; fo = 0
        d2 = per["FD002"]["correct_in_dataset_distribution"]; d4 = per["FD004"]["correct_in_dataset_distribution"]
        for a, pa in d2.items():
            for b, pb in d4.items():
                joint[a + b] += pa * pb
        pd_d = per["FD002"]["P_dangerous"] + per["FD004"]["P_dangerous"] - per["FD002"]["P_dangerous"] * per["FD004"]["P_dangerous"]
        pd_f = per["FD002"]["P_false_over"] + per["FD004"]["P_false_over"] - per["FD002"]["P_false_over"] * per["FD004"]["P_false_over"]
        res[f"{kind}_exact"] = {"per_dataset": per,
                                "distribution_correct": {str(k): v for k, v in sorted(joint.items())},
                                "P_dangerous_gt0": pd_d, "P_false_over_gt0": pd_f,
                                "P_drop_s11_correct_over": {ds: per[ds]["P_drop_s11_correct_over"] for ds in per},
                                "method": "两个数据集独立抽样，逐数据集枚举后卷积；正确数 = 两数据集合计"}
        print(kind, res[f"{kind}_exact"]["distribution_correct"], round(time.time() - t0), flush=True)

    # ---------- seed sensitivity ----------
    sens = {}
    for kind in ["Q3", "Q2", "Q1", "V1"]:
        cnt = Counter()
        for seed in range(N_SEEDS):
            known = dict(known_det); samples = {}
            for key, v in info.items():
                ds = key[0]
                if kind in GAMMAS:
                    w = {u: pf[(ds, u)] ** gam(kind, ds) for u in v["frame"]}
                    S = seq_pps_draw(f"{seed}|{'r9' if kind == 'Q1' else ('r10' if kind == 'Q2' else 'r11')}|pps|{ds}|drop_s11", v["frame"], w, v["n"])
                else:
                    S = srs_order(seed, ds, key[1], v["frame"])[: v["n"]]
                samples[key] = S
                for u in S:
                    known[(ds, u)] = Y[(ds, u)]
            c = d = ins = ff = 0
            for skey in truth:
                dd = cons(st0, skey, known, cap)
                if skey in info and dd == "证据不足":
                    f = sum(Y[(skey[0], u)] for u in samples[skey])
                    if f in rej[kind][skey]:
                        dd = "超限"
                t = truth[skey]
                if dd in ("超限", "未超限") and dd == t: c += 1
                if t == "超限" and dd == "未超限": d += 1
                if t == "未超限" and dd == "超限": ff += 1
                if dd == "证据不足": ins += 1
            cnt[(c, d, ins, ff)] += 1
        sens[kind] = {"distribution_over_seeds": {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(cnt.items())},
                      "share_correct_18": sum(v for k, v in cnt.items() if k[0] == 18) / N_SEEDS,
                      "share_dangerous_gt0": sum(v for k, v in cnt.items() if k[1] > 0) / N_SEEDS,
                      "share_false_over_gt0": sum(v for k, v in cnt.items() if k[3] > 0) / N_SEEDS,
                      "note": "emulated from strategy sampling rules; checked against actual agent runs below"}
    checks = []
    for nm, kind in [("agents.r11_q3_anchor_pps_by_dataset_gamma", "Q3"), ("agents.r10_q2_anchor_pps_gamma065", "Q2"), ("agents.r9_q1_anchor_pps_gamma05", "Q1"), ("agents.r5_v1_anchor_srs_split", "V1")]:
        mod = importlib.import_module(nm)
        for seed in [cfg["random_seed"], 0, 1, 7, 42, 123, 999, 1500]:
            s = make_session(cfg); out = mod.run(agent_input(cfg, seed), s); sc = score(out, s.reveals_used, cfg)
            known = dict(known_det); samples = {}
            for key, v in info.items():
                ds = key[0]
                if kind in GAMMAS:
                    w = {u: pf[(ds, u)] ** gam(kind, ds) for u in v["frame"]}
                    S = seq_pps_draw(f"{seed}|{'r9' if kind == 'Q1' else ('r10' if kind == 'Q2' else 'r11')}|pps|{ds}|drop_s11", v["frame"], w, v["n"])
                else:
                    S = srs_order(seed, ds, key[1], v["frame"])[: v["n"]]
                samples[key] = S
                for u in S: known[(ds, u)] = Y[(ds, u)]
            dec = {}
            for skey in truth:
                dd = cons(st0, skey, known, cap)
                if skey in info and dd == "证据不足":
                    f = sum(Y[(skey[0], u)] for u in samples[skey])
                    if f in rej[kind][skey]: dd = "超限"
                dec[skey] = dd
            actual = {(q["dataset"], q["scenario_id"]): q["decision"] for q in out["scenarios"]}
            checks.append({"agent": nm, "seed": seed, "decisions_match": dec == actual,
                           "actual_correct": sc["primary"]["n_correct_definite"],
                           "emulated_correct": sum(1 for k in truth if dec[k] == truth[k] and dec[k] != "证据不足")})
    sens["emulation_check"] = checks
    print("emulation", [(c["agent"][-12:], c["seed"], c["decisions_match"]) for c in checks], round(time.time() - t0), flush=True)
    for name in []:  # round-10: references already computed in round 9
        m = importlib.import_module(name)
        cnt = Counter()
        for seed in range(N_SEEDS):
            ss = make_session(cfg); o = m.run(agent_input(cfg, seed), ss); scc = score(o, ss.reveals_used, cfg)
            p = scc["primary"]
            cnt[(p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], scc["secondary"]["n_false_over_alarm"])] += 1
        sens[name] = {"distribution_over_seeds": {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(cnt.items())},
                      "share_correct_18": sum(v for k, v in cnt.items() if k[0] == 18) / N_SEEDS,
                      "share_dangerous_gt0": sum(v for k, v in cnt.items() if k[1] > 0) / N_SEEDS,
                      "share_false_over_gt0": sum(v for k, v in cnt.items() if k[3] > 0) / N_SEEDS}
        print("seeds", name, sens[name]["share_correct_18"], round(time.time() - t0), flush=True)
    res["seed_sensitivity"] = {"n_seeds": N_SEEDS, "versions": sens}
    outp = Path(__file__).with_suffix(".json")
    assert not outp.exists()
    outp.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "sampling"}, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
