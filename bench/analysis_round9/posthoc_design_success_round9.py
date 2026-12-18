#!/usr/bin/env python3
"""Round-9 POST-HOC audit (run after Q1 was run on the locked bench).
Reads labels/heldout_outcomes.csv (only acceptable after the fact; the strategy never reads it).

1. Exact design-based distribution of the correct-definite count for Q1 (sequential PPS, gamma = 0.5):
   deterministic anchors have fixed real outcomes; every n-subset of each drop_s11 frame is weighted by its
   PPS design probability (subset DP). Reference: V1 (SRS, equal weights) recomputed the same way.
2. Seed sensitivity: agent_input['random_seed'] replaced by 0..1999 (locked config file unchanged); decisions are
   recomputed from the strategy's own sampled units using cached exact-test rejection regions.
3. Size check of the PPS exact test (no labels needed).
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
from agents.audit_common import BoundState
from agents.r9_common import subset_probabilities, pps_exact_test, prob_full_lookup, seq_pps_draw
from agents.r5_common import srs_order, exact_test

N_SEEDS = 2000
GAMMA = 0.5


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


def metrics(dec, truth):
    c = d = f = ins = 0
    for k, t in truth.items():
        x = dec[k]
        if x in ("超限", "未超限") and x == t: c += 1
        if t == "超限" and x == "未超限": d += 1
        if t == "未超限" and x == "超限": f += 1
        if x == "证据不足": ins += 1
    return c, d, ins, f


def main():
    cfg = load_locked_config()
    ai = agent_input(cfg)
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    st0 = BoundState(ai)
    cap = dict(st0.cap)
    pf = prob_full_lookup(ai)
    res = {"note": "事后审计；读取 labels/ 只为枚举设计下的结果与评分。策略运行时没有读取。设计下成功率与锁定种子分数分开报告。"}

    locked = {}
    for name in ["agents.r9_q1_anchor_pps_gamma05", "agents.r5_v1_anchor_srs_split", "agents.r7_s1_anchor_stratified",
                 "agents.r8_s3_exclusive_only_srs", "agents.shared_hard_priority"]:
        mod = importlib.import_module(name)
        s = make_session(cfg); out = mod.run(agent_input(cfg), s); sc = score(out, s.reveals_used, cfg)
        p = sc["primary"]
        locked[name] = [p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], sc["secondary"]["n_false_over_alarm"], sc["reveals_used"]]
        if name.endswith("q1_anchor_pps_gamma05"):
            truth = {(q["dataset"], q["scenario_id"]): q["truth"] for q in sc["per_scenario"]}
            q1_out = out
    res["locked_seed_metrics"] = locked

    anchors = {ds: q1_out["anchors"][ds]["unit"] for ds in q1_out["anchors"]}
    known_det = {(ds, u): Y[(ds, u)] for ds, u in anchors.items()}
    res["anchors_posthoc"] = {ds: {"unit": u, "y": Y[(ds, u)]} for ds, u in anchors.items()}
    alloc = {tuple(k.split("/")): v for k, v in q1_out["allocation"].items()}

    # decisions of all scenarios given anchor outcomes only (non-target scenarios), and check that
    # additional drop_s11 sample reveals cannot change non-target decisions in this design: verified by enumeration below.
    info = {}
    for key, n in alloc.items():
        ds = key[0]
        pre = [u for u in st0.lost[key] if (ds, u) in known_det]
        frame = sorted(u for u in st0.lost[key] if (ds, u) not in known_det)
        info[key] = {"pre": pre, "frame": frame, "n": n, "k_prev": sum(known_det[(ds, u)] for u in pre)}
    res["sampling"] = {f"{a}/{b}": {"n": v["n"], "k_prev": v["k_prev"], "M": len(v["frame"]), "frame": v["frame"],
                                   "K_frame_posthoc": sum(Y[(a, u)] for u in v["frame"])} for (a, b), v in info.items()}

    # rejection regions by f for Q1 (PPS) and V1 (SRS hypergeometric)
    rej = {"Q1": {}, "V1": {}}
    size = {}
    for key, v in info.items():
        ds = key[0]
        w = [pf[(ds, u)] ** GAMMA for u in v["frame"]]
        rq, rv = [], []
        maxp = 0.0
        for f in range(v["n"] + 1):
            t = pps_exact_test(w, v["k_prev"], cap[ds], v["n"], f)
            if t["reject"]: rq.append(f)
            tv = exact_test(len(v["frame"]), v["k_prev"], cap[ds], v["n"], f)
            if tv["reject"]: rv.append(f)
        rej["Q1"][key] = rq; rej["V1"][key] = rv
        # size: max over H0 failure sets of P(reject)
        size[f"{key[0]}/{key[1]}"] = {"rejection_region_f_Q1": rq, "rejection_region_f_V1": rv,
                                     "p_by_f_Q1": {str(f): pps_exact_test(w, v["k_prev"], cap[ds], v["n"], f)["p_value"] for f in range(v["n"] + 1)}}
    res["rejection_and_size"] = size

    def design_dist(kind):
        per = {}
        for key, v in info.items():
            ds = key[0]
            M = len(v["frame"])
            if kind == "Q1":
                probs = subset_probabilities([pf[(ds, u)] ** GAMMA for u in v["frame"]], v["n"])
                subsets = []
                for mask, p in probs.items():
                    S = [v["frame"][i] for i in range(M) if (mask >> i) & 1]
                    subsets.append((S, p))
            else:
                combs = list(itertools.combinations(v["frame"], v["n"]))
                subsets = [(list(S), 1.0 / len(combs)) for S in combs]
            per[key] = subsets
        keys = sorted(info)
        dist = Counter(); dang = fo = 0.0; tot_w = 0.0; dec_over = Counter()
        nontarget_changed = 0.0
        base_known = dict(known_det)
        base_dec = {k: cons(st0, k, base_known, cap) for k in truth}
        for combo in itertools.product(*[per[k] for k in keys]):
            w = 1.0
            known = dict(known_det)
            for k, (S, p) in zip(keys, combo):
                w *= p
                for u in S:
                    known[(k[0], u)] = Y[(k[0], u)]
            dec = {}
            for skey in truth:
                d = cons(st0, skey, known, cap)
                if skey in info and d == "证据不足":
                    ds = skey[0]
                    S = dict(zip(keys, combo))[skey][0]
                    f = sum(Y[(ds, u)] for u in S)
                    if f in rej[kind][skey]:
                        d = "超限"
                elif skey in info and d == "超限":
                    pass
                if skey in info and d == "超限" and truth[skey] == "超限":
                    dec_over[skey] += w
                if skey not in info and d != base_dec[skey]:
                    nontarget_changed += w
                dec[skey] = d
            c, dd, ins, ff = metrics(dec, truth)
            dist[c] += w; tot_w += w
            if dd > 0: dang += w
            if ff > 0: fo += w
        return {"total_weight": tot_w,
                "distribution_correct": {str(k): v / tot_w for k, v in sorted(dist.items())},
                "P_dangerous_gt0": dang / tot_w, "P_false_over_gt0": fo / tot_w,
                "P_drop_s11_decided_over_correctly": {f"{a}/{b}": dec_over[(a, b)] / tot_w for (a, b) in keys},
                "weight_nontarget_decision_changed_vs_anchor_only": nontarget_changed / tot_w}

    res["Q1_exact"] = design_dist("Q1")
    res["V1_exact_reference"] = design_dist("V1")

    # ---------- seed sensitivity ----------
    # Q1: emulate the strategy per seed: anchors deterministic; targets/allocation as in locked run (anchors fixed);
    # draw with the strategy's seq_pps_draw using the seed; decide via cached rejection region.
    sens = {}
    for kind in ["Q1", "V1"]:
        cnt = Counter()
        for seed in range(N_SEEDS):
            known = dict(known_det)
            samples = {}
            for key, v in info.items():
                ds = key[0]
                if kind == "Q1":
                    w = {u: pf[(ds, u)] ** GAMMA for u in v["frame"]}
                    S = seq_pps_draw(f"{seed}|r9|pps|{ds}|drop_s11", v["frame"], w, v["n"])
                else:
                    S = srs_order(seed, ds, key[1], v["frame"])[: v["n"]]
                samples[key] = S
                for u in S:
                    known[(ds, u)] = Y[(ds, u)]
            dec = {}
            for skey in truth:
                d = cons(st0, skey, known, cap)
                if skey in info and d == "证据不足":
                    f = sum(Y[(skey[0], u)] for u in samples[skey])
                    if f in rej[kind][skey]:
                        d = "超限"
                dec[skey] = d
            c, dd, ins, ff = metrics(dec, truth)
            cnt[(c, dd, ins, ff)] += 1
        sens[kind] = {"distribution_over_seeds": {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(cnt.items())},
                      "share_correct_18": sum(v for k, v in cnt.items() if k[0] == 18) / N_SEEDS,
                      "share_dangerous_gt0": sum(v for k, v in cnt.items() if k[1] > 0) / N_SEEDS,
                      "share_false_over_gt0": sum(v for k, v in cnt.items() if k[3] > 0) / N_SEEDS}
    # verify emulation against actual agent runs for a few seeds (including locked seed)
    checks = []
    mod = importlib.import_module("agents.r9_q1_anchor_pps_gamma05")
    for seed in [cfg["random_seed"], 0, 1, 7, 42, 123, 999]:
        s = make_session(cfg); out = mod.run(agent_input(cfg, seed), s); sc = score(out, s.reveals_used, cfg)
        known = dict(known_det); samples = {}
        for key, v in info.items():
            ds = key[0]
            w = {u: pf[(ds, u)] ** GAMMA for u in v["frame"]}
            S = seq_pps_draw(f"{seed}|r9|pps|{ds}|drop_s11", v["frame"], w, v["n"])
            samples[key] = S
            for u in S: known[(ds, u)] = Y[(ds, u)]
        dec = {}
        for skey in truth:
            d = cons(st0, skey, known, cap)
            if skey in info and d == "证据不足":
                f = sum(Y[(skey[0], u)] for u in samples[skey])
                if f in rej["Q1"][skey]: d = "超限"
            dec[skey] = d
        actual = {(q["dataset"], q["scenario_id"]): q["decision"] for q in out["scenarios"]}
        actual_samples = {f"{q['dataset']}/{q['scenario_id']}": q["diagnostics"].get("r9_sample") for q in out["scenarios"] if q["scenario_id"] == "drop_s11"}
        checks.append({"seed": seed, "decisions_match": dec == actual, "primary": sc["primary"]["n_correct_definite"],
                       "emulated_samples": {f"{a}/{b}": S for (a, b), S in samples.items()}, "agent_samples": actual_samples})
    sens["Q1_emulation_check"] = checks
    # other designs: run actual agents across seeds (fast)
    for name in ["agents.r7_s1_anchor_stratified", "agents.r8_s3_exclusive_only_srs", "agents.r5_v1_anchor_srs_split"]:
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
    res["seed_sensitivity"] = {"n_seeds": N_SEEDS, "versions": sens}
    outp = Path(__file__).with_suffix(".json")
    assert not outp.exists()
    outp.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "sampling"}, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
