#!/usr/bin/env python3
"""Round-8 POST-HOC audit (run after the round-8 strategies were run on the locked bench).
Reads labels/heldout_outcomes.csv (only acceptable after the fact; strategies never read it).

1. Design-based distribution of the correct-definite count for P1: the deterministic steps (anchors, repair,
   FD004 confirmation) have fixed real outcomes; all exclusive-stratum sampling outcomes of the sampled
   drop_s11 scenarios are enumerated exactly. Also for reference designs V1, S1 (from round 7 json) — recomputed here
   by seed enumeration only.
2. Seed sensitivity: agent_input['random_seed'] replaced by 0..1999 (locked config file unchanged).
3. Size check of the exclusive-stratum test (no labels needed).
Reported SEPARATELY from the locked-seed score; no seed is selected.
"""
from __future__ import annotations
import importlib, itertools, json, os, sys
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score
from agents.r8_common import exclusive_test, exclusive_stratum, shuffled
from agents.audit_common import BoundState
import pandas as pd

N_SEEDS = 2000


def agent_input(cfg, seed=None):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"] if seed is None else seed,
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}


class RecSession:
    """Wraps the real session and records reveal order (post-hoc only)."""
    def __init__(self, inner):
        self.inner = inner; self.calls = []
    @property
    def reveals_remaining(self):
        return self.inner.reveals_remaining
    def reveal(self, ds, u):
        y = self.inner.reveal(ds, u); self.calls.append((ds, int(u), y)); return y


def metrics_from_decisions(dec, truth):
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
    res = {"note": "事后审计；读取 labels/ 只为枚举设计下的结果与评分。策略运行时没有读取。设计下成功率与锁定种子分数分开报告。"}

    # locked runs and truth
    locked = {}
    for name in ["agents.r8_p1_planned_repair_confirm_excl", "agents.r8_c2_pooled_split_check_ppi",
                 "agents.r5_v1_anchor_srs_split", "agents.r7_s1_anchor_stratified", "agents.shared_hard_priority"]:
        mod = importlib.import_module(name)
        s = make_session(cfg); out = mod.run(agent_input(cfg), s); sc = score(out, s.reveals_used, cfg)
        p = sc["primary"]
        locked[name] = [p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], sc["secondary"]["n_false_over_alarm"], sc["reveals_used"]]
    res["locked_seed_metrics"] = locked
    mod = importlib.import_module("agents.r8_p1_planned_repair_confirm_excl")
    s = make_session(cfg); out = mod.run(agent_input(cfg), s); sc = score(out, s.reveals_used, cfg)
    truth = {(p["dataset"], p["scenario_id"]): p["truth"] for p in sc["per_scenario"]}

    # ---------- P1 exact enumeration ----------
    s = make_session(cfg); rs = RecSession(s); out = mod.run(agent_input(cfg), rs)
    calls = rs.calls
    det = [c for c in calls if not any(t["dataset"] == c[0] and t["unit"] == c[1] and t["rule"].startswith("excl_srs")
                                       for t in out["selection_trace"])]
    known_det = {(d, u): y for d, u, y in det}
    # decisions of non-target scenarios under deterministic reveals
    base_dec = {}
    for sc_ in out["scenarios"]:
        base_dec[(sc_["dataset"], sc_["scenario_id"])] = sc_["decision"]
    sampled = {}
    for k, v in out["allocation"].items():
        ds, sid = k.split("/")
        sampled[(ds, sid)] = v
    info = {}
    for key in sampled:
        ds = key[0]
        pre = [u for u in st0.lost[key] if (ds, u) in known_det]
        cands = [u for u in exclusive_stratum(st0, ds) if (ds, u) not in known_det]
        info[key] = {"pre": pre, "cands": cands, "n": sampled[key], "k_known": sum(known_det[(ds, u)] for u in pre)}
    res["P1_deterministic_reveals"] = [{"dataset": d, "unit": u, "y_posthoc": y} for d, u, y in det]
    res["P1_sampling"] = {f"{a}/{b}": {"n": v["n"], "k_known": v["k_known"], "M_exclusive_unrevealed": len(v["cands"]),
                                      "exclusive_candidates": v["cands"]} for (a, b), v in info.items()}

    def cons_after(key, known):
        ds = key[0]
        L = st0.lost[key]
        k = sum(known[(ds, u)] for u in L if (ds, u) in known)
        un = sum(1 for u in L if (ds, u) not in known)
        if k > cap[ds]: return "超限"
        if k + un <= cap[ds]: return "未超限"
        return "证据不足"

    keys = sorted(info)
    combos = [list(itertools.combinations(info[k]["cands"], info[k]["n"])) for k in keys]
    dist = Counter(); dang = fo = 0; tot = 0
    rej_count = Counter()
    for choice in itertools.product(*combos):
        known = dict(known_det)
        dec = dict(base_dec)
        for k, S in zip(keys, choice):
            ds = k[0]
            for u in S:
                known[(ds, u)] = Y[(ds, u)]
        for skey in truth:
            d = cons_after(skey, known)
            if skey in info and d == "证据不足":
                ds = skey[0]
                f = sum(Y[(ds, u)] for u in dict(zip(keys, choice))[skey])
                t = exclusive_test(len(info[skey]["cands"]), info[skey]["k_known"], cap[ds], info[skey]["n"], f)
                if t["reject"]:
                    d = "超限"; rej_count[skey] += 1
            elif skey in info and d == "超限":
                rej_count[skey] += 1
            dec[skey] = d
        c, dd, ins, ff = metrics_from_decisions(dec, truth)
        dist[c] += 1; tot += 1
        dang += dd > 0; fo += ff > 0
    res["P1_exact"] = {"total_design_outcomes": tot,
                       "distribution_correct": {str(k): v / tot for k, v in sorted(dist.items())},
                       "counts": {str(k): v for k, v in sorted(dist.items())},
                       "P_dangerous_gt0": dang / tot, "P_false_over_gt0": fo / tot,
                       "P_drop_s11_decided_over": {f"{a}/{b}": rej_count[(a, b)] / tot for (a, b) in keys}}

    # ---------- seed sensitivity ----------
    sens = {}
    for name in ["agents.r8_p1_planned_repair_confirm_excl", "agents.r8_c2_pooled_split_check_ppi",
                 "agents.r5_v1_anchor_srs_split", "agents.r7_s1_anchor_stratified", "agents.r7_c1_split_check_ppi"]:
        m = importlib.import_module(name)
        cnt = Counter(); ppi_n = Counter(); prop = Counter()
        for seed in range(N_SEEDS):
            ss = make_session(cfg); o = m.run(agent_input(cfg, seed), ss); scc = score(o, ss.reveals_used, cfg)
            p = scc["primary"]
            cnt[(p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], scc["secondary"]["n_false_over_alarm"])] += 1
            if name.endswith("c2_pooled_split_check_ppi"):
                for s_ in o["scenarios"]:
                    if s_["scenario_id"] == "drop_s11":
                        ppi_n[(s_["dataset"], s_["diagnostics"].get("r8_ppi_n"))] += 1
                        prop[(s_["dataset"], s_["diagnostics"].get("r8_ppi_proposal"), s_["diagnostics"]["r8_pooled_check"]["r6_consistency"])] += 1
        sens[name] = {"distribution_over_seeds": {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(cnt.items())},
                      "share_correct_18": sum(v for k, v in cnt.items() if k[0] == 18) / N_SEEDS,
                      "share_dangerous_gt0": sum(v for k, v in cnt.items() if k[1] > 0) / N_SEEDS,
                      "share_false_over_gt0": sum(v for k, v in cnt.items() if k[3] > 0) / N_SEEDS,
                      "mean_correct": sum(k[0] * v for k, v in cnt.items()) / N_SEEDS,
                      "locked_seed_metrics": locked.get(name)}
        if ppi_n:
            sens[name]["ppi_set_sizes"] = {str(k): v for k, v in sorted(ppi_n.items())}
            sens[name]["ppi_proposal_and_check"] = {str(k): v for k, v in sorted(prop.items(), key=str)}
    res["seed_sensitivity"] = {"n_seeds": N_SEEDS, "versions": sens}

    # ---------- size of exclusive test (no labels) ----------
    size = {}
    for key, v in info.items():
        ds = key[0]
        M = len(v["cands"]); n = v["n"]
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
