#!/usr/bin/env python3
"""Round 6 POST-HOC AUDIT of the preregistered consistency check (analysis_round6/预登记_轮6.md, section 6).

POST-HOC ONLY: reads labels/heldout_outcomes.csv to build the real and synthetic outcome vectors
and to score decisions. Strategies do not read this script. Run only after the round-6 strategies
were run on the locked bench.

Parts:
 1. Real outcomes: consistency check values on the locked runs of G1, G2, G3 (from results JSON,
    which record reveal return values), plus the check on the full lost-alarm sets (oracle, uses labels).
 2. Synthetic miscalibration worlds W1, W2 exactly as round 4 (same construction, same seeds
    20261217+i, 4000 draws), D9 more-labels schedule: D9 vs G1 (scenario check) vs G2 (global check).
 3. Power on subsets of the real outcomes and under Bernoulli(prob_full), n = 3..6, both drop_s11.
"""
from __future__ import annotations
import itertools, json, random, sys
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis_round4"))
from audit_d9_random_orders import agent_input, run_order, ppi_decide, SimSession  # noqa
from agents.audit_common import BoundState
from agents.r3_common import prob_lookup
from agents.r6_common import poisson_binomial_lower_tail, BETA, N_MIN
from agents.r5_v1_anchor_srs_split import run as run_v1
from bench.protocol import load_locked_config

NDRAW = 4000


def check_from_values(probs, ys):
    n = len(probs)
    if n < N_MIN:
        return "无法检查", None
    p = poisson_binomial_lower_tail(probs, int(sum(ys)))
    return ("不一致" if p <= BETA else "未发现不一致"), p


def main():
    cfg = load_locked_config()
    ai = agent_input(cfg); B = ai["B_total_reveals"]
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    labels = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    engines = sorted(labels)
    pf, _ = prob_lookup(ai)
    st0 = BoundState(ai); caps = dict(st0.cap)
    lost = dict(st0.lost)
    out = {"note": "事后审计；读取 labels/ 只为构造结局与评分。策略运行时未读取。", "beta": BETA, "n_min": N_MIN}

    # ---------- part 1: real outcomes on locked runs ----------
    real = {}
    for name in ["r6_g1_d9_scene_consistency", "r6_g2_d9_global_consistency", "r6_g3_r5v1_then_gated_ppi"]:
        d = json.loads((ROOT / f"results/{name}.json").read_text())
        rows = {}
        for s in d["agent_output"]["scenarios"]:
            dg = s["diagnostics"]
            if "r6_consistency" in dg or s["scenario_id"] == "drop_s11":
                rows[f"{s['dataset']}/{s['scenario_id']}"] = {
                    "decision": s["decision"], "conservative_decision": s.get("conservative_decision"),
                    **{k: dg.get(k) for k in ["r6_check_mode", "r6_n", "r6_sum_prob_full", "r6_T_observed", "r6_p_low",
                                              "r6_consistency", "r6_ppi_proposal", "d9_K_lower95", "r5_p_value"] if k in dg}}
        real[name] = {"primary": d["primary"], "false_over": d["secondary"]["n_false_over_alarm"], "scenarios": rows,
                      "reveal_log": [(r["dataset"], r["unit"], r["y_fail_within_horizon"]) for r in d["reveal_log"]]}
    # oracle: check on the full lost-alarm set of each drop_s11 and drop_s20 (uses labels; post hoc)
    oracle = {}
    for skey, lst in lost.items():
        if skey[1] in ("drop_s11", "drop_s20"):
            ds = skey[0]
            probs = [pf.get((ds, u), 0.5) for u in lst]; ys = [labels[(ds, u)] for u in lst]
            c, p = check_from_values(probs, ys)
            # upper tail too, descriptive
            oracle[f"{ds}/{skey[1]}"] = {"M": len(lst), "sum_prob_full": round(sum(probs), 4), "K_true": int(sum(ys)),
                                          "p_low": p, "check": c, "cap": caps[ds]}
    real["oracle_full_lost_sets_posthoc"] = oracle
    out["part1_real_outcomes"] = real

    # ---------- part 2: synthetic worlds ----------
    drop = {ds: lost[(ds, "drop_s11")] for ds in caps}

    def probs_for(world):
        p = {}; info = {}
        for ds in caps:
            M = len(drop[ds]); target = caps[ds]
            if world == "W1_uninformative_boundary":
                for e in engines:
                    if e[0] == ds: p[e] = target / M
                info[ds] = {"q_all": target / M}
            else:
                hi = [u for u in drop[ds] if pf[(ds, u)] >= 0.6]
                lo = [u for u in drop[ds] if pf[(ds, u)] < 0.6]
                b = target / (len(hi) / 4 + len(lo)); a = b / 4
                for e in engines:
                    if e[0] == ds:
                        p[e] = a if pf[e] >= 0.6 else b
                info[ds] = {"n_hi": len(hi), "n_lo": len(lo), "p_fail_if_prob_ge_0.6": round(a, 4), "p_fail_if_prob_lt_0.6": round(b, 4)}
        return p, info

    def truth_of(synth):
        t = {}
        for skey, lst in lost.items():
            ds = skey[0]; K = sum(synth[(ds, u)] for u in lst)
            t[skey] = "超限" if K / ai["N"][ds] > ai["L_rate"] else "未超限"
        return t

    def decisions_all(st, synth_pf):
        """Return per-scenario decisions for D9, G1, G2 on the D9 schedule state st."""
        glob_units = sorted(st.known.keys())
        gc, gp = check_from_values([synth_pf.get(k, 0.5) for k in glob_units], [st.known[k] for k in glob_units])
        res = {}
        for skey in st.lost:
            cons = st.decision(skey)
            if cons != "证据不足":
                res[skey] = {"cons": cons, "d9": cons, "g1": cons, "g2": cons, "scene_check": None}
                continue
            prop, _ = ppi_decide(st, synth_pf, skey)
            ds = skey[0]
            units = [(ds, u) for u in st.lost[skey] if (ds, u) in st.known]
            sc, sp = check_from_values([synth_pf.get(k, 0.5) for k in units], [st.known[k] for k in units])
            g1 = "超限" if (prop == "超限" and sc == "未发现不一致") else "证据不足"
            g2 = "超限" if (prop == "超限" and gc == "未发现不一致") else "证据不足"
            res[skey] = {"cons": cons, "d9": prop, "g1": g1, "g2": g2, "scene_check": sc, "global_check": gc}
        return res

    def score(decs, truth, key):
        c = dg = ins = fo = 0
        for s, v in decs.items():
            d = v[key]
            if d == "证据不足": ins += 1
            elif d == truth[s]: c += 1
            if truth[s] == "超限" and d == "未超限": dg += 1
            if truth[s] == "未超限" and d == "超限": fo += 1
        return c, dg, ins, fo

    worlds = {}
    for world in ("W1_uninformative_boundary", "W2_anti_informative"):
        p, info = probs_for(world)
        agg = {ds: Counter() for ds in caps}
        tot = {k: Counter() for k in ("d9", "g1", "g2")}
        chk_counts = {ds: Counter() for ds in caps}
        for seed in range(NDRAW):
            rng = random.Random(20261217 + seed)
            synth = {e: int(rng.random() < p[e]) for e in engines}
            st, pfd = run_order(ai, synth, B, lambda c: c[1])
            truth = truth_of(synth)
            decs = decisions_all(st, pfd)
            for k in tot:
                c, dg, ins, fo = score(decs, truth, k)
                tot[k]["correct_sum"] += c; tot[k]["dangerous_sum"] += dg; tot[k]["false_over_sum"] += fo
                tot[k][f"correct_eq_{c}"] += 1
            for ds in caps:
                skey = (ds, "drop_s11"); a = agg[ds]; v = decs[skey]
                a["draws"] += 1
                if v["scene_check"] is not None:
                    chk_counts[ds][f"scene_{v['scene_check']}"] += 1
                    chk_counts[ds][f"global_{v['global_check']}"] += 1
                K = sum(synth[(ds, u)] for u in drop[ds])
                if K <= caps[ds]:
                    a["true_not_over"] += 1
                    for k in ("d9", "g1", "g2"):
                        if v[k] == "超限": a[f"false_over_{k}"] += 1
                    if v["d9"] == "超限":
                        if v["g1"] != "超限": a["d9_false_over_blocked_by_g1"] += 1
                        if v["g2"] != "超限": a["d9_false_over_blocked_by_g2"] += 1
                else:
                    a["true_over"] += 1
                    for k in ("d9", "g1", "g2"):
                        if v[k] == "超限": a[f"true_over_declared_{k}"] += 1
                    if v["d9"] == "超限":
                        if v["g1"] != "超限": a["d9_true_over_blocked_by_g1"] += 1
                        if v["g2"] != "超限": a["d9_true_over_blocked_by_g2"] += 1
        res = {}
        for ds, c in agg.items():
            d = dict(c)
            for k in ("d9", "g1", "g2"):
                d[f"false_over_rate_{k}"] = round(c[f"false_over_{k}"] / c["true_not_over"], 4) if c["true_not_over"] else None
                d[f"true_over_declared_rate_{k}"] = round(c[f"true_over_declared_{k}"] / c["true_over"], 4) if c["true_over"] else None
            d["g1_block_rate_among_d9_false_over"] = round(c["d9_false_over_blocked_by_g1"] / c["false_over_d9"], 4) if c["false_over_d9"] else None
            d["g2_block_rate_among_d9_false_over"] = round(c["d9_false_over_blocked_by_g2"] / c["false_over_d9"], 4) if c["false_over_d9"] else None
            d["g1_block_rate_among_d9_true_over_declared"] = round(c["d9_true_over_blocked_by_g1"] / c["true_over_declared_d9"], 4) if c["true_over_declared_d9"] else None
            d["g2_block_rate_among_d9_true_over_declared"] = round(c["d9_true_over_blocked_by_g2"] / c["true_over_declared_d9"], 4) if c["true_over_declared_d9"] else None
            d["check_outcomes_among_conservative_undecided"] = dict(chk_counts[ds])
            d["design"] = info[ds]
            res[ds] = d
        worlds[world] = {"by_drop_s11": res, "overall_all_18_scenarios": {k: dict(v) for k, v in tot.items()}}
    out["part2_synthetic_worlds"] = {"draws": NDRAW, "worlds": worlds}

    # criterion (preregistered): W2 FD002 false-over rate with check <= half of without check
    w2 = worlds["W2_anti_informative"]["by_drop_s11"]["FD002"]
    crit = {}
    for k in ("g1", "g2"):
        crit[k] = {"false_over_rate_d9": w2["false_over_rate_d9"], f"false_over_rate_{k}": w2[f"false_over_rate_{k}"],
                   "ratio": round(w2[f"false_over_rate_{k}"] / w2["false_over_rate_d9"], 4) if w2["false_over_rate_d9"] else None,
                   "meets_half_criterion": (w2[f"false_over_rate_{k}"] <= 0.5 * w2["false_over_rate_d9"]) if w2["false_over_rate_d9"] else None}
    out["part2_preregistered_criterion"] = crit

    # ---------- part 3: power on subsets ----------
    power = {}
    for ds in caps:
        lst = drop[ds]
        for n in (3, 4, 5, 6):
            subs = list(itertools.combinations(lst, n))
            real_flag = 0
            for S in subs:
                c, _ = check_from_values([pf[(ds, u)] for u in S], [labels[(ds, u)] for u in S])
                real_flag += c == "不一致"
            # Bernoulli(prob_full): exact enumeration over outcome patterns
            bern_flag = 0.0
            for S in subs:
                probs = [pf[(ds, u)] for u in S]
                for pattern in itertools.product((0, 1), repeat=n):
                    w = 1.0
                    for pr, y in zip(probs, pattern):
                        w *= pr if y else 1 - pr
                    c, _ = check_from_values(probs, pattern)
                    bern_flag += w * (c == "不一致")
            # synthetic W2 distribution on subsets (exact enumeration weighted)
            power[f"{ds}/drop_s11/n={n}"] = {"n_subsets": len(subs),
                                              "flag_rate_real_outcomes": round(real_flag / len(subs), 4),
                                              "flag_rate_under_bernoulli_prob_full": round(bern_flag / len(subs), 4)}
    # W2 subset flag rates via enumeration of patterns weighted by W2 probabilities
    pW2, _ = probs_for("W2_anti_informative")
    for ds in caps:
        lst = drop[ds]
        for n in (3, 4, 5, 6):
            subs = list(itertools.combinations(lst, n)); flag = 0.0
            for S in subs:
                probs = [pf[(ds, u)] for u in S]
                for pattern in itertools.product((0, 1), repeat=n):
                    w = 1.0
                    for u, y in zip(S, pattern):
                        q = pW2[(ds, u)]; w *= q if y else 1 - q
                    c, _ = check_from_values(probs, pattern)
                    flag += w * (c == "不一致")
            power[f"{ds}/drop_s11/n={n}"]["flag_rate_under_W2"] = round(flag / len(subs), 4)
    pW1, _ = probs_for("W1_uninformative_boundary")
    for ds in caps:
        lst = drop[ds]
        for n in (3, 4, 5, 6):
            subs = list(itertools.combinations(lst, n)); flag = 0.0
            for S in subs:
                probs = [pf[(ds, u)] for u in S]
                for pattern in itertools.product((0, 1), repeat=n):
                    w = 1.0
                    for u, y in zip(S, pattern):
                        q = pW1[(ds, u)]; w *= q if y else 1 - q
                    c, _ = check_from_values(probs, pattern)
                    flag += w * (c == "不一致")
            power[f"{ds}/drop_s11/n={n}"]["flag_rate_under_W1"] = round(flag / len(subs), 4)
    out["part3_power_subsets"] = power

    (ROOT / "analysis_round6/posthoc_consistency_audit_round6.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
