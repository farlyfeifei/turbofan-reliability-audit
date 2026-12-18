#!/usr/bin/env python3
"""14A POSTHOC + type-I + rerun consistency. Labels only here (after strategy runs)."""
from __future__ import annotations
import hashlib, json, math, shutil, subprocess, sys, time, itertools
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis_round9"))
sys.path.insert(0, "/workspace/turbofan-audit-r13")
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score
from agents.audit_common import BoundState
from agents.r9_common import subset_probabilities, pps_exact_test, prob_full_lookup, seq_pps_draw
from agents.r7_common import strata_of
from pps_enum_public_round9 import pf, frame_after_anchor
import fast_eval_round13 as FE
import agents.r14a_a1_plain_best44 as A1
import agents.r14a_a2_excl_pps44 as A2
import agents.r14a_a3_asym35 as A3

ALPHA = 0.05
CAP = {"FD002": 5, "FD004": 4}
AGENTS = {
    "r14a_a1_plain_best44": ("agents.r14a_a1_plain_best44", A1),
    "r14a_a2_excl_pps44": ("agents.r14a_a2_excl_pps44", A2),
    "r14a_a3_asym35": ("agents.r14a_a3_asym35", A3),
}

def agent_input(cfg, seed=None):
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"] if seed is None else seed,
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}

def max_typeI_fullframe(ds, n, wfn, k_prev=0):
    fr = list(frame_after_anchor(ds))
    w = [wfn(ds, u) for u in fr]
    M = len(fr); c = CAP[ds] - k_prev
    pr = subset_probabilities([max(1e-15, float(x)) for x in w], n)
    masks = np.array(list(pr), dtype=np.uint32)
    probs = np.ascontiguousarray([pr[int(m)] for m in masks], dtype=np.float64)
    h0 = np.array([sum(1 << i for i in s) for k in range(0, max(c, -1) + 1) for s in itertools.combinations(range(M), k)], dtype=np.uint32)
    mp = np.zeros(n + 1)
    FE.lib.maxp(len(masks), len(h0), masks.ctypes.data, probs.ctypes.data, h0.ctypes.data, n, mp.ctypes.data)
    maxp = {f: float(min(1.0, mp[f])) for f in range(n + 1)}
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    # worst-case type I = max over H0 of P(f in rej) = maxp[min(rej)] if rej else 0
    worst = max((maxp[f] for f in rej), default=0.0) if rej else 0.0
    # actually type I for the test "reject if f in rej" equals max_{f in rej} maxp[f] wait no:
    # P(reject|A) = P(f(S) in rej | A) = sum_{f in rej} P(f|A) <= max? 
    # Since rej is upper tail {f: maxp[f]<=alpha}, and maxp[f]=max_A P(F>=f|A),
    # the standard result is size <= alpha. Compute explicitly max_A P(F in rej|A).
    bits = ((masks[:, None].astype(np.int64) >> np.arange(M)[None, :]) & 1).astype(np.uint8)
    worst = 0.0
    for am in h0:
        hb = np.array([((int(am) >> i) & 1) for i in range(M)], dtype=np.uint8)
        F = bits @ hb
        p = float(sum(probs[i] for i, f in enumerate(F) if int(f) in rej))
        if p > worst: worst = p
    return {"max_typeI": worst, "rejection_region_f": rej, "max_p_by_f": maxp, "M": M, "n": n}

def max_typeI_excl(ds, n, wfn, k_prev=0):
    cfg = load_locked_config(); ai = agent_input(cfg)
    st = BoundState(ai)
    _A, B = strata_of(st, ds)
    fr = [u for u in B if u in set(frame_after_anchor(ds))]
    # actually exclusive unrevealed after anchor: frame_after_anchor already removed anchor; B may include anchor if exclusive? Anchor is shared usually.
    fr = [u for u in B if u != None]
    # remove anchor if present
    fr = [u for u in fr if u in set(frame_after_anchor(ds)) or True]
    # Use B intersected with units that would be candidates after V1: not the anchor unit if it was in B
    anchor_removed = set(frame_after_anchor(ds))  # s11 unrevealed after anchor
    fr = [u for u in B if u in anchor_removed]
    w = [wfn(ds, u) for u in fr]
    M = len(fr); c = CAP[ds] - k_prev
    pr = subset_probabilities([max(1e-15, float(x)) for x in w], n)
    masks = np.array(list(pr), dtype=np.uint32)
    probs = np.ascontiguousarray([pr[int(m)] for m in masks], dtype=np.float64)
    h0 = np.array([sum(1 << i for i in s) for k in range(0, max(c, -1) + 1) for s in itertools.combinations(range(M), k)], dtype=np.uint32)
    mp = np.zeros(n + 1)
    FE.lib.maxp(len(masks), len(h0), masks.ctypes.data, probs.ctypes.data, h0.ctypes.data, n, mp.ctypes.data)
    maxp = {f: float(min(1.0, mp[f])) for f in range(n + 1)}
    rej = [f for f in range(n + 1) if maxp[f] <= ALPHA + 1e-12]
    bits = ((masks[:, None].astype(np.int64) >> np.arange(M)[None, :]) & 1).astype(np.uint8)
    worst = 0.0
    for am in h0:
        hb = np.array([((int(am) >> i) & 1) for i in range(M)], dtype=np.uint8)
        F = bits @ hb
        p = float(sum(float(probs[i]) for i, f in enumerate(F) if int(f) in rej))
        if p > worst: worst = p
    return {"max_typeI": worst, "rejection_region_f": rej, "max_p_by_f": maxp, "M": M, "n": n, "frame": fr}

def exact_design_success(name, size_fn, n_by_ds, frame_fn):
    """Enumerate all PPS subsets per dataset; convolve correct counts. POSTHOC reads labels."""
    cfg = load_locked_config(); ai = agent_input(cfg)
    lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
    Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
    st0 = BoundState(ai); cap = dict(st0.cap)
    # truth for nontargets under V1 anchors (locked outcomes)
    # Use same approach as round12: per dataset, with k_prev from anchors true Y, frame, enumerate
    # Anchors fixed to true Y
    from agents.r5_common import n_scenarios_served
    per = {}
    for ds in ("FD002", "FD004"):
        n = n_by_ds[ds]
        # anchor unit
        s20 = st0.lost[(ds, "drop_s20")]
        anc = min(s20, key=lambda u: (-n_scenarios_served(st0, ds, u), u))
        y_anc = Y[(ds, anc)]
        # pre-revealed for s11: anc if in s11
        s11 = list(st0.lost[(ds, "drop_s11")])
        pre = [anc] if anc in s11 else []
        k_prev = sum(Y[(ds, u)] for u in pre)
        frame = frame_fn(st0, ds, set(pre))
        w = [size_fn(ds, u) for u in frame]
        yy = [Y[(ds, u)] for u in frame]
        pr = subset_probabilities([max(1e-15, float(x)) for x in w], n)
        # rejection region
        M = len(frame); c = cap[ds] - k_prev
        masks = np.array(list(pr), dtype=np.uint32)
        probs = np.ascontiguousarray([pr[int(m)] for m in masks], dtype=np.float64)
        h0 = np.array([sum(1 << i for i in s) for k in range(0, max(c, -1) + 1) for s in itertools.combinations(range(M), k)], dtype=np.uint32)
        mp = np.zeros(n + 1)
        if len(h0):
            FE.lib.maxp(len(masks), len(h0), masks.ctypes.data, probs.ctypes.data, h0.ctypes.data, n, mp.ctypes.data)
        rej = set(f for f in range(n + 1) if mp[f] <= ALPHA + 1e-12)
        # nontarget correctness with only anchor revealed: compute once
        # For locked truth, count how many of 9 scenarios in ds are correctly decided with only anchor + s11 decision
        # Correct definite for drop_s11 if reject (truth is 超限 for both) or conservative proves 超限
        # Other 8: use conservative with known={anc:y_anc} plus any sampled units' Y when scoring each sample.
        # Round12 method: nontarget decisions depend only on anchor (samples from s11 exclusive don't affect other scenarios if exclusive; but fullframe samples can hit shared units!)
        # Proper: for each sample, update known with sample Y, compute all 9 decisions, count correct.
        truth_dec = {}
        for sid in cfg["scenarios"]:
            key = (ds, sid)
            L = st0.lost.get(key, [])
            if not L:
                truth_dec[sid] = "未超限"; continue
            K = sum(Y[(ds, u)] for u in L)
            truth_dec[sid] = "超限" if K > cap[ds] else "未超限"
        # distribution of correct count in this dataset (0..9)
        dist = Counter()
        p_s11 = 0.0
        for m, p in pr.items():
            known = {anc: y_anc} if True else {}
            # add pre already
            known = {(ds, u): Y[(ds, u)] for u in pre}
            chosen = [frame[i] for i in range(M) if (m >> i) & 1]
            for u in chosen:
                known[(ds, u)] = Y[(ds, u)]
            f = sum(Y[(ds, u)] for u in chosen)
            # decisions
            correct = 0
            s11_ok = False
            for sid in cfg["scenarios"]:
                key = (ds, sid)
                L = st0.lost.get(key, [])
                if len(L) == 0:
                    dec = "未超限"
                else:
                    k = sum(known.get((ds, u), 0) for u in L if (ds, u) in known)
                    un = sum(1 for u in L if (ds, u) not in known)
                    if k > cap[ds]:
                        dec = "超限"
                    elif k + un <= cap[ds]:
                        dec = "未超限"
                    else:
                        dec = "证据不足"
                if sid == "drop_s11" and dec == "证据不足":
                    if chosen and (f in rej or k_prev + f > cap[ds]):
                        # wait k_prev already in known via pre; f is sample failures
                        # test uses k_prev from pre and f from sample
                        if f in rej or (k_prev + f) > cap[ds]:
                            dec = "超限"
                    # use exact: k_prev + f > cap OR f in rej
                    if (k_prev + f) > cap[ds] or f in rej:
                        dec = "超限"
                if dec in ("超限", "未超限") and dec == truth_dec[sid]:
                    correct += 1
                    if sid == "drop_s11":
                        s11_ok = True
            dist[correct] += p
            if s11_ok:
                p_s11 += p
        total = sum(dist.values())
        per[ds] = {
            "correct_in_dataset_distribution": {str(k): float(v) for k, v in sorted(dist.items())},
            "P_drop_s11_correct_over": float(p_s11),
            "total": float(total),
            "n_subsets": len(pr),
            "n": n,
            "k_prev": k_prev,
            "M": M,
            "rejection_region_f": sorted(rej),
            "anchor": anc,
            "y_anchor": y_anc,
        }
    # convolve
    d2 = per["FD002"]["correct_in_dataset_distribution"]
    d4 = per["FD004"]["correct_in_dataset_distribution"]
    joint = Counter()
    for a, pa in d2.items():
        for b, pb in d4.items():
            joint[int(a) + int(b)] += float(pa) * float(pb)
    return {
        "note": "事后审计；读取 labels/ 只为枚举设计下结果。策略运行时未读。",
        "per_dataset": per,
        "distribution_correct": {str(k): float(v) for k, v in sorted(joint.items())},
        "P18": float(joint.get(18, 0.0)),
        "P17": float(joint.get(17, 0.0)),
        "P16": float(joint.get(16, 0.0)),
        "method": "两数据集独立抽样，逐数据集枚举后卷积",
    }

def main():
    t0 = time.time()
    res = {"preg_sha256": Path("analysis_round14a_budget_strat/预登记_14a.sha256").read_text().split()[0],
           "locked_sha256": hashlib.sha256(Path("config/locked.json").read_bytes()).hexdigest()}
    # Rerun consistency
    rerun_dir = Path("/tmp/r14a_rerun"); rerun_dir.mkdir(parents=True, exist_ok=True)
    rerun = {}
    for short, (mod, _) in AGENTS.items():
        src = Path(f"results/{short}.json")
        dst = rerun_dir / f"{short}.json"
        subprocess.check_call([sys.executable, "-m", "bench.run", "--agent", mod, "--out", str(dst)])
        a = json.loads(src.read_text()); b = json.loads(dst.read_text())
        # compare primary fields and agent_output decisions / reveal_log
        same = (a["primary"] == b["primary"] and a["secondary"] == b["secondary"]
                and a.get("reveal_log") == b.get("reveal_log")
                and a["agent_output"]["scenarios"] == b["agent_output"]["scenarios"])
        rerun[short] = {"identical": same, "primary": a["primary"], "secondary_false_over": a["secondary"]["n_false_over_alarm"],
                        "reveals": a["secondary"]["reveals_used"]}
        print("rerun", short, same, flush=True)
    res["rerun"] = rerun

    # Type I
    def w_a1(ds, u):
        c, g = A1.PARAMS[ds]; return min(pf[(ds, u)], c) ** g
    def w_a2(ds, u):
        c, g = A2.PARAMS[ds]; return min(pf[(ds, u)], c) ** g
    def w_a3(ds, u):
        return A3.size(pf[(ds, u)], ds)

    typeI = {}
    typeI["a1"] = {ds: max_typeI_fullframe(ds, 4, w_a1) for ds in ("FD002", "FD004")}
    typeI["a2"] = {ds: max_typeI_excl(ds, 4, w_a2) for ds in ("FD002", "FD004")}
    typeI["a3"] = {"FD002": max_typeI_fullframe("FD002", 3, w_a3), "FD004": max_typeI_fullframe("FD004", 5, w_a3)}
    for k, v in typeI.items():
        for ds, r in v.items():
            print("typeI", k, ds, "max", r["max_typeI"], "rej", r["rejection_region_f"], flush=True)
            # strip long frames
            r.pop("frame", None)
    res["typeI"] = typeI

    # Posthoc exact design success
    cfg = load_locked_config(); ai = agent_input(cfg); st0 = BoundState(ai)

    def frame_full(st, ds, pre):
        return [u for u in st.lost[(ds, "drop_s11")] if u not in pre]

    def frame_excl(st, ds, pre):
        _A, B = strata_of(st, ds)
        return [u for u in B if u not in pre]

    post = {}
    post["a1"] = exact_design_success("a1", w_a1, {"FD002": 4, "FD004": 4}, frame_full)
    print("post a1 P18", post["a1"]["P18"], flush=True)
    post["a2"] = exact_design_success("a2", w_a2, {"FD002": 4, "FD004": 4}, frame_excl)
    print("post a2 P18", post["a2"]["P18"], flush=True)
    post["a3"] = exact_design_success("a3", w_a3, {"FD002": 3, "FD004": 5}, frame_full)
    print("post a3 P18", post["a3"]["P18"], flush=True)
    res["posthoc_design_success"] = post
    res["baselines"] = {"V1_P18": 0.60989, "Q4_P18": 0.77226}
    res["elapsed_sec"] = time.time() - t0
    out = Path(__file__).with_name("posthoc_and_typeI_round14a.json")
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print("WROTE", out)
    print(json.dumps({
        "rerun": {k: v["identical"] for k, v in rerun.items()},
        "locked": {k: [v["primary"]["n_correct_definite"], v["primary"]["n_dangerous_misjudge"], v["primary"]["n_insufficient"]] for k, v in rerun.items()},
        "typeI_max": {k: {ds: r["max_typeI"] for ds, r in v.items()} for k, v in typeI.items()},
        "P18": {k: v["P18"] for k, v in post.items()},
        "P_s11": {k: v["per_dataset"][ds]["P_drop_s11_correct_over"] for k, v in post.items() for ds in ("FD002", "FD004")},
    }, indent=2))

if __name__ == "__main__":
    main()
