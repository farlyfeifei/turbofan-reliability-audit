#!/usr/bin/env python3
"""Independent exact post-hoc design-success computation for 14B S1 and S2 (new file v2, read-only verification).
v1 (exact_14b_design_success_round15.py) nested ordered enumerations of both datasets (~1e10 paths) and ended without
output; v2 groups ordered paths by the reviewed set (early stop depends on the reviewed set only up to order through f),
so it enumerates FD002 ordered paths (116,280) once and FD004 subsets.
Reads labels/ (post-hoc only). Does not modify analysis_round14b_adaptive_exact/.
All 18 scenario decisions are recomputed from conservative bounds plus the agent's own exact test (reject_count_pps).
"""
import importlib, itertools, json, sys, os, time
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from bench.protocol import load_locked_config, load_public_alarm_diff, load_public_scenarios, make_session
from bench.score import score
from agents.audit_common import BoundState
from agents.r5_common import n_scenarios_served
from agents.r9_common import prob_full_lookup, seq_pps_draw, subset_probabilities
from agents.r14b_common import G_MILD_FD004_N5, G_Q4, reject_count_pps, size_trunc

OUT = Path(__file__).with_suffix(".json")
assert not OUT.exists()
cfg = load_locked_config(); hyp = cfg["budget_and_limit_HYPOTHESIS"]
def ai(seed=None):
    return {"bench_id": cfg["bench_id"], "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
            "threshold": cfg["model"]["threshold"], "fill_rule": cfg["model"]["fill_rule"],
            "datasets": cfg["datasets"], "scenarios_ids": cfg["scenarios"], "N": cfg["N"],
            "B_total_reveals": hyp["B_total_reveals"], "L_rate": hyp["L_rate"],
            "hypothesis_warning": hyp["warning"], "random_seed": cfg["random_seed"] if seed is None else seed,
            "scenarios": load_public_scenarios(cfg), "alarm_diff": load_public_alarm_diff(cfg)}
t0 = time.time()
ai0 = ai(); st0 = BoundState(ai0); pf = prob_full_lookup(ai0); cap = dict(st0.cap)
lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
anchors = {}
for ds in ["FD002", "FD004"]:
    s20 = st0.lost[(ds, "drop_s20")]
    anchors[ds] = min(s20, key=lambda u: (-n_scenarios_served(st0, ds, u), u))
base_known = {(ds, anchors[ds]): Y[(ds, anchors[ds])] for ds in anchors}
res = {"note": __doc__, "anchors": {ds: {"unit": anchors[ds], "y": base_known[(ds, anchors[ds])]} for ds in anchors}, "cap": cap}
truth = {}
for k, L in st0.lost.items():
    K = sum(Y[(k[0], u)] for u in L)
    truth[k] = "超限" if K > cap[k[0]] else "未超限"
res["truth"] = {f"{a}/{b}": v for (a, b), v in truth.items()}
SCEN = sorted(truth)

def cons(ds, sid, known_ds):
    L = st0.lost[(ds, sid)]
    kk = sum(known_ds[u] for u in L if u in known_ds)
    un = sum(1 for u in L if u not in known_ds)
    if kk > cap[ds]: return "超限"
    if kk + un <= cap[ds]: return "未超限"
    return "证据不足"

def dataset_decisions(ds, known_ds, reject_s11):
    out = {}
    for (d, sid) in SCEN:
        if d != ds: continue
        c = cons(ds, sid, known_ds)
        if sid == "drop_s11" and c == "证据不足" and reject_s11:
            c = "超限"
        out[(d, sid)] = c
    return out

def tally_ds(dec):
    c = dg = ins = fo = 0
    for k, d in dec.items():
        t = truth[k]
        if d in ("超限", "未超限") and d == t: c += 1
        if t == "超限" and d == "未超限": dg += 1
        if t == "未超限" and d == "超限": fo += 1
        if d == "证据不足": ins += 1
    return (c, dg, ins, fo)

def ordered_paths(weights, n):
    out = []
    def rec(rem, prefix, p):
        if len(prefix) == n:
            out.append((tuple(prefix), p)); return
        tot = sum(weights[i] for i in rem)
        for i in list(rem):
            pi = (weights[i] / tot) if tot > 0 else 1.0 / len(rem)
            rec([j for j in rem if j != i], prefix + [i], p * pi)
    rec(list(range(len(weights))), [], 1.0)
    return out

frames = {ds: sorted(u for u in st0.lost[(ds, "drop_s11")] if u != anchors[ds]) for ds in ["FD002", "FD004"]}
anchor_in_s11 = {ds: anchors[ds] in st0.lost[(ds, "drop_s11")] for ds in anchors}
res["frames"] = {ds: {"M": len(frames[ds]), "anchor_in_drop_s11": anchor_in_s11[ds],
                      "K_frame_posthoc": sum(Y[(ds, u)] for u in frames[ds])} for ds in frames}
base_ds = {ds: {anchors[ds]: base_known[(ds, anchors[ds])]} for ds in anchors}

# conservative status of drop_s11 after anchors
cons_after_anchor = {ds: cons(ds, "drop_s11", base_ds[ds]) for ds in anchors}
res["cons_drop_s11_after_anchors"] = cons_after_anchor

rej_cache = {}
def rej(ds, weights, k_prev, n, f):
    key = (ds, tuple(weights), k_prev, n, f)
    if key not in rej_cache:
        rej_cache[key] = bool(reject_count_pps(list(weights), k_prev, cap[ds], n, f)["reject"]) if n > 0 else False
    return rej_cache[key]

def kprev_frame(ds, known_ds, drawn):
    pre = [u for u in st0.lost[(ds, "drop_s11")] if u in known_ds and u not in drawn]
    return sum(known_ds[u] for u in pre), sorted(u for u in st0.lost[(ds, "drop_s11")] if u not in pre)

# ---------------- S1 ----------------
# Budget: 10 - 2 anchors = 8 for the two drop_s11 (given both remain undecided).
w2 = [size_trunc(pf[("FD002", u)], G_Q4["FD002"]) for u in frames["FD002"]]
paths2 = ordered_paths(w2, 4)
fd002_terminal = defaultdict(float)   # (frozenset drawn, used) -> prob
for order, p in paths2:
    f = 0; used = 0
    for m, i in enumerate(order, 1):
        f += Y[("FD002", frames["FD002"][i])]; used = m
        if m == 2 and f == 0: break
        if m == 3 and f == 3: break
        if m == 3 and f <= 1: break
    fd002_terminal[(frozenset(frames["FD002"][i] for i in order[:used]), used)] += p

fd004_subsets = {}
def fd004_subset_dist(n_plan):
    if n_plan in fd004_subsets: return fd004_subsets[n_plan]
    if n_plan >= 5:
        gamma = G_MILD_FD004_N5; ntake = 5
    else:
        gamma = G_Q4["FD004"]; ntake = max(n_plan, 0)
    w = [size_trunc(pf[("FD004", u)], gamma) for u in frames["FD004"]]
    dist = {}
    if ntake > 0:
        for mask, p in subset_probabilities(w, ntake).items():
            dist[frozenset(frames["FD004"][i] for i in range(len(w)) if (mask >> i) & 1)] = p
    else:
        dist[frozenset()] = 1.0
    fd004_subsets[n_plan] = (dist, gamma)
    return fd004_subsets[n_plan]

fd002_cache = {}
def fd002_outcome(drawn):
    if drawn in fd002_cache: return fd002_cache[drawn]
    kd = dict(base_ds["FD002"])
    for u in drawn: kd[u] = Y[("FD002", u)]
    kprev, frame = kprev_frame("FD002", kd, drawn)
    f = sum(kd[u] for u in drawn)
    r = rej("FD002", tuple(size_trunc(pf[("FD002", u)], G_Q4["FD002"]) for u in frame), kprev, len(drawn), f)
    t = tally_ds(dataset_decisions("FD002", kd, r))
    fd002_cache[drawn] = (t, r, st_undecided_after(kd))
    return fd002_cache[drawn]

def st_undecided_after(kd):
    return cons("FD002", "drop_s11", kd) == "证据不足"

fd004_cache = {}
def fd004_outcome(drawn, gamma):
    key = (drawn, gamma)
    if key in fd004_cache: return fd004_cache[key]
    kd = dict(base_ds["FD004"])
    for u in drawn: kd[u] = Y[("FD004", u)]
    kprev, frame = kprev_frame("FD004", kd, drawn)
    f = sum(kd[u] for u in drawn)
    r = rej("FD004", tuple(size_trunc(pf[("FD004", u)], gamma) for u in frame), kprev, len(drawn), f)
    t = tally_ds(dataset_decisions("FD004", kd, r))
    fd004_cache[key] = (t, r)
    return fd004_cache[key]

dist = Counter(); alloc = Counter(); p_r1 = 0.0; p_both = 0.0
for (drawn2, used), p in fd002_terminal.items():
    t2, r1, und2 = fd002_outcome(drawn2)
    n_plan = 8 - used
    d4, gamma4 = fd004_subset_dist(n_plan)
    p_r1 += p * r1
    for s4, p4 in d4.items():
        t4, r2 = fd004_outcome(s4, gamma4)
        tot = tuple(a + b for a, b in zip(t2, t4))
        dist[tot] += p * p4
        alloc[(used, len(s4))] += p * p4
        p_both += p * p4 * (r1 and r2)

def summarize(dist):
    byc = defaultdict(float)
    for k, v in dist.items(): byc[k[0]] += v
    return {"distribution": {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(dist.items())},
            "distribution_correct": {str(k): v for k, v in sorted(byc.items())},
            "P18": sum(v for k, v in dist.items() if k[0] == 18),
            "P_dangerous_gt0": sum(v for k, v in dist.items() if k[1] > 0),
            "P_false_over_gt0": sum(v for k, v in dist.items() if k[3] > 0),
            "total_prob": sum(dist.values())}
s1 = summarize(dist)
s1["P_FD002_reject"] = p_r1
s1["P_both_drop_s11_reject"] = p_both
s1["allocation_distribution"] = {f"fd002_used={a},fd004_n={b}": v for (a, b), v in sorted(alloc.items())}

# emulation check against actual agent runs for seeds 0..29 and locked seed
mod = importlib.import_module("agents.r14b_s1_seq_fd002_q4_fd004_mild_n5")
def actual(seed):
    s = make_session(cfg); out = mod.run(ai(seed), s); sc = score(out, s.reveals_used, cfg)
    known = {}
    for rv in s.reveals if hasattr(s, "reveals") else []:
        pass
    return sc, out
# replicate decisions from enumerated sets for seeds by reproducing the agent's draw
def s1_emulate(seed):
    u2 = frames["FD002"]; w2d = {u: size_trunc(pf[("FD002", u)], G_Q4["FD002"]) for u in u2}
    take2 = seq_pps_draw(f"{seed}|r14b|s1|pps|FD002|drop_s11", u2, w2d, 4)
    f = 0; used = 0
    for m, u in enumerate(take2, 1):
        f += Y[("FD002", u)]; used = m
        if m == 2 and f == 0: break
        if m == 3 and f == 3: break
        if m == 3 and f <= 1: break
    drawn2 = frozenset(take2[:used]); n_plan = 8 - used
    if n_plan >= 5:
        gamma = G_MILD_FD004_N5; nt = 5; ss = f"{seed}|r14b|s1|pps_mild|FD004|drop_s11"
    else:
        gamma = G_Q4["FD004"]; nt = n_plan; ss = f"{seed}|r14b|s1|pps_q4|FD004|drop_s11"
    u4 = frames["FD004"]; w4 = {u: size_trunc(pf[("FD004", u)], gamma) for u in u4}
    take4 = seq_pps_draw(ss, u4, w4, nt) if nt > 0 else []
    t2 = fd002_outcome(drawn2)[0]; t4 = fd004_outcome(frozenset(take4), gamma)[0]
    return tuple(a + b for a, b in zip(t2, t4)), used, len(take4)

checks = []
for seed in [cfg["random_seed"]] + list(range(40)):
    s = make_session(cfg); out = mod.run(ai(seed), s); sc = score(out, s.reveals_used, cfg); p = sc["primary"]
    act = (p["n_correct_definite"], p["n_dangerous_misjudge"], p["n_insufficient"], sc["secondary"]["n_false_over_alarm"])
    em, used, n4 = s1_emulate(seed)
    checks.append({"seed": seed, "actual": list(act), "emulated": list(em), "match": list(act) == list(em), "reveals": sc["reveals_used"], "fd002_used": used, "fd004_n": n4})
s1["emulation_check"] = {"n": len(checks), "n_match": sum(c["match"] for c in checks), "details": checks}
res["S1_exact"] = s1
print("S1", json.dumps({k: v for k, v in s1.items() if k != "emulation_check"}, ensure_ascii=False), "emul", s1["emulation_check"]["n_match"], "/", len(checks), round(time.time() - t0), flush=True)
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("wrote", OUT)
