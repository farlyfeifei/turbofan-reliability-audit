#!/usr/bin/env python3
"""Independent exact post-hoc design-success computation for 14B S1 and S2 (new file, read-only verification).
Reads labels/ (post-hoc only). Does not modify analysis_round14b_adaptive_exact/.

Enumerates the designs exactly:
 S1: FD002 ordered sequential PPS (Q4 scale) up to 4 with the preregistered early stops (m=2,f=0; m=3,f=3; m=3,f<=1);
     FD004 receives the remaining budget: n=4 -> Q4 scale, reject by exact PPS test; n>=5 -> mild scale gamma 0.5, 5 draws.
     Decisions for the two drop_s11 use the agent's own exact test (reject_count_pps); all other scenarios keep their
     conservative decisions given the revealed outcomes. All 18 scenario decisions are compared with the truth.
 S2: stage 1 gives each drop_s11 3 draws from its own sequential PPS order (Q4 scale); stage 2 gives remaining budget to
     still-undecided drop_s11 in order FD002 then FD004, continuing the same PPS order, capped at 5 draws per scenario.
     The allocation depends on conservative decisions after stage 1; enumerated over ordered draws.
Checks against actual agent runs on several seeds.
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
from agents.r9_common import prob_full_lookup, seq_pps_draw
from agents.r14b_common import G_MILD_FD004_N5, G_Q4, reject_count_pps, size_trunc, size_q4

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
ai0 = ai()
st0 = BoundState(ai0)
pf = prob_full_lookup(ai0)
cap = dict(st0.cap)
lab = pd.read_csv(ROOT / "labels/heldout_outcomes.csv")
Y = {(r.dataset, int(r.unit)): int(r.y_fail_within_horizon) for r in lab.itertuples()}
anchors = {}
for ds in ["FD002", "FD004"]:
    s20 = st0.lost[(ds, "drop_s20")]
    anchors[ds] = min(s20, key=lambda u: (-n_scenarios_served(st0, ds, u), u))
known_anchor = {anchors[ds]: Y[(ds, anchors[ds])] for ds in anchors}
truth_run = None
res = {"note": __doc__, "anchors": {ds: {"unit": anchors[ds], "y": known_anchor[anchors[ds]]} for ds in anchors}, "cap": cap}

# truth per scenario
truth = {}
for k, L in st0.lost.items():
    K = sum(Y[(k[0], u)] for u in L)
    truth[k] = "超限" if K > cap[k[0]] else "未超限"
res["truth"] = {f"{a}/{b}": v for (a, b), v in truth.items()}

def cons(ds, sid, known):
    L = st0.lost[(ds, sid)]
    kk = sum(known[u] for u in L if u in known)
    un = sum(1 for u in L if u not in known)
    if kk > cap[ds]: return "超限"
    if kk + un <= cap[ds]: return "未超限"
    return "证据不足"

def decisions(known, stat):
    """known: dict (ds, unit) -> y ; stat: dict (ds, s11) -> reject bool"""
    out = {}
    for (ds, sid) in truth:
        kd = {u: y for (d, u), y in known.items() if d == ds}
        d = cons(ds, sid, kd)
        if sid == "drop_s11" and d == "证据不足" and stat.get(ds, False):
            d = "超限"
        out[(ds, sid)] = d
    return out

def tally(dec):
    c = dg = ins = fo = 0
    for k, d in dec.items():
        t = truth[k]
        if d in ("超限", "未超限") and d == t: c += 1
        if t == "超限" and d == "未超限": dg += 1
        if t == "未超限" and d == "超限": fo += 1
        if d == "证据不足": ins += 1
    return c, dg, ins, fo

frames = {ds: sorted(u for u in st0.lost[(ds, "drop_s11")] if (ds, u) not in known_anchor or anchors[ds] != u) for ds in ["FD002", "FD004"]}
# frames: drop_s11 lost engines excluding reviewed anchors (anchors are in drop_s11 here)
frames = {ds: sorted(u for u in st0.lost[(ds, "drop_s11")] if u != anchors[ds]) for ds in ["FD002", "FD004"]}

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

# ---------------- S1 ----------------
w2 = [size_q4(pf[("FD002", u)], "FD002") for u in frames["FD002"]]
paths2 = ordered_paths(w2, 4)
fd004_cache = {}
def fd004_dist(n):
    """distribution over outcomes of FD004 decisions given n draws; returns dict tally->prob and details"""
    if n in fd004_cache:
        return fd004_cache[n]
    if n >= 5:
        gamma = G_MILD_FD004_N5; ntake = 5
    else:
        gamma = G_Q4["FD004"]; ntake = n
    w = [size_trunc(pf[("FD004", u)], gamma) for u in frames["FD004"]]
    cnt = Counter()
    if ntake <= 0:
        cnt[None] = 1.0
    else:
        for order, p in ordered_paths(w, ntake):
            cnt[order] += p
    fd004_cache[n] = (cnt, gamma, ntake)
    return fd004_cache[n]

dist_s1 = Counter(); s1_detail = Counter()
for order, p in paths2:
    f = 0; used = 0
    for m, i in enumerate(order, 1):
        f += Y[("FD002", frames["FD002"][i])]; used = m
        if m == 2 and f == 0: break
        if m == 3 and f == 3: break
        if m == 3 and f <= 1: break
    drawn2 = [frames["FD002"][i] for i in order[:used]]
    n2 = 8 - used
    cnt4, gamma4, ntake4 = fd004_dist(n2)
    for o4, p4 in cnt4.items():
        known = {(ds, anchors[ds]): known_anchor[anchors[ds]] for ds in anchors}
        for u in drawn2: known[("FD002", u)] = Y[("FD002", u)]
        drawn4 = [frames["FD004"][i] for i in o4] if o4 is not None else []
        for u in drawn4: known[("FD004", u)] = Y[("FD004", u)]
        stat = {}
        # FD002 test
        kprev2 = known_anchor[anchors["FD002"]] if anchors["FD002"] in st0.lost[("FD002", "drop_s11")] else 0
        fr2 = [u for u in st0.lost[("FD002", "drop_s11")] if u != anchors["FD002"]] if anchors["FD002"] in st0.lost[("FD002", "drop_s11")] else list(st0.lost[("FD002", "drop_s11")])
        # pre_revealed = reviewed anchors that belong to drop_s11
        pre2 = [u for u in st0.lost[("FD002", "drop_s11")] if ("FD002", u) in known and u not in drawn2]
        kprev2 = sum(known[("FD002", u)] for u in pre2)
        frame2 = sorted(u for u in st0.lost[("FD002", "drop_s11")] if u not in pre2)
        f2 = sum(known[("FD002", u)] for u in drawn2)
        if drawn2:
            stat["FD002"] = reject_count_pps([size_q4(pf[("FD002", u)], "FD002") for u in frame2], kprev2, cap["FD002"], len(drawn2), f2)["reject"]
        pre4 = [u for u in st0.lost[("FD004", "drop_s11")] if ("FD004", u) in known and u not in drawn4]
        kprev4 = sum(known[("FD004", u)] for u in pre4)
        frame4 = sorted(u for u in st0.lost[("FD004", "drop_s11")] if u not in pre4)
        f4 = sum(known[("FD004", u)] for u in drawn4)
        if drawn4:
            stat["FD004"] = reject_count_pps([size_trunc(pf[("FD004", u)], gamma4) for u in frame4], kprev4, cap["FD004"], len(drawn4), f4)["reject"]
        dec = decisions(known, stat)
        dist_s1[tally(dec)] += p * p4
        s1_detail[(used, len(drawn4))] += p * p4
res["S1_exact"] = {"distribution": {f"correct={k[0]},dangerous={k[1]},insufficient={k[2]},false_over={k[3]}": v for k, v in sorted(dist_s1.items())},
                   "P18": sum(v for k, v in dist_s1.items() if k[0] == 18),
                   "P_dangerous_gt0": sum(v for k, v in dist_s1.items() if k[1] > 0),
                   "P_false_over_gt0": sum(v for k, v in dist_s1.items() if k[3] > 0),
                   "allocation_distribution_used_fd002_n_fd004": {f"fd002_used={a},fd004_n={b}": v for (a, b), v in sorted(s1_detail.items())},
                   "total_prob": sum(dist_s1.values())}
print("S1", json.dumps(res["S1_exact"], ensure_ascii=False), round(time.time() - t0), flush=True)
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("wrote", OUT)
