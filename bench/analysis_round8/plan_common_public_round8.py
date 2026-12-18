"""Round-8 PUBLIC-ONLY planning helpers (imported by design scripts). Reads only public/ files."""
import csv, itertools, json
from functools import lru_cache
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05
B = 10
scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
pf = {}
for r in csv.DictReader(open(ROOT / "public/alarm_diff_table.csv")):
    pf[(r["dataset"], int(r["unit"]))] = float(r["prob_full"])
lost = {(s["dataset"], s["scenario_id"]): sorted(s["lost_alarm_units"]) for s in scen}
N = {s["dataset"]: s["N"] for s in scen}
ALL_S = sorted(lost)


def max_count_not_over(n, L=0.02):
    c = int(L * n + 1e-12)
    while (c + 1) / n <= L:
        c += 1
    while c / n > L:
        c -= 1
    return c


cap = {ds: max_count_not_over(n) for ds, n in N.items()}
ANCH = {"FD002": 62, "FD004": 67}


@lru_cache(None)
def hg(M, K, n):
    return tuple(comb(K, x) * comb(M - K, n - x) / comb(M, n) if 0 <= x <= K and 0 <= n - x <= M - K else 0.0
                 for x in range(n + 1))


def tail_ge(M, K, n, f):
    if K < 0:
        return 0.0
    return sum(hg(M, K, n)[x] for x in range(f, n + 1))


def wy(ds, u, y):
    p = pf[(ds, u)]
    return p if y == 1 else 1 - p


def cons(ds, sid, known):
    L = lost[(ds, sid)]
    k = sum(known[(ds, u)] for u in L if (ds, u) in known)
    un = sum(1 for u in L if (ds, u) not in known)
    if k > cap[ds]:
        return "超限"
    if k + un <= cap[ds]:
        return "未超限"
    return "证据不足"


def zero_review_correct_count_public():
    """Scenarios decidable without review: only 'not over' can be proved with zero reviews."""
    return [s for s in ALL_S if len(lost[s]) <= cap[s[0]]]
