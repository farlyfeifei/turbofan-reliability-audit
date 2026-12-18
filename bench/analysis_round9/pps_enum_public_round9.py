"""Round-9 PUBLIC-ONLY enumeration helper for sequential probability-proportional-to-size (PPS) sampling
without replacement. Size measure = public prob_full. Reads only public/ files. No outcomes."""
import itertools, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
import csv, json
scen = json.loads((ROOT / "public/scenarios_public.json").read_text())
pf = {(r["dataset"], int(r["unit"])): float(r["prob_full"]) for r in csv.DictReader(open(ROOT / "public/alarm_diff_table.csv"))}
lost = {(s["dataset"], s["scenario_id"]): sorted(s["lost_alarm_units"]) for s in scen}
ANCH = {"FD002": 62, "FD004": 67}


def frame_after_anchor(ds):
    return [u for u in lost[(ds, "drop_s11")] if u != ANCH[ds]]


def seq_pps_samples(weights, n):
    """All ordered samples of n distinct indices drawn sequentially with P(i) proportional to remaining weight.
    Returns (list of frozensets, probs)."""
    M = len(weights)
    w = np.asarray(weights, float)
    out = {}
    for perm in itertools.permutations(range(M), n):
        p = 1.0
        rem = w.sum()
        used = 0.0
        for i in perm:
            p *= w[i] / (rem - used)
            used += w[i]
        key = frozenset(perm)
        out[key] = out.get(key, 0.0) + p
    keys = list(out)
    return keys, np.array([out[k] for k in keys])
