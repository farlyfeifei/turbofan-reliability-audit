#!/usr/bin/env python3
"""Debug (new file): per-anchor-pattern planning probabilities for V1 anchors, to compare with round-13 planning values
(conditional on both anchors 0: Q5 FD002 0.888488, FD004 0.801681)."""
import sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor_design_public_round15_fast_v2 as A

# monkeypatch: record per pattern by wrapping accumulation is hard; instead recompute with pattern filter
orig = A.evaluate
import numpy as np

for kind in ["Q5", "Q4"]:
    r = orig({"FD002": 62, "FD004": 67}, kind)
    for ds in ["FD002", "FD004"]:
        print(kind, ds, "P_s11", r[ds]["P_s11"], "P_all", r[ds]["P_all"])
