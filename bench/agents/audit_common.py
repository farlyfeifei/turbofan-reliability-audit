#!/usr/bin/env python3
"""Shared helpers for the audit strategies.

Only uses agent_input (public) and values returned by session.reveal().
Never reads labels/, frozen/all_scenario_stats.json, frozen/primary_sensor12_stats.json,
and never reads session internals such as session._revealed.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

Key = Tuple[str, int]
SKey = Tuple[str, str]


def max_count_not_over(N: int, L: float) -> int:
    """Largest integer c such that c / N <= L."""
    c = int(math.floor(L * N + 1e-12))
    while (c + 1) / N <= L:
        c += 1
    while c / N > L:
        c -= 1
    return c


class BoundState:
    def __init__(self, agent_input: dict):
        self.L = float(agent_input["L_rate"])
        self.B = int(agent_input["B_total_reveals"])
        self.N = {ds: int(n) for ds, n in agent_input["N"].items()}
        self.scenarios: List[dict] = list(agent_input["scenarios"])
        self.lost: Dict[SKey, List[int]] = {}
        for sc in self.scenarios:
            self.lost[(sc["dataset"], sc["scenario_id"])] = sorted(int(u) for u in sc["lost_alarm_units"])
        self.known: Dict[Key, int] = {}  # filled ONLY from reveal() return values
        self.order: List[Key] = []
        self.cap = {ds: max_count_not_over(n, self.L) for ds, n in self.N.items()}

    # ---- reveal wrapper: budget-safe, uses the return value only ----
    def review(self, session, ds: str, unit: int) -> bool:
        key = (ds, int(unit))
        if key in self.known:
            return True
        if len(self.order) >= self.B:
            return False
        if getattr(session, "reveals_remaining", 1) <= 0:
            return False
        y = session.reveal(ds, int(unit))
        self.known[key] = int(y)
        self.order.append(key)
        return True

    def counts(self, skey: SKey) -> Tuple[int, int]:
        ds = skey[0]
        k = u = 0
        for unit in self.lost[skey]:
            key = (ds, unit)
            if key in self.known:
                if self.known[key] == 1:
                    k += 1
            else:
                u += 1
        return k, u

    def decision(self, skey: SKey) -> str:
        ds = skey[0]
        k, u = self.counts(skey)
        if k > self.cap[ds]:
            return "超限"
        if k + u <= self.cap[ds]:
            return "未超限"
        return "证据不足"

    def undecided(self) -> List[SKey]:
        return [s for s in self.lost if self.decision(s) == "证据不足"]

    def serves(self, key: Key, skeys: List[SKey]) -> List[SKey]:
        ds, unit = key
        return [s for s in skeys if s[0] == ds and unit in self.lost[s]]

    def unreviewed_candidates(self, skeys: List[SKey]) -> List[Key]:
        out = set()
        for s in skeys:
            for unit in self.lost[s]:
                key = (s[0], unit)
                if key not in self.known:
                    out.add(key)
        return sorted(out)

    def need_neg(self, skey: SKey) -> int:
        """Unknowns that must turn out Y=0 to prove 未超限 (each Y=0 lowers upper by 1)."""
        k, u = self.counts(skey)
        return max(0, k + u - self.cap[skey[0]])

    def need_pos(self, skey: SKey) -> int:
        """Confirmed new FN still needed to prove 超限."""
        k, _ = self.counts(skey)
        return max(0, self.cap[skey[0]] + 1 - k)

    def closeness(self, skey: SKey) -> int:
        """Fewest favourable reveals that could settle this scenario."""
        return min(self.need_neg(skey), self.need_pos(skey))

    def build_output(self, name: str, method: str, notes: List[str], extra: dict | None = None) -> dict:
        outs = []
        for sc in self.scenarios:
            skey = (sc["dataset"], sc["scenario_id"])
            ds = skey[0]
            k, u = self.counts(skey)
            reviewed = [unit for unit in self.lost[skey] if (ds, unit) in self.known]
            outs.append({
                "dataset": ds,
                "scenario_id": skey[1],
                "decision": self.decision(skey),
                "review_units": reviewed,
                "diagnostics": {
                    "n_lost": len(self.lost[skey]),
                    "confirmed_new_FN": k,
                    "unrevealed_lost": u,
                    "R_lower": k / self.N[ds],
                    "R_upper": (k + u) / self.N[ds],
                },
            })
        res = {
            "agent_name": name,
            "method": method,
            "scenarios": outs,
            "review_units_global": [{"dataset": ds, "unit": u} for ds, u in self.order],
            "notes": notes,
        }
        if extra:
            res.update(extra)
        return res
