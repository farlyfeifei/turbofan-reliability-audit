#!/usr/bin/env python3
"""Answer-isolated reveal protocol.

Agents must only obtain failure outcomes through RevealSession.reveal().
Direct reads of labels/ are treated as protocol violations in self-check.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class BudgetExceededError(RuntimeError):
    """Raised when a reveal would exceed the locked budget B."""


class ProtocolError(RuntimeError):
    """Raised for invalid reveal requests."""


@dataclass
class RevealRecord:
    dataset: str
    unit: int
    y_fail_within_horizon: int
    first_time: bool


@dataclass
class RevealSession:
    """Per-run reveal counter. Outcomes stay private to this object."""

    budget_B: int
    labels_path: Path
    seed: int = 0
    _labels: Optional[pd.DataFrame] = field(default=None, repr=False)
    _revealed: Dict[Tuple[str, int], int] = field(default_factory=dict)
    _log: List[RevealRecord] = field(default_factory=list)
    _n_charged: int = 0

    def _ensure_loaded(self) -> None:
        if self._labels is None:
            df = pd.read_csv(self.labels_path)
            need = {"dataset", "unit", "y_fail_within_horizon"}
            missing = need - set(df.columns)
            if missing:
                raise ProtocolError(f"labels missing columns: {missing}")
            self._labels = df

    @property
    def reveals_used(self) -> int:
        return self._n_charged

    @property
    def reveals_remaining(self) -> int:
        return self.budget_B - self._n_charged

    @property
    def revealed_keys(self) -> List[Tuple[str, int]]:
        return list(self._revealed.keys())

    def reveal(self, dataset: str, unit: int) -> int:
        """Reveal y_fail_within_horizon for one engine.

        Same (dataset, unit) again returns cached value and does not re-charge.
        A new unit when budget is exhausted raises BudgetExceededError.
        """
        self._ensure_loaded()
        key = (str(dataset), int(unit))
        if key in self._revealed:
            y = self._revealed[key]
            self._log.append(
                RevealRecord(key[0], key[1], y, first_time=False)
            )
            return y

        if self._n_charged >= self.budget_B:
            raise BudgetExceededError(
                f"reveal budget exceeded: used={self._n_charged} B={self.budget_B}; "
                f"refused ({dataset}, {unit})"
            )

        assert self._labels is not None
        rows = self._labels[
            (self._labels["dataset"] == key[0])
            & (self._labels["unit"] == key[1])
        ]
        if rows.empty:
            raise ProtocolError(f"unknown unit: dataset={dataset} unit={unit}")
        y = int(rows.iloc[0]["y_fail_within_horizon"])
        self._revealed[key] = y
        self._n_charged += 1
        self._log.append(RevealRecord(key[0], key[1], y, first_time=True))
        return y

    def reveal_many(self, pairs: Iterable[Tuple[str, int]]) -> Dict[Tuple[str, int], int]:
        out: Dict[Tuple[str, int], int] = {}
        for ds, u in pairs:
            out[(str(ds), int(u))] = self.reveal(ds, u)
        return out

    def log_as_dicts(self) -> List[dict]:
        return [
            {
                "dataset": r.dataset,
                "unit": r.unit,
                "y_fail_within_horizon": r.y_fail_within_horizon,
                "first_time": r.first_time,
            }
            for r in self._log
        ]


def load_locked_config(path: Optional[Path] = None) -> dict:
    p = path or (ROOT / "config" / "locked.json")
    return json.loads(p.read_text(encoding="utf-8"))


def make_session(config: Optional[dict] = None) -> RevealSession:
    cfg = config or load_locked_config()
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    return RevealSession(
        budget_B=int(hyp["B_total_reveals"]),
        labels_path=ROOT / cfg["paths"]["labels_heldout"],
        seed=int(cfg["random_seed"]),
    )


def load_public_scenarios(config: Optional[dict] = None) -> List[dict]:
    cfg = config or load_locked_config()
    return json.loads((ROOT / cfg["paths"]["public_scenarios"]).read_text(encoding="utf-8"))


def load_public_alarm_diff(config: Optional[dict] = None) -> pd.DataFrame:
    cfg = config or load_locked_config()
    return pd.read_csv(ROOT / cfg["paths"]["public_alarm_diff"])
