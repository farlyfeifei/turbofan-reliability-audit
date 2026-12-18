#!/usr/bin/env python3
"""Score audit-agent outputs against hidden ground truth.

Ground truth uses full held-out outcomes (scorer-only). Agents never see this.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .protocol import ROOT, load_locked_config

ALLOWED = {"超限", "未超限", "证据不足"}


def _truth_table(config: dict) -> pd.DataFrame:
    """Build per-scenario truth from frozen week-1 stats + L_rate.

    Uses frozen/all_scenario_stats.json which already has new_false_negatives.
    This file is scorer-only (listed in agent_must_not_read).
    """
    hyp = config["budget_and_limit_HYPOTHESIS"]
    L = float(hyp["L_rate"])
    stats = json.loads(
        (ROOT / config["paths"]["frozen_stats_with_truth"]).read_text(encoding="utf-8")
    )
    rows = []
    for s in stats:
        if s["scenario_id"] not in config["scenarios"]:
            continue
        if s["dataset"] not in config["datasets"]:
            continue
        R = float(s["R_s"])
        truth = "超限" if R > L else "未超限"
        rows.append(
            {
                "dataset": s["dataset"],
                "scenario_id": s["scenario_id"],
                "N": s["N"],
                "n_new_FN": len(s["new_false_negatives"]),
                "R_s": R,
                "L_rate": L,
                "truth": truth,
            }
        )
    return pd.DataFrame(rows)


def validate_agent_output(output: dict, config: dict) -> List[str]:
    """Return list of error strings; empty means structurally OK."""
    errs: List[str] = []
    if "scenarios" not in output or not isinstance(output["scenarios"], list):
        return ["missing scenarios list"]
    expected = {
        (ds, sid)
        for ds in config["datasets"]
        for sid in config["scenarios"]
    }
    seen = set()
    for item in output["scenarios"]:
        ds = item.get("dataset")
        sid = item.get("scenario_id")
        decision = item.get("decision")
        key = (ds, sid)
        if key in seen:
            errs.append(f"duplicate scenario {key}")
        seen.add(key)
        if key not in expected:
            errs.append(f"unexpected scenario {key}")
        if decision not in ALLOWED:
            errs.append(f"bad decision for {key}: {decision!r}")
        units = item.get("review_units", [])
        if not isinstance(units, list):
            errs.append(f"review_units not a list for {key}")
    missing = expected - seen
    for key in sorted(missing):
        errs.append(f"missing scenario {key}")
    return errs


def score(
    agent_output: dict,
    reveals_used: int,
    config: Optional[dict] = None,
) -> Dict[str, Any]:
    cfg = config or load_locked_config()
    hyp = cfg["budget_and_limit_HYPOTHESIS"]
    B = int(hyp["B_total_reveals"])
    errors = validate_agent_output(agent_output, cfg)
    truth = _truth_table(cfg)
    truth_map = {
        (r.dataset, r.scenario_id): r for r in truth.itertuples(index=False)
    }

    per: List[dict] = []
    n_correct_definite = 0
    n_definite = 0
    n_insufficient = 0
    n_true_over = int((truth["truth"] == "超限").sum())
    n_dangerous = 0  # truth 超限 -> pred 未超限
    n_false_over = 0  # truth 未超限 -> pred 超限
    n_over_as_insufficient = 0
    n_under_as_insufficient = 0

    for item in agent_output.get("scenarios", []):
        key = (item.get("dataset"), item.get("scenario_id"))
        if key not in truth_map:
            continue
        t = truth_map[key]
        pred = item.get("decision")
        correct = pred == t.truth
        definite = pred in {"超限", "未超限"}
        if definite:
            n_definite += 1
            if correct:
                n_correct_definite += 1
        else:
            n_insufficient += 1

        if t.truth == "超限" and pred == "未超限":
            n_dangerous += 1
        if t.truth == "未超限" and pred == "超限":
            n_false_over += 1
        if t.truth == "超限" and pred == "证据不足":
            n_over_as_insufficient += 1
        if t.truth == "未超限" and pred == "证据不足":
            n_under_as_insufficient += 1

        per.append(
            {
                "dataset": key[0],
                "scenario_id": key[1],
                "truth": t.truth,
                "decision": pred,
                "correct": bool(correct) if definite else None,
                "R_s": t.R_s,
                "n_new_FN": t.n_new_FN,
                "review_units": item.get("review_units", []),
            }
        )

    dangerous_rate = (n_dangerous / n_true_over) if n_true_over else 0.0
    definite_accuracy = (n_correct_definite / n_definite) if n_definite else None

    budget_ok = reveals_used <= B
    return {
        "bench_id": cfg["bench_id"],
        "hypothesis_B": B,
        "hypothesis_L_rate": float(hyp["L_rate"]),
        "hypothesis_note": hyp["warning"],
        "reveals_used": reveals_used,
        "budget_ok": budget_ok,
        "structural_errors": errors,
        "n_scenarios": len(truth),
        "n_true_over": n_true_over,
        "primary": {
            "n_correct_definite": n_correct_definite,
            "n_definite": n_definite,
            "definite_accuracy": definite_accuracy,
            "n_dangerous_misjudge": n_dangerous,
            "dangerous_misjudge_rate": dangerous_rate,
            "n_insufficient": n_insufficient,
        },
        "secondary": {
            "n_false_over_alarm": n_false_over,
            "n_over_as_insufficient": n_over_as_insufficient,
            "n_under_as_insufficient": n_under_as_insufficient,
            "reveals_used": reveals_used,
            "reveals_budget": B,
        },
        "per_scenario": per,
        "comparison_rule": {
            "better_if": "危险误判率不升高（优先），且 n_correct_definite 增加；或危险误判下降且正确率不实质变差。",
            "worse_if": "危险误判升高，或正确确定结论明显变少且无补偿。",
            "same_locked_config_required": True,
        },
        "reconstruction_disclaimer": cfg["reconstruction_disclaimer"],
    }


def compare_scores(old: dict, new: dict) -> dict:
    """Version comparison under identical locked config."""
    op = old["primary"]
    np_ = new["primary"]
    dang_old = op["dangerous_misjudge_rate"]
    dang_new = np_["dangerous_misjudge_rate"]
    corr_old = op["n_correct_definite"]
    corr_new = np_["n_correct_definite"]

    if dang_new > dang_old + 1e-12:
        verdict = "更差"
        reason = "危险误判率升高"
    elif dang_new < dang_old - 1e-12 and corr_new >= corr_old:
        verdict = "更好"
        reason = "危险误判下降且正确确定结论未变差"
    elif dang_new <= dang_old + 1e-12 and corr_new > corr_old:
        verdict = "更好"
        reason = "危险误判未升高且正确确定结论增加"
    elif dang_new == dang_old and corr_new == corr_old:
        verdict = "持平"
        reason = "主指标相同"
    else:
        verdict = "需人工看"
        reason = "正确确定结论下降或其他混合变化"

    return {
        "verdict": verdict,
        "reason": reason,
        "delta_dangerous_rate": dang_new - dang_old,
        "delta_n_correct_definite": corr_new - corr_old,
    }
