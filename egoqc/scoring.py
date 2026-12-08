"""Verdict aggregation and dev-set evaluation metrics matching the assignment rubric."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


VERDICT_COSTS: dict[tuple[str, str], int] = {
    ("pass", "pass"): 0,
    ("pass", "review"): 1,
    ("pass", "fail"): 2,
    ("fail", "pass"): 10,
    ("fail", "review"): 1,
    ("fail", "fail"): 0,
    ("review", "pass"): 5,
    ("review", "review"): 1,
    ("review", "fail"): 1,
}

RANK = {"pass": 0, "review": 1, "fail": 2}


def combine_verdicts(*verdicts: str) -> str:
    """Fail beats review, review beats pass."""
    best = "pass"
    for v in verdicts:
        if RANK.get(v, 0) > RANK[best]:
            best = v
    return best


def evaluate_dev_verdicts(preds_df: pd.DataFrame, key_df: pd.DataFrame) -> dict[str, Any]:
    merged = key_df.merge(preds_df, on="clip_id", suffixes=("_true", "_pred"))
    total_cost = 0
    per_clip = []
    for _, r in merged.iterrows():
        t = str(r["verdict_true"])
        p = str(r["verdict_pred"])
        c = VERDICT_COSTS[(t, p)]
        total_cost += c
        per_clip.append({"clip_id": r["clip_id"], "true": t, "pred": p, "cost": c, "defects_true": r["defects_true"], "defects_pred": r["defects_pred"]})

    n_reviews = int((merged["verdict_pred"] == "review").sum())
    # Eval review budget is 20/80 (25%). Scale proportionately for dev (10/40).
    budget = math.ceil(0.25 * len(merged))
    over_budget = max(0, n_reviews - budget)
    over_cost = 4 * over_budget

    return {
        "n_clips": len(merged),
        "verdict_cost": total_cost,
        "n_reviews": n_reviews,
        "budget": budget,
        "over_budget_cost": over_cost,
        "total_cost": total_cost + over_cost,
        "accuracy": round(float((merged["verdict_true"] == merged["verdict_pred"]).mean()), 3),
        "mismatches": [x for x in per_clip if x["cost"] > 0],
    }


def evaluate_dev_labels(flags_df: pd.DataFrame, key_df: pd.DataFrame) -> dict[str, Any]:
    gt = key_df[key_df["label_problem"].fillna("") != ""].copy()
    gt_items = []
    for _, r in gt.iterrows():
        gt_items.append((str(r["clip_id"]), str(r.get("label_segment", "") or ""), str(r["label_problem"])))

    pred_items = []
    for _, r in flags_df.iterrows():
        pred_items.append((str(r["clip_id"]), str(r.get("segment_id", "") or ""), str(r["problem"])))

    matched_gt = set()
    matched_pred = set()
    kind_matches = 0

    for pi, (pc, ps, pp) in enumerate(pred_items):
        for gi, (gc, gs, gp) in enumerate(gt_items):
            if gi in matched_gt:
                continue
            if pc == gc and ps == gs:
                matched_gt.add(gi)
                matched_pred.add(pi)
                if pp == gp:
                    kind_matches += 1
                break

    tp = len(matched_gt)
    fp = len(pred_items) - tp
    fn = len(gt_items) - tp
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    kind_rate = kind_matches / len(gt_items) if gt_items else 1.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": round(f1, 3),
        "kind_acc": round(kind_rate, 3),
    }
