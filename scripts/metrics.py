"""Example-level and character-span metrics, matching the LettuceDetect protocol.

This reimplements the published arithmetic (example-level hallucinated F1 and
pairwise character-overlap F1) so official RAGTruth numbers can be compared
without depending on LettuceDetect as a library.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

TASKS = ("QA", "Summary", "Data2txt")


def _span_list(spans: Optional[Iterable[Mapping[str, Any]]]) -> List[Mapping[str, Any]]:
    return list(spans or [])


def precision_recall_fscore_binary(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Dict[str, float]]:
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: y_true={len(y_true)} y_pred={len(y_pred)}")
    out: Dict[str, Dict[str, float]] = {}
    names = {0: "supported", 1: "hallucinated"}
    for label in (0, 1):
        tp = fp = fn = 0
        for t, p in zip(y_true, y_pred):
            if p == label and t == label:
                tp += 1
            elif p == label and t != label:
                fp += 1
            elif p != label and t == label:
                fn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        out[names[label]] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return out


def example_level_metrics(gold_spans, pred_spans) -> Dict[str, Dict[str, float]]:
    y_true = [1 if _span_list(g) else 0 for g in gold_spans]
    y_pred = [1 if _span_list(p) else 0 for p in pred_spans]
    return precision_recall_fscore_binary(y_true, y_pred)


def char_level_metrics(gold_spans, pred_spans) -> Dict[str, float]:
    total_overlap = total_predicted = total_gold = 0
    for gold, pred in zip(gold_spans, pred_spans):
        gold_l, pred_l = _span_list(gold), _span_list(pred)
        total_predicted += sum(int(p["end"]) - int(p["start"]) for p in pred_l)
        total_gold += sum(int(g["end"]) - int(g["start"]) for g in gold_l)
        sample_overlap = 0
        for p in pred_l:
            for g in gold_l:
                overlap_start = max(int(p["start"]), int(g["start"]))
                overlap_end = min(int(p["end"]), int(g["end"]))
                if overlap_end > overlap_start:
                    sample_overlap += overlap_end - overlap_start
        total_overlap += sample_overlap
    precision = total_overlap / total_predicted if total_predicted > 0 else 0.0
    recall = total_overlap / total_gold if total_gold > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "overlap": total_overlap,
        "predicted": total_predicted,
        "gold": total_gold,
    }


def score_predictions(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def bundle(items):
        gold = [_span_list(r.get("gold_spans")) for r in items]
        pred = [_span_list(r.get("pred_spans")) for r in items]
        return {
            "n": len(items),
            "example_level": example_level_metrics(gold, pred),
            "char_level": char_level_metrics(gold, pred),
        }

    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[str(r.get("task_type") or "unknown")].append(r)
    order = [t for t in TASKS if t in grouped] + sorted(t for t in grouped if t not in TASKS)
    return {"overall": bundle(rows), "by_task": {t: bundle(grouped[t]) for t in order}}
