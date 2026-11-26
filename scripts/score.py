#!/usr/bin/env python3
"""Score RedCastle Crosslabel on a local JSON list of samples.

Download any benchmark data yourself (for RAGTruth, use the official
repository). This script never writes prompt or answer text. Official published
scores were measured on an NVIDIA A100 in fp16; a CPU fp32 pass can disagree
on individual spans.

Input: a JSON list of objects with prompt, answer, task_type, optional labels
([{start, end}, ...]), and optional metadata ({id, source_id}).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from metrics import score_predictions  # noqa: E402
from crosslabel import HallucinationDetector  # noqa: E402


def compact_spans(spans: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for span in spans or []:
        item = {"start": int(span["start"]), "end": int(span["end"])}
        if "probability" in span:
            item["confidence"] = float(span["probability"])
        elif "confidence" in span:
            item["confidence"] = float(span["confidence"])
        out.append(item)
    return out


def load_samples(path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise SystemExit(f"{path} is not a JSON list of samples")
    return raw


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="JSON list of samples (provided by you; not shipped)")
    p.add_argument("--general", type=Path, default=None)
    p.add_argument("--summary", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True, help="output directory (metrics.json + pred.jsonl, no texts)")
    p.add_argument("--threshold", type=float, default=0.30)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--keep", choices=["active", "both"], default="active")
    p.add_argument("--max-items", type=int, default=None)
    args = p.parse_args(argv)

    samples = load_samples(args.data)
    if args.max_items is not None:
        samples = samples[: max(0, args.max_items)]

    detector = HallucinationDetector(
        general_path=args.general,
        summary_path=args.summary,
        threshold=args.threshold,
        max_length=args.max_length,
        keep=args.keep,
    )
    results = detector.detect_many(samples, threshold=args.threshold)
    rows: List[Dict[str, Any]] = []
    for sample, result in zip(samples, results):
        meta = sample.get("metadata") or {}
        rows.append({
            "id": meta.get("id"),
            "source_id": meta.get("source_id"),
            "task_type": sample.get("task_type"),
            "model": result.model,
            "gold_spans": compact_spans(sample.get("labels") or []),
            "pred_spans": compact_spans([s.to_dict() for s in result.spans]),
        })
    metrics = score_predictions(rows)
    ex = metrics["overall"]["example_level"]["hallucinated"]
    ch = metrics["overall"]["char_level"]
    summary = {
        "system": "RedCastle Crosslabel",
        "n": len(rows),
        "threshold": args.threshold,
        "max_length": args.max_length,
        "routing": {"QA": "general", "Data2txt": "general", "Summary": "summary", "default": "general"},
        "metrics": metrics,
        "note": "Official published scores were measured on NVIDIA A100 GPU fp16. CPU fp32 can disagree on individual spans.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.out / "pred.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"scored {len(rows)} items  example-F1={ex['f1']:.4f}  "
        f"char-F1={ch['f1']:.4f}  wrote {args.out / 'metrics.json'} (no texts)"
    )
    for task, bundle in (metrics.get("by_task") or {}).items():
        t_ex = bundle["example_level"]["hallucinated"]
        t_ch = bundle["char_level"]
        print(f"  {task}: n={bundle['n']} exF1={t_ex['f1']:.4f} char={t_ch['f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
