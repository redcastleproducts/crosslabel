"""Command-line interface: ``crosslabel detect``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="crosslabel",
        description="Highlight unsupported spans in an answer given its sources.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command")
    det = sub.add_parser("detect", help="highlight unsupported spans in an answer")
    det.add_argument(
        "input",
        nargs="?",
        default=None,
        help="JSON file with prompt, answer, and optional task_type; or - for stdin",
    )
    det.add_argument("--prompt", default=None, help="context / source prompt (overrides JSON)")
    det.add_argument("--answer", default=None, help="answer text to scan (overrides JSON)")
    det.add_argument(
        "--task-type",
        default=None,
        help="QA, Summary, or Data2txt (aliases accepted). Unknown types use the general checkpoint",
    )
    det.add_argument("--general", default=None, help="general checkpoint directory (or set CROSSLABEL_GENERAL)")
    det.add_argument("--summary", default=None, help="summary checkpoint directory (or set CROSSLABEL_SUMMARY)")
    det.add_argument("--threshold", type=float, default=None, help="decode threshold (default 0.30)")
    det.add_argument("-o", "--output", help="write output here instead of stdout")
    det.add_argument("--pretty", action="store_true", help="indent JSON output")
    det.add_argument("--format", choices=["json", "text"], default="text")
    return p


def _prompt_from_conversation(raw: dict) -> tuple:
    """Best-effort (prompt, answer, task_type) from detect JSON."""
    task = raw.get("task_type") or raw.get("task")
    answer_raw = raw.get("answer")
    if isinstance(answer_raw, dict):
        answer = answer_raw.get("text") or ""
    else:
        answer = answer_raw or ""
    if isinstance(raw.get("prompt"), str):
        return raw.get("prompt") or "", answer, task
    records = raw.get("records") or []
    parts = []
    for rec in records:
        if rec.get("type") in {"retrieved_doc", "tool_result", "user_message"}:
            parts.append(rec.get("text") or "")
    return "\n\n".join(parts), answer, task


def run_detect(args) -> int:
    from .hallucination import HallucinationDetector, format_text as format_detect

    prompt = args.prompt
    answer = args.answer
    task_type = args.task_type
    if args.input:
        try:
            raw_text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
        except OSError as e:
            print(f"error: cannot read {args.input}: {e}", file=sys.stderr)
            return 2
        try:
            raw = json.loads(raw_text)
        except json.JSONDecodeError as e:
            print(f"error: invalid JSON: {e}", file=sys.stderr)
            return 2
        if not isinstance(raw, dict):
            print("error: detect JSON must be an object with prompt and answer", file=sys.stderr)
            return 2
        j_prompt, j_answer, j_task = _prompt_from_conversation(raw)
        if prompt is None:
            prompt = j_prompt
        if answer is None:
            answer = j_answer
        if task_type is None:
            task_type = j_task
    if not answer:
        print("error: detect needs an --answer or a JSON file with an answer", file=sys.stderr)
        return 2
    try:
        detector = HallucinationDetector(general_path=args.general, summary_path=args.summary)
        result = detector.detect(prompt or "", answer, task_type, threshold=args.threshold)
    except (ValueError, FileNotFoundError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.format == "text":
        out = format_detect(result)
    else:
        out = json.dumps(result.to_dict(), indent=2 if args.pretty else None, ensure_ascii=False) + "\n"
    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "detect":
        return run_detect(args)
    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
