"""Span offset units: code points, UTF-16 code units, and UTF-8 bytes.

Synthetic text only. The UTF-16 check simulates JavaScript indexing with
``text.encode("utf-16-le")`` (2 bytes per code unit) and, when node is
installed, with ``String.prototype.slice``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from crosslabel import OFFSET_UNIT, __version__
from crosslabel.hallucination import (
    HallucinationResult,
    HallucinationSpan,
    format_text,
    merge_token_spans,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import metrics  # noqa: E402
import score as score_script  # noqa: E402


def utf16_slice(text: str, start: int, end: int) -> str:
    """Slice ``text`` the way JavaScript does, in UTF-16 code units."""
    raw = text.encode("utf-16-le")
    return raw[start * 2 : end * 2].decode("utf-16-le")


def utf8_slice(text: str, start: int, end: int) -> str:
    raw = text.encode("utf-8")
    return raw[start:end].decode("utf-8")


# (answer, start, end, text, start_utf16, end_utf16, start_utf8, end_utf8)
# Numbers are literals so the test is not only a round-trip of the helper.
CASES = [
    ("😀 Berlim", 2, 8, "Berlim", 3, 9, 5, 11),  # emoji before the span
    ("see 😀 now", 4, 5, "😀", 4, 6, 4, 8),  # emoji inside the span
    ("Berlim 😀", 0, 6, "Berlim", 0, 6, 0, 6),  # emoji after the span
    ("cafe\u0301 Berlim", 6, 12, "Berlim", 6, 12, 7, 13),  # combining acute before
    ("cafe\u0301", 0, 5, "cafe\u0301", 0, 5, 0, 6),  # combining character inside
    ("東京 Berlim", 3, 9, "Berlim", 3, 9, 7, 13),  # CJK before (UTF-8 differs)
    ("東京", 0, 2, "東京", 0, 2, 0, 6),  # CJK inside the span
    ("\U0002000B Berlim", 2, 8, "Berlim", 3, 9, 5, 11),  # astral CJK before
    ("\U0002000B", 0, 1, "\U0002000B", 0, 2, 0, 4),  # astral CJK inside
    ("Go 😀!", 3, 4, "😀", 3, 5, 3, 7),
    ("👨‍👩‍👧‍👦", 0, 7, "👨‍👩‍👧‍👦", 0, 11, 0, 25),  # ZWJ family, astral + BMP
]


def _result(answer: str, start: int, end: int, text: str) -> HallucinationResult:
    return HallucinationResult(
        answer=answer,
        task_type="QA",
        model="general",
        threshold=0.30,
        spans=[HallucinationSpan(start, end, 0.91, text)],
    )


@pytest.mark.parametrize(
    ("answer", "start", "end", "text", "start_utf16", "end_utf16", "start_utf8", "end_utf8"),
    CASES,
)
def test_codepoint_and_utf16_slices_return_the_span_text(
    answer, start, end, text, start_utf16, end_utf16, start_utf8, end_utf8
):
    assert answer[start:end] == text
    body = _result(answer, start, end, text).to_dict()
    assert body["offset_unit"] == "codepoint" == OFFSET_UNIT
    span = body["spans"][0]
    assert (span["start"], span["end"]) == (start, end)
    assert span["text"] == text
    assert (span["start_utf16"], span["end_utf16"]) == (start_utf16, end_utf16)
    assert (span["start_utf8"], span["end_utf8"]) == (start_utf8, end_utf8)
    assert answer[span["start"] : span["end"]] == text
    assert utf16_slice(answer, span["start_utf16"], span["end_utf16"]) == text
    assert utf8_slice(answer, span["start_utf8"], span["end_utf8"]) == text


def test_reported_emoji_slice_is_off_by_one_in_utf16():
    """The public report: code-point indexes fed to a UTF-16 slice drop a letter."""
    answer = "😀 Berlim"
    assert answer[2:8] == "Berlim"
    assert utf16_slice(answer, 2, 8) == " Berli"
    span = _result(answer, 2, 8, "Berlim").to_dict()["spans"][0]
    assert utf16_slice(answer, span["start_utf16"], span["end_utf16"]) == "Berlim"
    assert utf16_slice(answer, span["start"], span["end"]) == " Berli"


def test_two_spans_are_measured_from_the_full_answer():
    answer = "😀 AA 😀 BB"
    spans = [
        HallucinationSpan(2, 4, 0.4, "AA"),
        HallucinationSpan(7, 9, 0.6, "BB"),
    ]
    body = HallucinationResult(
        answer=answer, task_type="QA", model="general", threshold=0.30, spans=spans
    ).to_dict()
    assert [(s["start"], s["end"], s["start_utf16"], s["end_utf16"]) for s in body["spans"]] == [
        (2, 4, 3, 5),
        (7, 9, 9, 11),
    ]
    for span in body["spans"]:
        assert answer[span["start"] : span["end"]] == span["text"]
        assert utf16_slice(answer, span["start_utf16"], span["end_utf16"]) == span["text"]


def test_ascii_offsets_match_across_units():
    answer = "The tower is in Berlin."
    start, end = 16, 22
    span = _result(answer, start, end, "Berlin").to_dict()["spans"][0]
    assert span["start"] == span["start_utf16"] == span["start_utf8"] == 16
    assert span["end"] == span["end_utf16"] == span["end_utf8"] == 22


def test_span_to_dict_without_answer_keeps_the_original_keys():
    payload = HallucinationSpan(2, 8, 0.91, "Berlim").to_dict()
    assert list(payload) == ["start", "end", "probability", "text"]
    with_answer = HallucinationSpan(2, 8, 0.91, "Berlim").to_dict("😀 Berlim")
    assert with_answer["start_utf16"] == 3 and with_answer["end_utf16"] == 9


def test_out_of_range_conversion_clamps_and_leaves_start_end():
    payload = HallucinationSpan(-1, 99, 0.2, "").to_dict("ab")
    assert payload["start"] == -1 and payload["end"] == 99
    assert payload["start_utf16"] == payload["start_utf8"] == 0
    assert payload["end_utf16"] == payload["end_utf8"] == 2


def test_empty_result_still_names_the_offset_unit():
    body = HallucinationResult(
        answer="😀 Berlim", task_type=None, model="general", threshold=0.30, spans=[]
    ).to_dict()
    assert body["offset_unit"] == "codepoint"
    assert body["spans"] == []


def test_merge_token_spans_feed_codepoint_indexes():
    answer = "😀 Berlim"
    spans = merge_token_spans([{"s": 2, "e": 8, "p": 0.91}], threshold=0.30, answer=answer)
    body = HallucinationResult(
        answer=answer, task_type="QA", model="general", threshold=0.30, spans=spans
    ).to_dict()
    span = body["spans"][0]
    assert span["text"] == "Berlim"
    assert (span["start"], span["end"]) == (2, 8)
    assert (span["start_utf16"], span["end_utf16"]) == (3, 9)
    assert utf16_slice(answer, span["start_utf16"], span["end_utf16"]) == "Berlim"


def test_format_text_names_the_offset_unit():
    text = format_text(_result("😀 Berlim", 2, 8, "Berlim"))
    assert "offset_unit=codepoint" in text
    assert "[2:8]" in text


def test_package_version_is_patch_bump():
    assert __version__ == "0.1.1"


def test_cli_json_emits_utf16_offsets(capsys, monkeypatch, tmp_path):
    from crosslabel import cli

    answer = "😀 Berlim"

    class FakeDetector:
        def __init__(self, general_path=None, summary_path=None, **kwargs):
            del general_path, summary_path, kwargs

        def detect(self, prompt, answer, task_type=None, threshold=None):
            del prompt, threshold
            return HallucinationResult(
                answer=answer,
                task_type=task_type,
                model="general",
                threshold=0.30,
                spans=[HallucinationSpan(2, 8, 0.91, "Berlim")],
            )

    monkeypatch.setattr("crosslabel.hallucination.HallucinationDetector", FakeDetector)
    path = tmp_path / "emoji.json"
    path.write_text(
        json.dumps({"prompt": "notes", "answer": answer, "task_type": "QA"}),
        encoding="utf-8",
    )
    assert cli.main(["detect", str(path), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["offset_unit"] == "codepoint"
    assert payload["answer"] == answer
    span = payload["spans"][0]
    assert (span["start"], span["end"], span["text"]) == (2, 8, "Berlim")
    assert (span["start_utf16"], span["end_utf16"]) == (3, 9)
    assert (span["start_utf8"], span["end_utf8"]) == (5, 11)
    assert utf16_slice(payload["answer"], span["start_utf16"], span["end_utf16"]) == "Berlim"


def test_score_rows_add_units_without_writing_the_answer():
    answer = "😀 Berlim"
    result = _result(answer, 2, 8, "Berlim")
    row = score_script.prediction_row(
        {
            "prompt": "source notes",
            "answer": answer,
            "task_type": "QA",
            "labels": [{"start": 2, "end": 8}],
            "metadata": {"id": "ex", "source_id": "src"},
        },
        result,
    )
    assert row["offset_unit"] == "codepoint"
    assert "answer" not in row and "prompt" not in row
    blob = json.dumps(row, ensure_ascii=False)
    assert "Berlim" not in blob and "😀" not in blob and "source notes" not in blob
    assert row["pred_spans"][0]["start"] == 2
    assert row["pred_spans"][0]["start_utf16"] == 3
    assert row["pred_spans"][0]["end_utf16"] == 9
    assert row["gold_spans"][0]["start_utf8"] == 5
    assert "confidence" in row["pred_spans"][0]

    scored = metrics.char_level_metrics([[{"start": 0, "end": 1}]], [[{"start": 0, "end": 1, "end_utf16": 2}]])
    assert scored["predicted"] == 1
    assert scored["gold"] == 1


def test_node_slice_matches_utf16_fields():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    cases = []
    for answer, start, end, text, start_utf16, end_utf16, _u8s, _u8e in CASES:
        cases.append(
            {
                "answer": answer,
                "text": text,
                "start": start,
                "end": end,
                "start_utf16": start_utf16,
                "end_utf16": end_utf16,
            }
        )
    script = r"""
const fs = require("fs");
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
const bug = "😀 Berlim".slice(2, 8);
if (bug !== " Berli") {
  console.error(JSON.stringify({bug}));
  process.exit(1);
}
for (const item of cases) {
  const flagged = item.answer.slice(item.start_utf16, item.end_utf16);
  if (flagged !== item.text) {
    console.error(JSON.stringify({item, flagged}));
    process.exit(1);
  }
}
"""
    proc = subprocess.run(
        [node, "-e", script],
        input=json.dumps(cases, ensure_ascii=False),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
