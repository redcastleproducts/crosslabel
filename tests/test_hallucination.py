"""Unit tests for the Crosslabel span detector. Synthetic text only; no model download."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from crosslabel.hallucination import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_REASON,
    THRESHOLD,
    HallucinationResult,
    HallucinationSpan,
    canonicalize_task,
    decode_spans_from_probs,
    format_text,
    highlight_answer,
    merge_token_spans,
    route_model,
    token_rows_from_offsets,
)


def test_routing_canonical_and_aliases():
    assert route_model("QA") == "general"
    assert route_model("qa") == "general"
    assert route_model("question-answering") == "general"
    assert route_model("Data2txt") == "general"
    assert route_model("data-to-text") == "general"
    assert route_model("Summary") == "summary"
    assert route_model("summarization") == "summary"
    assert canonicalize_task("SUMMARY") is None or canonicalize_task("summary") == "Summary"
    assert canonicalize_task("summary") == "Summary"
    assert canonicalize_task("QA") == "QA"


def test_unknown_and_missing_task_use_general_default():
    assert route_model(None) == DEFAULT_MODEL == "general"
    assert route_model("") == "general"
    assert route_model("chat") == "general"
    assert route_model("translation") == "general"
    assert canonicalize_task("chat") is None
    assert "general" in DEFAULT_MODEL_REASON and "summary" in DEFAULT_MODEL_REASON.lower()


def test_merge_tokens_threshold_and_offsets():
    answer = "The tower is in Berlin today."
    #              01234567890123456789012345678
    tokens = [
        {"s": 0, "e": 3, "p": 0.05},    # The
        {"s": 4, "e": 9, "p": 0.10},    # tower
        {"s": 10, "e": 12, "p": 0.04},  # is
        {"s": 13, "e": 15, "p": 0.08},  # in
        {"s": 16, "e": 22, "p": 0.91},  # Berlin
        {"s": 23, "e": 28, "p": 0.11},  # today
        {"s": 28, "e": 29, "p": 0.02},  # .
    ]
    spans = merge_token_spans(tokens, threshold=0.30, answer=answer)
    assert len(spans) == 1
    assert (spans[0].start, spans[0].end) == (16, 22)
    assert spans[0].text == "Berlin"
    assert answer[spans[0].start:spans[0].end] == "Berlin"
    assert spans[0].probability == pytest.approx(0.91)
    assert spans[0].confidence == pytest.approx(0.91)


def test_merge_adjacent_tokens_and_gap_splits():
    answer = "alpha beta gamma"
    tokens = [
        {"s": 0, "e": 5, "p": 0.8},
        {"s": 6, "e": 10, "p": 0.7},
        {"s": 11, "e": 16, "p": 0.1},
    ]
    spans = merge_token_spans(tokens, threshold=0.30, answer=answer)
    assert len(spans) == 1
    assert spans[0].text == "alpha beta"
    assert spans[0].probability == pytest.approx(0.8)

    tokens2 = [
        {"s": 0, "e": 5, "p": 0.8},
        {"s": 6, "e": 10, "p": 0.1},
        {"s": 11, "e": 16, "p": 0.9},
    ]
    spans2 = merge_token_spans(tokens2, threshold=0.30, answer=answer)
    assert [s.text for s in spans2] == ["alpha", "gamma"]


def test_empty_offset_tokens_skipped_and_below_threshold_is_empty():
    tokens = [
        {"s": 0, "e": 0, "p": 0.99},
        {"s": 0, "e": 4, "p": 0.29},
    ]
    assert merge_token_spans(tokens, threshold=0.30, answer="word") == []


def test_decode_from_probs_subtracts_answer_char_offset():
    # Answer tokens are reported in a concatenated offset space starting at 100.
    # "Paris " is [100, 106], "Berlin" is [106, 112]; relative starts at 0.
    offsets = [
        [0, 0],
        [0, 5],
        [0, 0],
        [100, 106],
        [106, 112],
        [0, 0],
    ]
    probs = [
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
        [0.1, 0.2],
        [0.05, 0.95],
        [0.9, 0.1],
    ]
    answer = "Paris Berlin"
    spans = decode_spans_from_probs(probs, offsets, answer_start=3, answer=answer, threshold=0.30)
    assert len(spans) == 1
    assert (spans[0].start, spans[0].end) == (6, 12)
    assert spans[0].text == "Berlin"
    assert answer[spans[0].start:spans[0].end] == "Berlin"



def test_highlight_wraps_exact_substrings():
    answer = "The tower is in Berlin, not Paris."
    spans = [
        HallucinationSpan(16, 22, 0.91, "Berlin"),
        HallucinationSpan(28, 33, 0.77, "Paris"),
    ]
    assert highlight_answer(answer, spans) == "The tower is in [[Berlin]], not [[Paris]]."
    assert highlight_answer(answer, spans, with_probability=True) == (
        "The tower is in [[Berlin|0.91]], not [[Paris|0.77]]."
    )
    html = highlight_answer(answer, spans, html=True)
    assert '<mark data-probability="0.9100">Berlin</mark>' in html
    assert html.count("<mark") == 2
    result = HallucinationResult(answer=answer, task_type="QA", model="general", threshold=0.30, spans=spans)
    assert result.highlight() == highlight_answer(answer, spans)
    assert result.to_dict()["spans"][0]["text"] == "Berlin"


def test_highlight_html_escapes_special_characters():
    answer = 'A <B> & "C"'
    #         012345678901
    spans = [HallucinationSpan(2, 5, 0.91, "<B>")]
    # Plain-text mode is unchanged and must not escape.
    assert highlight_answer(answer, spans) == 'A [[<B>]] & "C"'
    assert highlight_answer(answer, spans, with_probability=True) == 'A [[<B>|0.91]] & "C"'
    html = highlight_answer(answer, spans, html=True)
    assert html == 'A <mark data-probability="0.9100">&lt;B&gt;</mark> &amp; &quot;C&quot;'
    assert "<B>" not in html
    assert "& " not in html  # raw ampersand must not appear
    result = HallucinationResult(
        answer=answer, task_type="QA", model="general", threshold=0.30, spans=spans
    )
    assert result.highlight(html=True) == html


def test_highlight_skips_overlap_and_out_of_range():
    answer = "abcde"
    spans = [
        HallucinationSpan(-1, 2, 0.9, ""),
        HallucinationSpan(1, 3, 0.8, "bc"),
        HallucinationSpan(2, 4, 0.7, "cd"),  # overlaps previous after cursor moves
        HallucinationSpan(10, 12, 0.9, ""),
        HallucinationSpan(3, 3, 0.9, ""),
    ]
    assert highlight_answer(answer, spans) == "a[[bc]]de"


def test_format_text_lists_offsets():
    answer = "Hello Berlin."
    result = HallucinationResult(
        answer=answer,
        task_type="QA",
        model="general",
        threshold=0.30,
        spans=[HallucinationSpan(6, 12, 0.88, "Berlin")],
    )
    text = format_text(result)
    assert "[[Berlin]]" in text
    assert "[6:12] p=0.88  Berlin" in text
    assert "model=general" in text


def test_token_rows_from_offsets_shape():
    rows = token_rows_from_offsets(
        [[0.2, 0.8], [0.9, 0.1]],
        [[4, 9], [10, 15]],
        answer_start=0,
    )
    assert rows == [{"s": 0, "e": 5, "p": 0.8}, {"s": 6, "e": 11, "p": 0.1}]
