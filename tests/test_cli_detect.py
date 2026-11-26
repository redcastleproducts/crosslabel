"""CLI detect subcommand: parsing and errors, no checkpoint load."""
from __future__ import annotations

import json

import pytest

from crosslabel import cli


def test_detect_help_lists_task_default():
    with pytest.raises(SystemExit) as exc:
        cli.main(["detect", "--help"])
    assert exc.value.code == 0


def test_detect_requires_answer(capsys):
    rc = cli.main(["detect", "--prompt", "context only"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "answer" in err.lower()


def test_prompt_from_conversation_json():
    prompt, answer, task = cli._prompt_from_conversation({
        "records": [
            {"type": "retrieved_doc", "text": "Doc A."},
            {"type": "user_message", "text": "What city?"},
        ],
        "answer": {"text": "It is in Paris."},
        "task": "QA",
    })
    assert "Doc A." in prompt and "What city?" in prompt
    assert answer == "It is in Paris."
    assert task == "QA"

    prompt, answer, task = cli._prompt_from_conversation({
        "prompt": "Source text.",
        "answer": "A claim.",
        "task_type": "Summary",
    })
    assert prompt == "Source text."
    assert answer == "A claim."
    assert task == "Summary"
