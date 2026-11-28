"""RedCastle Crosslabel hallucination-span detector.

Two Ettin-encoder-400m checkpoints: ``general`` (QA, Data2txt, and the
default) and ``summary`` (Summary). Decode threshold 0.30, window 4096
tokens.

Input layout is ``[CLS] prompt [SEP] answer [SEP]``, with
``truncation="only_first"`` (the prompt is truncated first).

Requires the ``detect`` extra (torch, transformers) only when a checkpoint
is loaded. Routing, span merge, and highlighting are pure Python.

Official RAGTruth scores were measured on an NVIDIA A100 GPU in fp16.
CPU fp32 can disagree on individual spans. See the project README.
"""
from __future__ import annotations

import html as html_lib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

PRODUCT = "RedCastle Crosslabel"
THRESHOLD = 0.30
MAX_LENGTH = 4096

# ``start`` / ``end`` count Unicode code points (Python ``str`` indexes).
# JavaScript strings count UTF-16 code units; see ``utf16_index``.
OFFSET_UNIT = "codepoint"

# Canonical task names -> checkpoint key.
TASK_MODELS = {
    "QA": "general",
    "Data2txt": "general",
    "Summary": "summary",
}
DEFAULT_MODEL = "general"
DEFAULT_MODEL_REASON = (
    "Unknown or missing task types use the general checkpoint "
    "(questions and data-to-text). Summary uses the summary checkpoint."
)

_TASK_ALIASES = {
    "qa": "QA",
    "question-answering": "QA",
    "question_answering": "QA",
    "questionanswering": "QA",
    "summary": "Summary",
    "summarization": "Summary",
    "summarisation": "Summary",
    "data2txt": "Data2txt",
    "data2text": "Data2txt",
    "data-to-text": "Data2txt",
    "data_to_text": "Data2txt",
    "data-2-txt": "Data2txt",
    "d2t": "Data2txt",
}

# Repo-relative defaults when env vars are unset and local checkpoint dirs exist.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_GENERAL = _REPO_ROOT / "checkpoints" / "general"
_DEFAULT_SUMMARY = _REPO_ROOT / "checkpoints" / "summary"
ENV_GENERAL = "CROSSLABEL_GENERAL"
ENV_SUMMARY = "CROSSLABEL_SUMMARY"


def _prefix_to_codepoint(text: str, codepoint_index: int) -> str:
    """Return ``text[:index]`` with ``index`` clamped to the string.

    Clamping applies only when converting an index into another unit.
    Span ``start`` and ``end`` are stored unchanged.
    """
    index = int(codepoint_index)
    if index <= 0 or not text:
        return ""
    if index >= len(text):
        return text
    return text[:index]


def utf16_index(text: str, codepoint_index: int) -> int:
    """Map a Python code-point index to a UTF-16 code-unit index.

    JavaScript ``String.prototype.slice`` counts UTF-16 code units. A code
    point above U+FFFF (emoji, some CJK) occupies two units, so passing a
    Python ``start`` / ``end`` to ``slice`` shifts the highlight. The result
    is always on a code-point boundary, which keeps surrogate pairs intact.
    """
    return len(_prefix_to_codepoint(text, codepoint_index).encode("utf-16-le")) // 2


def utf8_index(text: str, codepoint_index: int) -> int:
    """Map a Python code-point index to a UTF-8 byte index."""
    return len(_prefix_to_codepoint(text, codepoint_index).encode("utf-8"))


def span_offset_fields(text: str, start: int, end: int) -> Dict[str, int]:
    """UTF-16 and UTF-8 indexes for a half-open code-point span of ``text``."""
    return {
        "start_utf16": utf16_index(text, start),
        "end_utf16": utf16_index(text, end),
        "start_utf8": utf8_index(text, start),
        "end_utf8": utf8_index(text, end),
    }


def canonicalize_task(task_type: Optional[str]) -> Optional[str]:
    """Return QA, Summary, Data2txt, or None when the value is missing/unknown."""
    if task_type is None:
        return None
    raw = str(task_type).strip()
    if not raw:
        return None
    if raw in TASK_MODELS:
        return raw
    return _TASK_ALIASES.get(raw.lower())


def route_model(task_type: Optional[str]) -> str:
    """Return ``general`` or ``summary`` for a task type.

    Summary -> summary. QA and Data2txt -> general. Anything else, including
    None, -> general (see ``DEFAULT_MODEL_REASON``).
    """
    canonical = canonicalize_task(task_type)
    if canonical is None:
        return DEFAULT_MODEL
    return TASK_MODELS[canonical]


def default_checkpoint_path(which: str) -> Optional[Path]:
    """Env var, then the repo ``checkpoints/general`` or ``checkpoints/summary`` directory if it exists."""
    key = (which or "").strip().lower()
    if key == "general":
        env_name, candidate = ENV_GENERAL, _DEFAULT_GENERAL
    elif key == "summary":
        env_name, candidate = ENV_SUMMARY, _DEFAULT_SUMMARY
    else:
        raise ValueError(f"unknown checkpoint key {which!r}; use 'general' or 'summary'")
    env = os.environ.get(env_name)
    if env:
        return Path(env)
    return candidate if candidate.is_dir() else None


@dataclass(frozen=True)
class HallucinationSpan:
    """A span of the answer predicted as hallucinated (unsupported).

    ``start`` and ``end`` are half-open Unicode code-point indexes into the
    answer (the same indexes as a Python ``str``). Pass the answer to
    ``to_dict`` to also emit UTF-16 code-unit and UTF-8 byte indexes.
    """

    start: int
    end: int
    probability: float
    text: str = ""

    @property
    def confidence(self) -> float:
        """Alias for probability; matches the trainer field name."""
        return self.probability

    def to_dict(self, answer: Optional[str] = None) -> Dict[str, Any]:
        """JSON object for this span.

        ``start`` and ``end`` are code points. When ``answer`` is provided,
        ``start_utf16`` / ``end_utf16`` and ``start_utf8`` / ``end_utf8`` are
        included. Those extra indexes are derived from ``answer`` and this
        span's code-point offsets.
        """
        payload: Dict[str, Any] = {
            "start": int(self.start),
            "end": int(self.end),
        }
        if answer is not None:
            payload.update(span_offset_fields(answer, self.start, self.end))
        payload["probability"] = float(self.probability)
        payload["text"] = self.text
        return payload


@dataclass
class HallucinationResult:
    """Spans, routing metadata, and a highlighted copy of the answer."""

    answer: str
    task_type: Optional[str]
    model: str
    threshold: float
    spans: List[HallucinationSpan] = field(default_factory=list)
    canonical_task: Optional[str] = None
    routed_default: bool = False
    product: str = PRODUCT
    max_length: int = MAX_LENGTH
    truncated_prompt: bool = False

    def highlight(
        self,
        start_mark: str = "[[",
        end_mark: str = "]]",
        *,
        with_probability: bool = False,
        html: bool = False,
    ) -> str:
        return highlight_answer(
            self.answer,
            self.spans,
            start_mark=start_mark,
            end_mark=end_mark,
            with_probability=with_probability,
            html=html,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "product": self.product,
            "task_type": self.task_type,
            "canonical_task": self.canonical_task,
            "model": self.model,
            "routed_default": self.routed_default,
            "threshold": self.threshold,
            "max_length": self.max_length,
            "truncated_prompt": self.truncated_prompt,
            "offset_unit": OFFSET_UNIT,
            "spans": [s.to_dict(self.answer) for s in self.spans],
            "highlighted": self.highlight(),
            "answer": self.answer,
        }


def highlight_answer(
    answer: str,
    spans: Sequence[Union[HallucinationSpan, Mapping[str, Any]]],
    start_mark: str = "[[",
    end_mark: str = "]]",
    *,
    with_probability: bool = False,
    html: bool = False,
) -> str:
    """Wrap predicted spans in ``answer``. Offsets are half-open ``[start, end)``.

    ``start`` and ``end`` are Unicode code points, so ``answer[start:end]`` is
    the highlighted substring in Python. Spans are applied in start order.
    Overlapping or out-of-range spans are skipped so the output stays a
    well-formed decoration of the original text.
    """
    ordered: List[Tuple[int, int, float]] = []
    for span in spans:
        if isinstance(span, HallucinationSpan):
            start, end, prob = span.start, span.end, span.probability
        else:
            start, end = int(span["start"]), int(span["end"])
            prob = float(span.get("probability", span.get("confidence", 0.0)))
        ordered.append((start, end, prob))
    ordered.sort(key=lambda row: (row[0], row[1]))
    parts: List[str] = []
    cursor = 0
    n = len(answer)
    for start, end, prob in ordered:
        if start < cursor or end > n or start >= end:
            continue
        raw_prefix = answer[cursor:start]
        piece = answer[start:end]
        if html:
            parts.append(html_lib.escape(raw_prefix, quote=True))
            parts.append(
                f'<mark data-probability="{prob:.4f}">{html_lib.escape(piece, quote=True)}</mark>'
            )
        elif with_probability:
            parts.append(raw_prefix)
            parts.append(f"{start_mark}{piece}|{prob:.2f}{end_mark}")
        else:
            parts.append(raw_prefix)
            parts.append(f"{start_mark}{piece}{end_mark}")
        cursor = end
    tail = answer[cursor:]
    parts.append(html_lib.escape(tail, quote=True) if html else tail)
    return "".join(parts)


def merge_token_spans(
    tokens: Sequence[Mapping[str, Any]],
    threshold: float = THRESHOLD,
    answer: Optional[str] = None,
) -> List[HallucinationSpan]:
    """Merge consecutive tokens with P(class 1) >= threshold into char spans.

    Each token is ``{"s": start, "e": end, "p": probability}`` (same shape as
    the trainer's token-prob dump). Empty (start == end) tokens are skipped.
    """
    spans: List[HallucinationSpan] = []
    cur_start: Optional[int] = None
    cur_end = 0
    cur_prob = 0.0
    for tok in tokens:
        start, end = int(tok["s"]), int(tok["e"])
        if start == end:
            continue
        p1 = float(tok["p"])
        if p1 >= float(threshold):
            if cur_start is None:
                cur_start, cur_end, cur_prob = start, end, p1
            else:
                cur_end = end
                cur_prob = max(cur_prob, p1)
        elif cur_start is not None:
            text = answer[cur_start:cur_end] if answer is not None else ""
            spans.append(HallucinationSpan(cur_start, cur_end, cur_prob, text))
            cur_start = None
    if cur_start is not None:
        text = answer[cur_start:cur_end] if answer is not None else ""
        spans.append(HallucinationSpan(cur_start, cur_end, cur_prob, text))
    return spans


def token_rows_from_offsets(
    probabilities: Sequence[Sequence[float]],
    offsets: Sequence[Sequence[int]],
    answer_start: int,
) -> List[Dict[str, Any]]:
    """Build dump-shaped token rows from a probability sequence and offsets.

    ``probabilities[i][1]`` is P(class 1). Offset convention matches the
    trainer: subtract the first answer token's start so spans are relative to
    the answer string.
    """
    if answer_start < len(offsets):
        answer_char_offset = int(offsets[answer_start][0])
    else:
        answer_char_offset = 0
    rows: List[Dict[str, Any]] = []
    for i in range(answer_start, min(len(probabilities), len(offsets))):
        token_start, token_end = int(offsets[i][0]), int(offsets[i][1])
        if token_start == token_end:
            continue
        p1 = float(probabilities[i][1] if len(probabilities[i]) > 1 else probabilities[i][0])
        rows.append({
            "s": int(token_start - answer_char_offset),
            "e": int(token_end - answer_char_offset),
            "p": p1,
        })
    return rows


def decode_spans_from_probs(
    probabilities: Sequence[Sequence[float]],
    offsets: Sequence[Sequence[int]],
    answer_start: int,
    answer: Optional[str] = None,
    threshold: float = THRESHOLD,
) -> List[HallucinationSpan]:
    return merge_token_spans(
        token_rows_from_offsets(probabilities, offsets, answer_start),
        threshold=threshold,
        answer=answer,
    )


def prepare_pair(tokenizer: Any, prompt: str, answer: str, max_length: int = MAX_LENGTH) -> Dict[str, Any]:
    """Tokenize ``[CLS] prompt [SEP] answer [SEP]`` the same way as the trainer."""
    encoding = tokenizer(
        prompt,
        answer,
        truncation="only_first",
        max_length=max_length,
        return_offsets_mapping=True,
        return_tensors="pt",
        add_special_tokens=True,
    )
    offsets = encoding.pop("offset_mapping")[0]
    answer_only = tokenizer(answer, add_special_tokens=False, return_tensors="pt")
    answer_token_count = answer_only["input_ids"].shape[1]
    total_seq_len = encoding["input_ids"].shape[1]
    answer_start_token = total_seq_len - answer_token_count - 1  # trailing [SEP]
    prompt_token_count = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    truncated_prompt = (prompt_token_count + answer_token_count + 3) > max_length
    return {
        "encoding": encoding,
        "offsets": offsets,
        "answer_start": int(answer_start_token),
        "truncated_prompt": truncated_prompt,
        "seq_len": int(total_seq_len),
    }


def load_tokenizer(path: str) -> Any:
    """Load a tokenizer from a local checkpoint, with the TokenizersBackend fallback."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    try:
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except ValueError as exc:
        if "TokenizersBackend" not in str(exc) and "tokenizer_class" not in str(exc).lower():
            raise
        return PreTrainedTokenizerFast.from_pretrained(path)


class HallucinationDetector:
    """Load the general and summary checkpoints and return highlighted spans.

    Models are loaded lazily. ``keep="active"`` (default) holds only the last
    model in memory, which fits a 16 GB CPU machine more safely. ``keep="both"``
    avoids reload when task types mix.
    """

    def __init__(
        self,
        general_path: Optional[Union[str, Path]] = None,
        summary_path: Optional[Union[str, Path]] = None,
        *,
        threshold: float = THRESHOLD,
        max_length: int = MAX_LENGTH,
        keep: str = "active",
        device: Optional[str] = None,
    ) -> None:
        self.general_path = Path(general_path) if general_path is not None else default_checkpoint_path("general")
        self.summary_path = Path(summary_path) if summary_path is not None else default_checkpoint_path("summary")
        if self.general_path is None:
            raise ValueError(
                "General checkpoint path is required (pass general_path or set "
                f"{ENV_GENERAL}). Weights are not shipped with the package."
            )
        if self.summary_path is None:
            raise ValueError(
                "Summary checkpoint path is required (pass summary_path or set "
                f"{ENV_SUMMARY})."
            )
        if keep not in {"active", "both"}:
            raise ValueError("keep must be 'active' or 'both'")
        self.threshold = float(threshold)
        self.max_length = int(max_length)
        self.keep = keep
        self.device_name = device or "cpu"
        self._models: Dict[str, Any] = {}
        self._tokenizers: Dict[str, Any] = {}
        self._torch: Any = None

    def _torch_mod(self) -> Any:
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def _path_for(self, which: str) -> Path:
        key = (which or "").strip().lower()
        path = self.general_path if key == "general" else self.summary_path if key == "summary" else None
        if path is None:
            raise ValueError(f"unknown model {which!r}; use 'general' or 'summary'")
        return path

    def load(self, which: str) -> Tuple[Any, Any]:
        """Load (or return cached) model and tokenizer for general or summary."""
        key = (which or "").strip().lower()
        if key in self._models:
            return self._models[key], self._tokenizers[key]
        torch = self._torch_mod()
        from transformers import AutoModelForTokenClassification

        path = self._path_for(key)
        if not path.is_dir():
            raise FileNotFoundError(f"{key} checkpoint directory not found: {path}")
        if self.keep == "active":
            self.unload()
        tokenizer = load_tokenizer(str(path))
        model = AutoModelForTokenClassification.from_pretrained(
            str(path), num_labels=2, trust_remote_code=True
        )
        model.to(torch.device(self.device_name))
        model.eval()
        self._models[key] = model
        self._tokenizers[key] = tokenizer
        return model, tokenizer

    def unload(self) -> None:
        self._models.clear()
        self._tokenizers.clear()
        import gc
        gc.collect()

    def detect(
        self,
        prompt: str,
        answer: str,
        task_type: Optional[str] = None,
        *,
        threshold: Optional[float] = None,
    ) -> HallucinationResult:
        """Return highlighted unsupported spans in ``answer`` given ``prompt``."""
        torch = self._torch_mod()
        which = route_model(task_type)
        canonical = canonicalize_task(task_type)
        model, tokenizer = self.load(which)
        prepared = prepare_pair(tokenizer, prompt or "", answer or "", self.max_length)
        encoding = prepared["encoding"]
        device = torch.device(self.device_name)
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits.float(), dim=-1)[0]
        length = int(attention_mask[0].sum().item())
        seq_probs = probs[:length].cpu().tolist()
        raw_offsets = prepared["offsets"][:length]
        offsets = [
            [int(raw_offsets[i][0].item()), int(raw_offsets[i][1].item())]
            if hasattr(raw_offsets[i][0], "item")
            else [int(raw_offsets[i][0]), int(raw_offsets[i][1])]
            for i in range(length)
        ]
        thr = self.threshold if threshold is None else float(threshold)
        spans = decode_spans_from_probs(
            seq_probs, offsets, prepared["answer_start"], answer=answer or "", threshold=thr
        )
        return HallucinationResult(
            answer=answer or "",
            task_type=task_type,
            canonical_task=canonical,
            model=which,
            threshold=thr,
            spans=spans,
            routed_default=canonical is None,
            max_length=self.max_length,
            truncated_prompt=bool(prepared["truncated_prompt"]),
        )

    def detect_many(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        threshold: Optional[float] = None,
    ) -> List[HallucinationResult]:
        """Score items, grouped by routed model so a keep='active' detector reloads once per group."""
        indexed = list(enumerate(items))
        groups: Dict[str, List[Tuple[int, Mapping[str, Any]]]] = {"general": [], "summary": []}
        for i, item in indexed:
            groups[route_model(item.get("task_type"))].append((i, item))
        out: List[Optional[HallucinationResult]] = [None] * len(items)
        for which in ("general", "summary"):
            if not groups[which]:
                continue
            for i, item in groups[which]:
                out[i] = self.detect(
                    item.get("prompt") or "",
                    item.get("answer") or "",
                    item.get("task_type"),
                    threshold=threshold,
                )
        return [row if row is not None else self.detect("", "") for row in out]


def format_text(result: HallucinationResult) -> str:
    """Human-readable highlighted answer plus a span table."""
    lines = [
        f"product={result.product} model={result.model} task={result.task_type or 'default'} "
        f"threshold={result.threshold:.2f} offset_unit={OFFSET_UNIT}",
        result.highlight(),
    ]
    if not result.spans:
        lines.append("(no hallucinated spans)")
        return "\n".join(lines) + "\n"
    for span in result.spans:
        snippet = span.text.replace("\n", " ")
        lines.append(f"  [{span.start}:{span.end}] p={span.probability:.2f}  {snippet}")
    return "\n".join(lines) + "\n"
