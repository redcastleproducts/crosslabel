# RedCastle Crosslabel

**Phase 1** — a free, open tool that highlights the parts of an answer not supported by the given sources.

You give it a source prompt and an answer. It marks character spans in the answer that look unsupported, with offsets and probabilities, and can wrap them for display. It is not a fact-checker: it only compares the answer to the sources you give it.

This first public release is a token-level hallucination detector built on two mid-size open encoders (Ettin-encoder-400m). The Python package and CLI are named `crosslabel`.

Apache-2.0 for our code and for these checkpoints. See [Checkpoints](#checkpoints) and [NOTICE](NOTICE).

## Official RAGTruth scores

Measured once on the official RAGTruth test set (2,700 answers), on an NVIDIA A100 GPU in fp16, using the same example-level and character-span F1 protocol that LettuceDetect publishes.

| | Example-level hallucinated F1 | Character-span F1 |
|---|---:|---:|
| **RedCastle Crosslabel** | **78.76** | **59.24** |
| LettuceDetect-large (published) | 79.22 | 58.93 |

We do not beat LettuceDetect's headline example-level score. We are 0.46 points under on that measure, and 0.31 points over on character-span F1.

LettuceDetect is the work of Ádám Kovács and Gábor Recski (KR Labs / TU Wien), published in 2025 with open code and models. RAGTruth is the benchmark of Niu et al. / Particle Media. We are grateful to both. We do not redistribute the RAGTruth dataset; see [Reproducing the score](#reproducing-the-score).

## Install and run on CPU

Python 3.9+. A machine with about **16 GB of RAM** is comfortable. Disk for both checkpoints is about **3 GB**. One model in memory is about **2 GB** after the first inference; we saw a peak around **3.5 GB**.

Code is in the public GitHub repo [redcastleproducts/crosslabel](https://github.com/redcastleproducts/crosslabel). Checkpoints are in the public Hugging Face model repo [redcastleproducts/crosslabel](https://huggingface.co/redcastleproducts/crosslabel) (US storage), under `general/` and `summary/`.

```bash
git clone https://github.com/redcastleproducts/crosslabel.git
cd crosslabel
python -m venv .venv
source .venv/bin/activate
pip install -e ".[detect]"
hf download redcastleproducts/crosslabel --local-dir checkpoints
```

If `hf` is not on your PATH, use `huggingface-cli download redcastleproducts/crosslabel --local-dir checkpoints`. File hashes are listed in [MANIFEST.md](MANIFEST.md).

Use a recent `transformers` (4.48 or newer; 5.22 is known to load these checkpoints). Inference runs on CPU by default. A GPU is optional and was used only for the official score.

On this kind of CPU (8 cores), a short answer takes about **0.2 s**, a medium one about **0.6 s**, and a long one (~3,400 tokens, under the 4,096 limit) about **4.5 s**, after a few seconds to load a checkpoint.

```bash
export CROSSLABEL_GENERAL=checkpoints/general
export CROSSLABEL_SUMMARY=checkpoints/summary

crosslabel detect examples/detect-qa.json --task-type QA
```

Or in Python:

```python
from crosslabel import HallucinationDetector

detector = HallucinationDetector(
    general_path="checkpoints/general",
    summary_path="checkpoints/summary",
)
result = detector.detect(prompt, answer, task_type="QA")
print(result.highlight())
for span in result.spans:
    print(span.start, span.end, span.probability, span.text)
```

`span.start` and `span.end` are Unicode code points. `result.to_dict()` also reports UTF-16 indexes for JavaScript. See [Span offsets](#span-offsets).

If `checkpoints/general` and `checkpoints/summary` sit at the repo root, those paths are discovered automatically.

## How to use with ChatGPT, Claude, or any LLM

Crosslabel works with output from any model—ChatGPT, Claude, Gemini, local models, or a RAG pipeline. It never calls an external API; you just hand it the source text you gave the LLM and the answer the LLM returned.

1. **Save the source and the LLM's reply** to a JSON file (keep the combined text under 4,096 tokens):

```json
{
  "prompt": "Paste the source document, article, or notes you gave the LLM here.",
  "answer": "Paste the LLM's response here."
}
```

2. **Run Crosslabel** with the matching task type (`Summary`, `QA`, or `Data2txt`):

```bash
crosslabel detect my-check.json --task-type Summary
```

3. **Review the flagged spans.** Anything wrapped in `[[...]]` is a spot where the answer drifts from or goes beyond the source. Treat flags as a fast review pass—higher probabilities (e.g., `0.70+`) are strong signals, while borderline hits near `0.30` are worth a quick glance.

## Highlighting example (synthetic text, not from RAGTruth)

Sources say the Eiffel Tower is in Paris, was completed in 1889, is 330 metres tall, and was led by Gustave Eiffel. The answer invents a city and a designer:

```
The Eiffel Tower is in Berlin, Germany. It was completed in 1889 and is 330 metres tall.
It was designed by Thomas Edison. Visitors can take elevators to observation decks.
```

RedCastle Crosslabel highlights:

```
[[The Eiffel Tower is in Berlin, Germany. It]] was completed in[[ 1889]] and is[[ 330]] metres tall.
[[ It was designed by Thomas Edison.]] Visitors can take elevators to observation decks.
```

The invented city and designer are marked. The supported sentence about elevators is left alone. The tool is **not token-perfect**: here the Berlin span also covers a few neighboring supported words, and the supported numbers "1889" and "330" were lightly flagged (probabilities a little above the 0.30 cutoff). Spans are half-open code-point offsets into the answer: in Python, `answer[start:end]` is the marked substring, and each span carries a probability. See [Span offsets](#span-offsets).

Try `examples/detect-qa.json`, or `result.highlight(html=True)` for HTML `<mark>` tags.

## Span offsets

`start` and `end` count Unicode code points, the same indexes as a Python `str`. Detect JSON states that with a top-level `"offset_unit": "codepoint"`. Those two fields are unchanged from 0.1.0.

JavaScript strings count UTF-16 code units. A character above U+FFFF, such as an emoji, is one Python index and two JavaScript indexes. Passing `start` / `end` to `String.prototype.slice` then shifts the highlight by one unit for each such character before the span.

For the answer `"😀 Berlim"` and a span on `Berlim`:

```javascript
const answer = "😀 Berlim";
answer.slice(2, 8); // " Berli"  — code-point indexes, one unit short
answer.slice(3, 9); // "Berlim"  — start_utf16 / end_utf16
```

Python `answer[2:8]` is `"Berlim"`. Each span therefore also includes `start_utf16` / `end_utf16` for `String.prototype.slice`, and `start_utf8` / `end_utf8` for UTF-8 byte offsets. All three pairs are half-open.

Detector spans come back in order and do not overlap, so a single walk highlights the answer:

```javascript
// `payload` is the JSON object from `crosslabel detect input.json --format json`
// payload.offset_unit === "codepoint"
const answer = payload.answer;
let cursor = 0;
let highlighted = "";
for (const span of payload.spans) {
  highlighted += answer.slice(cursor, span.start_utf16);
  highlighted += "[[" + answer.slice(span.start_utf16, span.end_utf16) + "]]";
  cursor = span.end_utf16;
}
highlighted += answer.slice(cursor);
```

Illustrative JSON for that emoji case (the probability is an example, not a model score):

```json
{
  "offset_unit": "codepoint",
  "answer": "😀 Berlim",
  "spans": [
    {
      "start": 2,
      "end": 8,
      "start_utf16": 3,
      "end_utf16": 9,
      "start_utf8": 5,
      "end_utf8": 11,
      "probability": 0.91,
      "text": "Berlim"
    }
  ]
}
```

## How to choose a checkpoint

| Task type | Checkpoint |
|---|---|
| `QA` (and aliases such as `question-answering`) | `general` |
| `Data2txt` (and aliases such as `data-to-text`) | `general` |
| `Summary` (and aliases such as `summarization`) | `summary` |
| Missing or unknown | `general` |

The decode threshold is **0.30**. The maximum length is **4,096** tokens. By default only one checkpoint is held in memory and the other is loaded when the task type changes (`keep="active"`). Pass `keep="both"` if you prefer to hold both.

## Limits

- **Not token-perfect.** Highlighted spans can include a little neighboring supported text, and a supported number or short phrase near a hallucination can be flagged.
- **Not a fact-checker.** A wrong source will support a wrong answer. A true statement that is not in the sources can be flagged.
- **Checks close textual grounding, not math or multi-step inference.** A valid conclusion that combines facts (for example, turning *"24 hours each way"* into *"roughly two days round-trip"*) can be flagged if that wording is not in the source.
- **Cutoff and length tradeoffs.** The default `0.30` threshold prioritizes catching unsupported claims and can occasionally flag a stray word just above `0.30`; raise `threshold` (e.g., `0.40–0.50`) if you prefer fewer borderline hits. Inputs longer than **4,096 tokens** (source + answer combined) are truncated, so chunk longer documents first.
- **Official scores are GPU fp16.** CPU fp32 can disagree on individual spans even when overall metrics are close.
- **Do not use this as the only check** for medical, legal, financial, or other safety-critical work.

## Checkpoints

The two checkpoints belong with this release. They are large (~1.48 GB each) and are hosted on Hugging Face with **US** storage, not committed to Git.

- Code: [github.com/redcastleproducts/crosslabel](https://github.com/redcastleproducts/crosslabel)
- Weights: [huggingface.co/redcastleproducts/crosslabel](https://huggingface.co/redcastleproducts/crosslabel), with `general/` and `summary/` folders

Model cards:

- [docs/general-model-card.md](docs/general-model-card.md) — questions, data-to-text, and the default
- [docs/summary-model-card.md](docs/summary-model-card.md) — summaries

After cloning the GitHub repo, download the weights with:

```bash
hf download redcastleproducts/crosslabel --local-dir checkpoints
```

Or: `huggingface-cli download redcastleproducts/crosslabel --local-dir checkpoints`. Then point `CROSSLABEL_GENERAL` and `CROSSLABEL_SUMMARY` at `checkpoints/general` and `checkpoints/summary`, or leave those directories at the repo root so they are discovered automatically. File hashes are listed in [MANIFEST.md](MANIFEST.md).

## Companion tool

[crosslabel-graph-check](https://github.com/redcastleproducts/crosslabel-graph-check) is a small Python companion that runs Crosslabel beside a Microsoft Graph read and an LLM summary, and writes a side record a reviewer can open later. It never changes the summary or blocks the workflow. It has a zero-key `--demo`, and was checked live against a real Microsoft 365 tenant with read-only scopes. Apache-2.0.

## Reproducing the score

We do not ship RAGTruth texts. To verify the official numbers, download the dataset from the [RAGTruth repository](https://github.com/ParticleMedia/RAGTruth), follow that project's terms, and score with:

```bash
PYTHONPATH=src python scripts/score.py \
  --data path/to/your/samples.json \
  --general checkpoints/general --summary checkpoints/summary \
  --out path/to/output-dir
```

`scripts/score.py` writes metrics and span offsets only. It does not write prompt or answer text. Input is a JSON list of objects with `prompt`, `answer`, `task_type`, optional `labels`, and optional `metadata`. CPU scoring will not exactly match the official GPU fp16 numbers on every span.

## License and credit

- **Our code and these checkpoints:** Apache License 2.0. Copyright 2026 Red Castle. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The weights are a trained model, not a copy of the benchmark texts.
- **Ettin** (backbone): MIT, [jhu-clsp/ettin-encoder-400m](https://huggingface.co/jhu-clsp/ettin-encoder-400m).
- **LettuceDetect** (method we built on): MIT, [KRLabsOrg/LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect), [paper](https://arxiv.org/abs/2502.17125).
- **RAGTruth** (evaluation, and the training split used to fine-tune the weights): repository MIT, [ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth). We do not redistribute its texts. Please review the terms of the underlying sources as well.

## Citation

If you use RedCastle Crosslabel, please also cite LettuceDetect and RAGTruth.

```
Red Castle. 2026. RedCastle Crosslabel.
```

LettuceDetect: Kovács, Ádám, and Gábor Recski. 2025. "LettuceDetect: A Hallucination Detection Framework for RAG Applications." arXiv:2502.17125.

RAGTruth: Niu, Cheng, et al. 2024. "RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models." ACL 2024.
