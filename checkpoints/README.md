# Checkpoints

This folder holds the two RedCastle Crosslabel Phase 1 checkpoints.

- **`general/`** — questions, data-to-text, and the default for unknown tasks. See `docs/general-model-card.md`.
- **`summary/`** — summaries. See `docs/summary-model-card.md`.

Each directory contains `model.safetensors`, `config.json`, `tokenizer.json`, and `tokenizer_config.json`. File hashes are in `../MANIFEST.md`.

These files are part of the public release. They are large (about 1.48 GB of weights plus a 3.4 MB tokenizer, per checkpoint). The public layout is:

- **GitHub (code):** [github.com/redcastleproducts/crosslabel](https://github.com/redcastleproducts/crosslabel) — this tree *without* `model.safetensors` and `tokenizer.json` committed (see the root `.gitignore`).
- **Hugging Face (weights), US storage:** [huggingface.co/redcastleproducts/crosslabel](https://huggingface.co/redcastleproducts/crosslabel) — one repo with `general/` and `summary/` subfolders, each with the model card from `docs/`.

After a clone, download the weights:

```bash
hf download redcastleproducts/crosslabel --local-dir checkpoints
```

Or: `huggingface-cli download redcastleproducts/crosslabel --local-dir checkpoints`. Then point `CROSSLABEL_GENERAL` and `CROSSLABEL_SUMMARY` at the downloaded directories.

Do not add training-run metadata or RAGTruth texts to this folder.
