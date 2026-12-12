# Bangla Embeddings

Retrieval models for Bangla, Banglish, English, and code-mixed text. The first target is Banglish-to-Bangla retrieval: given a query written in Latin script, find the relevant Bengali-script text.

## Experiment plan

1. **Baseline (unchanged E5):** Evaluate `intfloat/multilingual-e5-base` (size/speed reference) and `intfloat/multilingual-e5-large` (teacher candidate) with their original tokenizers and required `query: ` / `passage: ` prefixes on the held-out retrieval set.
2. **Fine-tuned teacher:** Fine-tune the E5 teacher on labeled Bangla/Banglish/English query–passage pairs with hard negatives. This sets the adapted-original accuracy ceiling and provides a strong cross-script teacher.
3. **Compact `bn-bpe-28k` student:** Train a compact encoder using the v3 `bn-bpe-28k` tokenizer from [banglatok](https://github.com/iamaber/banglatok):
   - Transfer cross-script semantics via **teacher→student embedding distillation** from the fine-tuned E5 teacher over a broad unlabeled Bangla/English/Banglish corpus (optionally preceded by MLM warm-start), rather than training from random weights on labeled pairs alone.
   - Contrastively fine-tune the distilled student on the same labeled query–passage pairs.
4. **Evaluation:** Report `Recall@10`, `nDCG@10`, and `MRR@10` broken down by query language and script, alongside parameter count, model size on disk, and retrieval latency. Keep synthetic romanization results strictly separate from independently judged natural Banglish queries.

## Tokenizer artifact

Student runs pin the v3 `bn-bpe-28k` model (27,760 vocab; CC BY-SA 4.0) by SHA-256 before training:

- `bn-bpe-28k.json`: `d976c61f5a97256d97985e707648197e7af6824fa9a146f1ca4b83f70c4d6906`
- `bn-bpe-28k.bntok`: `508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd`

Verify the installed PyPI artifacts and optionally export the tokenizer for student training:

```sh
uv run python scripts/verify_tokenizer.py
uv run python scripts/verify_tokenizer.py --export-hf artifacts/bn-bpe-28k-hf
```

Notes before locking student weights:

- `bn-bpe-28k` defines `0:<pad>`, `1:<unk>`, `2:<s>`, `3:</s>` and has no built-in `<mask>` token. If MLM warm-start is used, reserve `<mask>` (and pad the embedding table to a multiple of 64/128) and pin the exported Hugging Face `tokenizer.json` checksum before training.
- Because the bundled `bn-bpe-28k` files are CC BY-SA 4.0, check licensing compatibility before releasing commercial/Apache-2.0 weights.

## Step 1: Baseline retrieval

```sh
uv run --extra eval python scripts/eval_retrieval.py --source miracl-bn-dev \
  --model intfloat/multilingual-e5-base --name e5-base-miracl-bn
uv run --extra eval python scripts/eval_retrieval.py --source belebele-bn \
  --model intfloat/multilingual-e5-base --query-file queries_latn.jsonl --name e5-base-belebele-latn
```

The retrieval and benchmark commands default to the student installed at
`models/bangla-embed-28k-compact/` (currently the 12-layer, 768-d `bn-bpe-28k` student; the path
name predates the switch from 6 layers). The checkpoint is not in Git. Install it at that path or
pass `--model` to use another encoder. Set `--query-prefix` and `--passage-prefix` to match
the encoder. `--device auto` prefers CUDA, then MPS, then CPU.
Reports from the default model use the installed checkpoint's name, so switching the default
to a new checkpoint directory does not overwrite reports from the previous default.

`--candidate-mode full` searches the entire corpus, including unjudged documents. `judged` reranks only documents judged for each query (including grade 0); don't compare its scores directly with `full`. Use `full` for `dakshina-bn-test`: each Latin-script query has one paired Bengali gold document. WANDS is staged unsplit; pass a held-out query file with matching IDs if using WANDS for training as well.

Reports go to `outputs/eval/<name>.json`. Throughput measures batched encoding; warmed single-query latency includes tokenization, encoding, and exact search over precomputed document embeddings. Disk size counts checkpoint weights, not tokenizer files.

## Compute split

- **Local (`Apple M5 Air, 24 GB`):** Data preparation, leakage/manifest checks, tokenizer export, smoke tests, and standardized local CPU/MPS latency and retrieval evaluation.
- **Remote GPU (`Colab CLI` / `Modal`):** Teacher fine-tuning, unlabeled corpus distillation, contrastive polish, checkpoint souping, and full-suite GPU evaluation (see [docs/COLAB_WORKFLOW.md](docs/COLAB_WORKFLOW.md)).

## Data and evaluation guardrails

- Keep corpora, evaluation rows, checkpoints, and run outputs out of Git.
- Record source version, license, provenance, split counts, and SHA-256 hashes in an experiment manifest before using any dataset.
- Never leak held-out queries, labels, or their romanized/script-converted variants into pretraining, distillation, or fine-tuning.
