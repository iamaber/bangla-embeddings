# Bangla embeddings

Retrieval models for Bangla, Banglish, English, and code-mixed text. The first target is Banglish-to-Bangla retrieval. Given a query written in Latin script, the model finds the relevant Bengali-script text.

## Experiment plan

1. **Baselines.** Evaluate `intfloat/multilingual-e5-base`, `intfloat/multilingual-e5-large`, and `BAAI/bge-m3` on the frozen 8-benchmark retrieval suite (`scripts/benchmark_suite.py --suite full`).
2. **Compact `bn-bpe-28k` student (12L, 768-d, 106.8M params).** Train a RoBERTa encoder with the pinned v3 `bn-bpe-28k` tokenizer from [banglatok](https://github.com/iamaber/banglatok):
   - **Stage 1 (dense ensemble distillation):** Distill embeddings from `0.4 * intfloat/multilingual-e5-large + 0.6 * BAAI/bge-m3` over leak-checked unlabeled Bangla, English (Mr. TyDi + Amazon ESCI), and parallel Banglish-Bangla corpora (`scripts/distill_student.py`).
   - **Stage 2 (cross-encoder listwise KL distillation + specialist souping):** Mine hard negatives and score query-passage lists with `BAAI/bge-reranker-v2-m3` (`scripts/score_reranker.py`), train Bengali and English product specialists with listwise KL loss (`scripts/train_student_contrastive.py --teacher-scores stored --listwise-kd-weight 1.0`), and linearly merge checkpoints (`scripts/soup_checkpoints.py`).
3. **Evaluation.** Report `Recall@10`, `nDCG@10`, and `MRR@10` by query language and script, with parameter count, disk size, and retrieval latency. Keep `wands-en` strictly zero-shot held out (all 42,994 docs and 480 queries excluded from training) and report synthetic romanization separately from natural Banglish queries.

## Current results (`--suite full`, nDCG@10, `bf16`, `max_length=512`)

| Model | Params / Disk | Banglish human | Bangla-script mean | `belebele-bn` | `indicqa-bn-eval` | `miracl-bn-dev` | `belebele-bn-latn` | `wands-en` (clean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `intfloat/multilingual-e5-base` | 278M / 1.11 GB | 0.5244 | 0.7956 | 0.8590 | 0.8192 | 0.7086 | 0.2312 | 0.5838 |
| `intfloat/multilingual-e5-large` | 559M / 2.24 GB | 0.6609 | 0.8388 | 0.9067 | 0.8498 | 0.7601 | 0.3283 | 0.6649 |
| `BAAI/bge-m3` | 567M / 2.27 GB | 0.7060 | 0.8490 | 0.9156 | 0.8362 | 0.7951 | 0.3870 | 0.6762 |
| `hc06-kd-a-soup7` (previous default) | 107M / 427 MB | 0.9945 | 0.8132 | 0.8620 | 0.8168 | 0.7606 | 0.7383 | 0.6240 |
| **`hc07-r2-soup-3way` (default, pure dense)** | **107M / 427 MB** | **0.9946** | **0.8330** | **0.8820** | **0.8391** | **0.7780** | **0.7735** | **0.6484** |
| `hc07-r2-soup-bn50` (Bangla-peak, pure dense) | 107M / 427 MB | 0.9950 | 0.8351 | 0.8843 | 0.8424 | 0.7785 | 0.7840 | 0.6357 |
| **`hc07-r2-soup-3way` + BM25 (`w=0.10`, script-gated hybrid)** | **107M / 427 MB** | **0.9946** | **0.8629** | **0.9006** | **0.9010** | **0.7870** | **0.7735** | **0.6985** |

*Hybrid retrieval (`--bm25-weight 0.10`) uses pure Python+NumPy linear max-normalized BM25 fusion (`src/bangla_embeddings/hybrid.py`) with automatic script gating (`w=0` on Latin-script Banglish queries searching Bengali passages) and is reported separately from pure-dense scores.*

## Tokenizer artifact

Student runs pin the v3 `bn-bpe-28k` model by SHA-256 before training. The model has a 27,760-token vocabulary and a CC BY-SA 4.0 license.

- `bn-bpe-28k.json`: `d976c61f5a97256d97985e707648197e7af6824fa9a146f1ca4b83f70c4d6906`
- `bn-bpe-28k.bntok`: `508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd`

Verify the installed PyPI artifacts. The second command also exports the tokenizer for student training:

```sh
uv run python scripts/verify_tokenizer.py
uv run python scripts/verify_tokenizer.py --export-hf artifacts/bn-bpe-28k-hf
```

Check these points before locking student weights:

- `bn-bpe-28k` defines `0:<pad>`, `1:<unk>`, `2:<s>`, `3:</s>` and has no built-in `<mask>` token. For an MLM warm-start, reserve `<mask>`, pad the embedding table to a multiple of 64 or 128, and pin the checksum of the exported Hugging Face `tokenizer.json` before training.
- The bundled `bn-bpe-28k` files are CC BY-SA 4.0. Check license compatibility before releasing commercial or Apache-2.0 weights.

## Step 1: Baseline retrieval

```sh
uv run --extra eval python scripts/benchmark_suite.py --suite full \
  --model models/bangla-embed-28k-compact --pooling mean \
  --query-prefix 'query: ' --passage-prefix 'passage: ' --tag local-check
uv run --extra eval python scripts/eval_retrieval.py --source miracl-bn-dev \
  --model intfloat/multilingual-e5-base --name e5-base-miracl-bn
```

The retrieval and benchmark commands default to the student installed at
`models/bangla-embed-28k-compact/`. That checkpoint is the 12-layer, 768-d `bn-bpe-28k` student.
The path name dates from the earlier 6-layer student. The checkpoint is not in Git. Install it at that path or
pass `--model` to use another encoder. Set `--query-prefix` and `--passage-prefix` to match
the encoder. `--device auto` prefers CUDA, then MPS, then CPU.
Reports from the default model use the installed checkpoint's name, so switching the default
to a new checkpoint directory does not overwrite reports from the previous default.

`--candidate-mode full` searches the entire corpus, including unjudged documents. `judged` reranks only the documents judged for each query, including grade 0. Don't compare its scores directly with `full`. Use `full` for `dakshina-bn-test`, where each Latin-script query has one paired Bengali gold document. `wands-en` is strictly held out as a zero-shot English product-search benchmark (all 42,994 catalog documents and 480 queries are excluded from `hillclimb-v4-clean`, `hillclimb-v5-clean`, and `kd-r1`; Amazon ESCI is used for English product training).

Single-source reports go to `outputs/eval/<name>.json`; full-suite reports go to `outputs/benchmarks/<tag>.json`. Throughput measures batched encoding. Warmed single-query latency includes tokenization, encoding, and exact search over precomputed document embeddings. Disk size counts checkpoint weights, not tokenizer files.

## Compute split

- **Local, `Apple M5 Air, 24 GB`.** Data preparation, leakage and manifest checks, tokenizer export, smoke tests, and standardized local CPU and MPS latency and retrieval evaluation.
- **Remote GPU, `Colab CLI`.** Dual-teacher embedding distillation, cross-encoder reranker scoring (`scripts/score_reranker.py`), listwise KL specialist training, checkpoint souping, and full-suite GPU evaluation. See [docs/COLAB_WORKFLOW.md](docs/COLAB_WORKFLOW.md).

## Data and evaluation guardrails

- Keep corpora, evaluation rows, checkpoints, and run outputs out of Git.
- Before using any dataset, record its source version, license, provenance, split counts, and SHA-256 hashes in an experiment manifest.
- Never put held-out queries, labels, or their romanized or script-converted variants into pretraining, distillation, or fine-tuning.
