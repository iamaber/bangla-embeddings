<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok-embed/main/assets/banglatok-embed-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok-embed/main/assets/banglatok-embed-wordmark.svg">
    <img src="https://raw.githubusercontent.com/iamaber/banglatok-embed/main/assets/banglatok-embed-wordmark.svg" alt="banglatok-embed" width="440" height="79">
  </picture>
</p>

<p align="center">
  <strong>Compact retrieval embeddings for Bangla, Banglish, and English, built on <a href="https://github.com/iamaber/banglatok">banglatok</a>.</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/iamaber/banglatok-embed-base"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-banglatok--embed--base-0969da"></a>
  <a href="https://github.com/iamaber/banglatok"><img alt="Tokenizer" src="https://img.shields.io/badge/tokenizer-bn--bpe--28k-8250df"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
  <a href="https://huggingface.co/spaces/iamaber/banglatok-playground"><img alt="Playground" src="https://img.shields.io/badge/Hugging%20Face-playground-FFD21E"></a>
  <a href="#license"><img alt="License" src="https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY--SA%204.0-lightgrey"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/iamaber/banglatok-embed-base">Hugging Face</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#training">Training</a> ·
  <a href="#reproduce">Reproduce</a> ·
  <a href="#license">License</a>
</p>

---

<table>
  <tr>
    <td align="center" width="33%"><strong>107M params · 427 MB</strong><br/>5.3x smaller than BGE-M3</td>
    <td align="center" width="34%"><strong>0.774 vs 0.387 nDCG@10</strong><br/>Zero-shot romanized Bengali</td>
    <td align="center" width="33%"><strong>0.833 vs 0.849 nDCG@10</strong><br/>Native Bangla mean (dense)</td>
  </tr>
</table>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok-embed/main/assets/benchmark_comparison-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok-embed/main/assets/benchmark_comparison.svg">
    <img alt="Benchmark comparison of banglatok-embed-base against multilingual-e5-base, multilingual-e5-large, and bge-m3" src="https://raw.githubusercontent.com/iamaber/banglatok-embed/main/assets/benchmark_comparison.svg" width="100%">
  </picture>
</p>

## Quick start

```bash
pip install -U sentence-transformers
```

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("iamaber/banglatok-embed-base")
q = model.encode(["dhaka theke sylhet train er time koto?"], prompt_name="query")
p = model.encode(["ঢাকা থেকে সিলেটগামী পারাবত এক্সপ্রেস সকাল ৬টা ৩০ মিনিটে ছাড়ে।"], prompt_name="passage")
print(model.similarity(q, p))
```

<details>
<summary>Use plain <code>transformers</code> (without SentenceTransformers)</summary>

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model_id = "iamaber/banglatok-embed-base"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id).eval()


def encode(texts: list[str]) -> torch.Tensor:
    batch = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).float()
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=-1)


q = encode(["query: dhaka theke sylhet train er time koto?"])
p = encode(["passage: ঢাকা থেকে সিলেটগামী পারাবত এক্সপ্রেস সকাল ৬টা ৩০ মিনিটে ছাড়ে।"])
print(float(q @ p.T))
```

</details>

<details>
<summary>Use optional script-gated BM25 hybrid search (pure Python + NumPy)</summary>

Install this repo (`pip install -e .`) to pair dense vectors with [`src/banglatok_embed/hybrid.py`](src/banglatok_embed/hybrid.py):

```python
from sentence_transformers import SentenceTransformer
from banglatok_embed.hybrid import BM25Index, fuse_scores, is_cross_script_banglish

model = SentenceTransformer("iamaber/banglatok-embed-base")
docs = [
    "ঢাকা থেকে সিলেটগামী পারাবত এক্সপ্রেস সকাল ৬টা ৩০ মিনিটে ছাড়ে।",
    "শাপলা বাংলাদেশের জাতীয় ফুল।",
]
doc_vecs = model.encode(docs, prompt_name="passage", convert_to_numpy=True)
bm25 = BM25Index(docs)


def search(query: str, bm25_weight: float = 0.10):
    q_vec = model.encode([query], prompt_name="query", convert_to_numpy=True)[0]
    dense = doc_vecs @ q_vec
    if is_cross_script_banglish(query, bm25.corpus_has_bengali):
        return dense
    return fuse_scores(dense, bm25.score_query(query), bm25_weight=bm25_weight)
```

</details>

## Why banglatok-embed

- The model replaces XLM-R's 250k vocabulary (256M embedding params) with the [banglatok](https://github.com/iamaber/banglatok) `bn-bpe-28k` vocabulary (21.3M embedding params). The total is 107M parameters.
- Romanized Bengali queries retrieve native Bengali passages. On `belebele-bn-latn` the model scores 0.774 nDCG@10, and `bge-m3` scores 0.387.
- Training excludes all 42,994 documents and 480 queries of `wayfair/WANDS`. The leakage audit found zero exact matches and zero 8-word shingle matches.

## Benchmarks

All scores are nDCG@10 from `scripts/benchmark_suite.py --suite full` with bf16, `max_length=512`, and `candidate_mode=full`. Each full run encodes 360,232 work items with 0 errors (historical baseline JSONs logged 62,479 before shared-corpus document encodes were counted).

| Benchmark | Split | Docs | e5-base | e5-large | bge-m3 | ours (dense) | ours + BM25 |
|---|---|---:|---:|---:|---:|---:|---:|
| belebele-bn-latn | Zero-shot | 488 | 0.2312 | 0.3283 | 0.3870 | **0.7735** | **0.7735** |
| miracl-bn-banglish (v1) | In-domain synthetic | 297,265 | 0.0012 | 0.0002 | 0.0303 | **0.7363** | **0.7363** |
| belebele-bn | Zero-shot | 488 | 0.8590 | 0.9067 | **0.9156** | 0.8820 | 0.9006 |
| indicqa-bn-eval | Zero-shot | 250 | 0.8192 | 0.8498 | 0.8362 | 0.8391 | **0.9010** |
| miracl-bn-dev | In-domain | 297,265 | 0.7086 | 0.7601 | **0.7951** | 0.7780 | 0.7870 |
| Bangla-script mean | 3 sets above | - | 0.7956 | 0.8388 | 0.8490 | 0.8330 | **0.8629** |
| wands-en | Zero-shot (96q/95 scored) | 42,994 | 0.5838 | 0.6649 | 0.6762 | 0.6484 | **0.6985** |
| banglatlit-bn-test | In-domain bitext | 2,500 | 0.6290 | 0.7444 | 0.7912 | **0.9921** | **0.9921** |
| dakshina-bn-test | In-domain bitext | 4,995 | 0.4198 | 0.5774 | 0.6208 | **0.9971** | **0.9971** |

Fairness notes:
- Baselines are dense-only. We did not run BM25 fusion (`w=0.10`, one weight chosen on dev data) with e5 or bge-m3, and it may raise their scores too.
- In-domain splits (`miracl-bn-dev`, `miracl-bn-banglish (v1)`, `banglatlit-bn-test`, `dakshina-bn-test`) share source distributions with training while baselines are zero-shot.
- `miracl-bn-banglish (v1)` scores were measured on the v1 synthetic query set (`15ea8b1d…`). Current `HEAD` generates and evaluates `miracl-bn-dev-synthetic-banglish-v2` (371 of 411 queries updated), so rerun all models on v2 for direct comparison.
- `wands-en` evaluates the 96-query held-out fold (95 queries with positive judgments) over all 42,994 documents, so small differences on that row carry sampling noise.
- `indicqa-bn-eval` has 250 docs, so dense 0.8391 vs bge-m3 0.8362 is within noise.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/iamaber/banglatok-embed/main/assets/efficiency_pareto-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/iamaber/banglatok-embed/main/assets/efficiency_pareto.svg">
    <img alt="Quality vs model size for romanized Bengali and native Bangla" src="https://raw.githubusercontent.com/iamaber/banglatok-embed/main/assets/efficiency_pareto.svg" width="100%">
  </picture>
</p>

### Size and latency (Colab L4, dense)

| Model | Total params | Embedding params | Disk (FP32) | miracl-bn p50 (indicative) |
|---|---:|---:|---:|---:|
| BAAI/bge-m3 | 566.7M | 256.0M | 2,271 MB | 77.0 ms |
| intfloat/multilingual-e5-large | 558.8M | 256.0M | 2,240 MB | 41.2 ms |
| intfloat/multilingual-e5-base | 277.5M | 192.0M | 1,112 MB | 29.6 ms |
| **iamaber/banglatok-embed-base** | **106.8M** | **21.3M** | **427 MB** | **32.9 ms** |

Parameter counts exclude the unused pooling layer (`e5-large` is 559.9M with pooler). Single-query `miracl-bn p50` timings come from separate Colab L4 benchmark runs and are indicative only (for example, `bge-m3` measured 77.0 ms on native `miracl-bn-dev` and 41.5 ms on the synthetic track over the same corpus; `e5-base` is listed at 29.6 ms from `baseline-e5-base.json`, whereas `colab-repro-e5-base.json` measured 70.0 ms on the same benchmark, so the 29.6 ms vs 32.9 ms ordering against `banglatok-embed-base` is within cross-session noise).

On Apple M5 MPS with `fp16`, `banglatok-embed-base` with hybrid BM25 (`w=0.10`) takes 6.5 to 8.0 ms p50 per query on the `belebele-bn` and `indicqa-bn-eval` corpora, which hold 250 to 488 documents.

## Training

```mermaid
flowchart LR
    T[Dual teachers] --> S1[Stage 1: dense distillation]
    S1 --> S2A[Stage 2a: Bengali reranker KD]
    S1 --> S2B[Stage 2b: English reranker KD]
    S1 --> M[Stage 3: 3-way soup]
    S2A --> M
    S2B --> M
    M --> OUT[banglatok-embed-base]
```

| Stage | Objective and key settings |
|---|---|
| Stage 1 (Dense distillation) | 0.4 e5-large + 0.6 bge-m3 ensemble, 236.5k docs + 69.2k Banglish parallel, `max_length=512` |
| Stage 2a (Bengali specialist) | Listwise KL from `BAAI/bge-reranker-v2-m3`, `kd_temperature=4.0`, `info_nce_weight=0.05`, `max_length=384` |
| Stage 2b (English specialist) | Listwise KL from `BAAI/bge-reranker-v2-m3`, 54.5k ESCI graded pools, `kd_temperature=2.0` |
| Stage 3 (Checkpoint soup) | Linear weight average: 0.35 Stage-1 anchor + 0.35 Bengali + 0.30 English (`scripts/soup_checkpoints.py`) |

Note on teacher precision: `--teacher-dtype fp32` now genuinely disables student mixed-precision autocast during teacher forward passes (`scripts/distill_student.py`, `scripts/train_teacher.py`). Earlier manifests that recorded `fp32` actually ran teacher forwards under student autocast when student precision was `bf16` or `fp16`, so pure `fp32` teacher passes on `HEAD` will be slower and use more memory unless `--teacher-dtype bf16` is passed, which requires a bf16-capable CUDA GPU (SM >= 8.0).

<details>
<summary>Script-gated BM25 design notes</summary>

Reciprocal Rank Fusion lowered `belebele-bn` nDCG@10 by 0.035 to 0.131 in local runs. Lexical BM25 finds zero term overlap when Latin-script Banglish queries search Bengali-script passages.

[`src/banglatok_embed/hybrid.py`](src/banglatok_embed/hybrid.py) uses max-normalized linear fusion, `dense_cos + bm25_weight * (bm25 / max_bm25)`. It skips BM25 when the corpus contains Bengali Unicode (`U+0980` to `U+09FF`) and the query contains none. In `--suite full`, this gate skipped BM25 for 8,744 queries. Exact chunked top-k over 50k documents takes 1.5 s to index and adds about 2 ms per query.

</details>

## Reproduce

```bash
git clone https://github.com/iamaber/banglatok-embed.git
cd banglatok-embed
uv sync --extra eval --extra dev
uv run python scripts/verify_tokenizer.py
uv run --extra eval --extra dev pytest -q tests
```

Stage the evaluation data with these scripts:

- `scripts/fetch_*.py` writes the Bengali evaluation sources under `data/sources/`. Stage `wayfair/WANDS` separately under `data/sources/wands-en/` (`queries.jsonl`, `documents.jsonl`, `qrels.jsonl`, `manifest.json`).
- `scripts/build_training_splits.py --wands-eval-only` writes `data/prepared/wands_split/wands_eval/queries.jsonl` from `data/sources/wands-en/` without requiring training corpora.
- `scripts/generate_banglish_views.py` writes `data/eval_synthetic/miracl-bn-dev-synthetic-banglish-v2.jsonl`.

[docs/DATASETS.md](docs/DATASETS.md) lists dataset provenance and anti-leakage rules. Then run the benchmark suite against the published Hugging Face weights:

```bash
uv run --extra eval python scripts/benchmark_suite.py --suite full \
  --model iamaber/banglatok-embed-base --pooling mean \
  --query-prefix "query: " --passage-prefix "passage: " --tag dense-check

uv run --extra eval python scripts/benchmark_suite.py --suite full \
  --model iamaber/banglatok-embed-base --pooling mean \
  --query-prefix "query: " --passage-prefix "passage: " \
  --bm25-weight 0.10 --tag hybrid10-check
```

## License

| Component | License | Notes |
|---|---|---|
| Repository code | [MIT](LICENSE) | Training, evaluation, and pure-NumPy hybrid search code |
| Model weights and bundled tokenizer | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Commercial use needs legal review; bundles `bn-bpe-28k` (`CC-BY-SA-4.0`) and trains on share-alike datasets (`Dakshina`, `OpenSLR-53`, `SWIM-IR` with PaLM-2 queries; no NC/NC-SA data) |

Pinned `bn-bpe-28k.bntok` SHA-256: `508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd`.

Related projects: [banglatok](https://github.com/iamaber/banglatok) (tokenizer engine) · [banglatok-playground](https://huggingface.co/spaces/iamaber/banglatok-playground) (browser tokenizer playground) · [docs/DATASETS.md](docs/DATASETS.md) (dataset provenance).

## Citation

```bibtex
@misc{islam2026banglatokembed,
  title  = {banglatok-embed-base: Compact Cross-Script Retrieval Embeddings for Bangla, Banglish, and English},
  author = {Aber Islam},
  year   = {2026},
  url    = {https://github.com/iamaber/banglatok-embed}
}
```
