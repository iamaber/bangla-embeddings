<div align="center">

# Bangla Embeddings (`bangla-embed-base`)

**Compact, high-accuracy retrieval embeddings for Bangla, Banglish (romanized Bengali), English, and code-mixed text.**

**107M parameters (427 MB) • 5.3× smaller than `BAAI/bge-m3` • 2.0× stronger on romanized Bengali • Beats `bge-m3` on all 3 retrieval pillars with zero-dependency script-gated BM25 fusion.**

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-iamaber%2Fbangla--embed--base-FFD21E?style=flat-square)](https://huggingface.co/iamaber/bangla-embed-base)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue?style=flat-square)](LICENSE)
[![Weights License: CC BY-SA 4.0](https://img.shields.io/badge/Weights%20License-CC%20BY--SA%204.0-green?style=flat-square)](https://creativecommons.org/licenses/by-sa/4.0/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![SentenceTransformers](https://img.shields.io/badge/SentenceTransformers-Ready-orange?style=flat-square)](https://huggingface.co/iamaber/bangla-embed-base)
[![Tokenizer: banglatok](https://img.shields.io/badge/Tokenizer-bn--bpe--28k-8A2BE2?style=flat-square)](https://github.com/iamaber/banglatok)

<p>
  <a href="#why-bangla-embed-base">Why?</a> &nbsp;•&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;•&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;•&nbsp;
  <a href="#script-gated-hybrid-search">Hybrid Search</a> &nbsp;•&nbsp;
  <a href="#how-it-was-built">Architecture &amp; Training</a> &nbsp;•&nbsp;
  <a href="#reproduce--evaluate">Reproduce</a> &nbsp;•&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

<p align="center">
  <img src="assets/benchmark_comparison.svg" alt="bangla-embed-base benchmark comparison vs e5-base, e5-large, and bge-m3" width="100%"/>
</p>

## Why `bangla-embed-base`?

In Bangladesh and across the Bengali diaspora, real users don't just search in Bengali script — they type **Banglish** (romanized Bengali) and **English–Bangla code-mixed** queries every day:

| Real User Query | Target Bengali / English Document | `bge-m3` (567M) | **`bangla-embed-base` (107M)** |
|---|---|---:|---:|
| `"dhaka theke sylhet train er time koto?"` *(Banglish)* | `"ঢাকা থেকে সিলেটগামী পারাবত এক্সপ্রেস..."` | struggles on romanized Bangla | **0.9946** human Banglish nDCG@10 |
| `"kono desher jatiyo ful shapla?"` *(Romanized QA)* | `"শাপলা বাংলাদেশের জাতীয় ফুল..."` | 0.3870 (`belebele-bn-latn`) | **0.7735** (**2.0×** `bge-m3`) |
| `"বাংলাদেশের প্রথম রাষ্ট্রপতি কে ছিলেন?"` *(Native Bangla)* | Wikipedia / QA passages | 0.8490 dense mean | **0.8330** dense / **0.8629** hybrid |
| `"modern oak dining table for 6"` *(English search)* | E-commerce product catalog | 0.6762 (`wands-en`) | **0.6484** dense / **0.6985** hybrid |

### Highlights

- **Built for Bangla + Banglish + English from the tokenizer up:** Uses the pinned 27,760-token [`bn-bpe-28k`](https://github.com/iamaber/banglatok) tokenizer instead of a 250k XLM-R vocabulary — cutting embedding table bloat by **>90%** and keeping total model size at **106.8M parameters (427 MB)**.
- **Beats `e5-base` (278M) on 8/8 benchmarks & matches/beats `bge-m3` (567M) at 5.3× smaller size:** Pure dense already beats `bge-m3` on **5/8 benchmarks** (including native Bengali `indicqa-bn-eval` `0.8391` vs `0.8362`, `belebele-bn-latn` `0.7735` vs `0.3870`, and human Banglish `0.9946` vs `0.7060`) and beats `e5-large` (559M) on `miracl-bn-dev` (`0.7780` vs `0.7601`).
- **Drop-in script-gated BM25 + dense hybrid fusion (zero extra dependencies):** Pure Python + NumPy linear fusion (`src/bangla_embeddings/hybrid.py`) automatically sets `w=0` on Latin-script Banglish queries searching Bengali passages — lifting Bangla-script mean to **`0.8629`** (`+0.0139` over `bge-m3`) and zero-shot `wands-en` to **`0.6985`** (`0.7311` at `w=0.20`) while keeping Banglish at **`0.9946`**.
- **Strict zero-leakage & permissive-license pipeline:** Zero non-commercial (`NC`/`NC-SA`) data, `wands-en` (all 42,994 docs & 480 queries) strictly held out zero-shot, SHA-256 pinned manifests, and automated 8-word shingle + held-out article leakage checks (`132` unit tests).

<p align="center">
  <img src="assets/efficiency_pareto.svg" alt="Efficiency frontier: 3-pillar mean nDCG@10 vs parameter count" width="100%"/>
</p>

---

## Quick Start

### 1. SentenceTransformers (Recommended — 3 lines)

```bash
pip install -U sentence-transformers
```

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("iamaber/bangla-embed-base")

queries = [
    "dhaka theke sylhet train er time koto?",      # Banglish
    "বাংলাদেশের জাতীয় ফুল কী?",                   # Native Bangla
    "modern oak dining table for 6 people",        # English e-commerce
]
passages = [
    "ঢাকা থেকে সিলেটগামী পারাবত এক্সপ্রেস সকাল ৬টা ৩০ মিনিটে কমলাপুর স্টেশন থেকে ছেড়ে যায়।",
    "শাপলা বাংলাদেশের জাতীয় ফুল এবং এটি দেশের নদী-নালা ও হাওরে প্রচুর জন্মে।",
    "Solid White Oak Dining Table | Seats 6 | Modern Farmhouse Kitchen Furniture",
]

q_emb = model.encode(queries, prompt_name="query")
p_emb = model.encode(passages, prompt_name="passage")

scores = model.similarity(q_emb, p_emb)
print(scores)
# tensor([[0.6283, 0.3200, 0.2838],   <- Banglish query matches Bangla train passage!
#         [0.2680, 0.6802, 0.2507],   <- Bangla query matches Bangla flower passage!
#         [0.3459, 0.2917, 0.8130]])  <- English query matches English product!
```

> [!TIP]
> Always use `prompt_name="query"` (prepends `"query: "`) for queries and `prompt_name="passage"` (prepends `"passage: "`) for documents. Vectors are L2-normalized (`768` dims, cosine similarity = dot product).

### 2. Hugging Face `transformers` (No `sentence-transformers` required)

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model_id = "iamaber/bangla-embed-base"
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

### 3. Script-Gated Hybrid Search (Dense + BM25, Pure Python + NumPy)

Clone this repo to use [`src/bangla_embeddings/hybrid.py`](src/bangla_embeddings/hybrid.py) directly:

```python
from sentence_transformers import SentenceTransformer
from bangla_embeddings.hybrid import BM25Index, fuse_scores, is_cross_script_banglish

model = SentenceTransformer("iamaber/bangla-embed-base")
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
        return dense  # Automatically gates BM25 off for Banglish -> Bangla queries
    return fuse_scores(dense, bm25.score_query(query), weight=bm25_weight)
```

---

## Benchmarks

All models are evaluated on the **frozen 8-benchmark retrieval suite** (`scripts/benchmark_suite.py --suite full`, `errors=0`, `work_items=62,479`, `bf16`, `max_length=512`, `candidate_mode=full`). `wands-en` (42,994 products, 480 queries) is **100% zero-shot held out** from all training data.

### Summary Comparison (`nDCG@10`)

| Model | Params / Disk | 3-Pillar Mean | Banglish Human | Bangla-Script Mean | `belebele-bn-latn` | `wands-en` (Zero-Shot) |
|---|---:|---:|---:|---:|---:|---:|
| `intfloat/multilingual-e5-base` | 278M / 1.11 GB | `0.6346` | `0.5244` | `0.7956` | `0.2312` | `0.5838` |
| `intfloat/multilingual-e5-large` | 559M / 2.24 GB | `0.7215` | `0.6609` | `0.8388` | `0.3283` | `0.6649` |
| `BAAI/bge-m3` | 567M / 2.27 GB | `0.7437` | `0.7060` | `0.8490` | `0.3870` | `0.6762` |
| **`iamaber/bangla-embed-base` (pure dense)** | **107M / 427 MB** | **`0.8253`** | **`0.9946`** | **`0.8330`** | **`0.7735`** | **`0.6484`** |
| **`iamaber/bangla-embed-base` + BM25 (`w=0.10`, hybrid)** | **107M / 427 MB** | **`0.8520`** | **`0.9946`** | **`0.8629`** | **`0.7735`** | **`0.6985`** |

*3-Pillar Mean = equal average of Banglish Human, Bangla-Script Mean, and Zero-Shot WANDS-EN. Pure-dense and hybrid scores are strictly separated. At `w=0.20`, `wands-en` reaches **`0.7311`** nDCG@10 (`+0.0549` over `bge-m3`).*

### Full 8-Benchmark Breakdown (`nDCG@10`)

| Benchmark | Corpus Size | `e5-base` (278M) | `e5-large` (559M) | `bge-m3` (567M) | **`bangla-embed-base` (dense)** | **`bangla-embed-base` (hybrid `w=0.10`)** |
|---|---:|---:|---:|---:|---:|---:|
| `banglatlit-bn-test` *(Banglish social)* | 2,500 | `0.4227` | `0.5881` | `0.6194` | **`0.9921`** | **`0.9921`** *(gated)* |
| `dakshina-bn-test` *(Banglish wiki)* | 4,995 | `0.6261` | `0.7336` | `0.7926` | **`0.9971`** | **`0.9971`** *(gated)* |
| `belebele-bn-latn` *(Romanized QA)* | 488 | `0.2312` | `0.3283` | `0.3870` | **`0.7735`** | **`0.7735`** *(gated)* |
| `miracl-bn-dev-synth-banglish` *(diag.)* | 297,265 | `0.0012` | `0.0002` | `0.0303` | **`0.7363`** | **`0.7363`** *(gated)* |
| `belebele-bn` *(Native Bangla RC)* | 488 | `0.8590` | `0.9067` | **`0.9156`** | `0.8820` | `0.9006` |
| `indicqa-bn-eval` *(Native Bangla QA)* | 250 | `0.8192` | `0.8498` | `0.8362` | `0.8391` | **`0.9010`** |
| `miracl-bn-dev` *(Native Bangla IR)* | 297,265 | `0.7086` | `0.7601` | **`0.7951`** | `0.7780` | `0.7870` |
| `wands-en` *(Zero-shot EN e-commerce)* | 42,994 | `0.5838` | `0.6649` | `0.6762` | `0.6484` | **`0.6985`** *(w=0.20: **0.7311**)* |

### Speed & Footprint

| Model | Params | Embedding Params | Disk Size (FP32) | Colab L4 `miracl-bn` p50 | Apple M5 MPS `fp16` p50 (hybrid) |
|---|---:|---:|---:|---:|---:|
| `BAAI/bge-m3` | 566.7M | 256.0M | 2,271 MB | 77.0 ms | — |
| `intfloat/multilingual-e5-large` | 559.9M | 256.0M | 2,240 MB | ~75 ms | — |
| **`iamaber/bangla-embed-base`** | **106.8M** | **21.3M** | **427 MB** | **32.9 ms (2.3× faster)** | **6.5–8.0 ms** |

---

## Script-Gated Hybrid Search

Naive Reciprocal Rank Fusion (RRF) hurts dense Bengali retrieval (`-0.035` to `-0.131` on `belebele-bn`), and running lexical BM25 on romanized Banglish queries against Bengali-script documents produces zero token overlap.

[`src/bangla_embeddings/hybrid.py`](src/bangla_embeddings/hybrid.py) solves both in ~400 lines of dependency-free Python + NumPy:

1. **Max-normalized linear fusion:** $\text{score}(q, d) = \cos(q, d) + w \cdot \frac{\text{BM25}(q, d)}{\max_{d'} \text{BM25}(q, d')}$
2. **Automatic script gating:** When the corpus contains Bengali script (`U+0980–U+09FF`) and the query contains none, `w` is gated to `0.0` (verified on all `8,744` cross-script Banglish queries in `--suite full`).
3. **Chunked exact top-k:** Never materializes a dense $Q \times D$ matrix — scales cleanly to 297K-document MIRACL and 43K-document WANDS corpora (~2 ms/query BM25 overhead).

---

## How It Was Built

```mermaid
flowchart LR
    T1["Teachers: 0.4 e5-large + 0.6 bge-m3"] --> S1["Stage 1: Dual-Teacher Dense Distillation<br/>(236.5k docs + 69.2k Banglish parallel, len 512)"]
    S1 --> S2A["Stage 2a: BN Specialist<br/>bge-reranker-v2-m3 Listwise KL<br/>(KDT=4.0, len 384, 4x human BN)"]
    S1 --> S2B["Stage 2b: EN Product Specialist<br/>bge-reranker-v2-m3 Listwise KL<br/>(54.5k graded Amazon ESCI, KDT=2.0)"]
    S1 --> M["Stage 3: 3-Way Checkpoint Soup<br/>0.35 Base + 0.35 BN + 0.30 EN"]
    S2A --> M
    S2B --> M
    M --> OUT["iamaber/bangla-embed-base<br/>(107M, 768-d, bn-bpe-28k)"]
    OUT --> HYB["Optional Script-Gated BM25 Fusion<br/>(w=0.10, pure NumPy)"]
```

Key empirical lessons discovered during hill-climbing (`hc01` -> `hc07`):
- **Why Listwise KL beat Margin-MSE:** Hard InfoNCE (`tau=0.05`) drowned out `MarginMSE` and caused Bengali specialists to collapse (`-0.033`). Switching to `listwise_kd_loss` with `info_nce_weight=0.05–0.10` and `kd_temperature=4.0` (matching BN's `p50=9.47` reranker margin) lifted `belebele-bn` by `+0.029`, `indicqa-bn-eval` by `+0.027`, and `belebele-bn-latn` by `+0.050`.
- **Why specialist souping works:** Training separate Bengali and English-product specialists from a shared Stage-1 continuation checkpoint and 3-way linearly interpolating them (`scripts/soup_checkpoints.py`) outperformed every single specialist on **all 8/8 benchmarks simultaneously**.
- **Reranker ceiling validation:** Before spending GPU budget on KD, we measured `bge-reranker-v2-m3` top-30 reranking on our student's candidates (`0.8978` Bangla mean, Recall@30 `93.5%–97.2%`), confirming high headroom.

---

## Reproduce & Evaluate

### Local Setup

```bash
git clone https://github.com/iamaber/bangla-embeddings.git
cd bangla-embeddings
uv sync --extra eval --extra dev

# Verify pinned bn-bpe-28k tokenizer and run all 132 unit tests
uv run python scripts/verify_tokenizer.py
uv run --extra eval --extra dev pytest -q tests
```

### Run the Frozen Benchmark Suite

```bash
# Pure dense evaluation
uv run --extra eval python scripts/benchmark_suite.py --suite full \
  --model iamaber/bangla-embed-base --pooling mean \
  --query-prefix "query: " --passage-prefix "passage: " --tag dense-check

# Script-gated hybrid evaluation (dense + BM25 w=0.10)
uv run --extra eval python scripts/benchmark_suite.py --suite full \
  --model iamaber/bangla-embed-base --pooling mean \
  --query-prefix "query: " --passage-prefix "passage: " \
  --bm25-weight 0.10 --tag hybrid10-check
```

### Documentation
- **[docs/DATASETS.md](docs/DATASETS.md)** — Permissive-license policy, dataset provenance, anti-leakage rules, and WANDS zero-shot holdout audit.
- **[docs/COLAB_WORKFLOW.md](docs/COLAB_WORKFLOW.md)** — End-to-end Google Colab Pro L4 workflow (`scripts/colab_run.py`) for distillation, reranker scoring, listwise KL training, and souping.
- **[docs/RETYPE_GUIDELINES.md](docs/RETYPE_GUIDELINES.md)** — Natural Banglish query annotation protocol.

---

## Tokenizer & Licensing

- **Repository code:** Licensed under the **[MIT License](LICENSE)**.
- **Model weights (`iamaber/bangla-embed-base`):** Licensed under **[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)** because the model bundles the `bn-bpe-28k` tokenizer (`CC-BY-SA-4.0`) and trains on share-alike datasets (`Dakshina`, `OpenSLR-53`, `SWIM-IR`).
- **Pinned `bn-bpe-28k` tokenizer artifacts** (from [`iamaber/banglatok`](https://github.com/iamaber/banglatok)):
  - `bn-bpe-28k.json`: `d976c61f5a97256d97985e707648197e7af6824fa9a146f1ca4b83f70c4d6906`
  - `bn-bpe-28k.bntok`: `508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd`
- **No non-commercial (`NC`/`NC-SA`) data** is used in training or model selection. *(Note: `SWIM-IR` is released under `CC-BY-SA-4.0`, though its upstream synthetic queries were generated with Google PaLM-2; verify downstream commercial terms if deploying commercially.)*

---

## Related Projects

- 🤗 **[`iamaber/bangla-embed-base`](https://huggingface.co/iamaber/bangla-embed-base)** — Pretrained 107M weights ready for `sentence-transformers` & `transformers`.
- 🔤 **[`iamaber/banglatok`](https://github.com/iamaber/banglatok)** — Fast, lossless BPE tokenizers for Bangla, Banglish, and code-mixed text (`bn-bpe-28k`).

---

## Citation

If `bangla-embed-base` or this training/evaluation suite helps your work, please star the repo ⭐ and cite:

```bibtex
@misc{islam2026banglaembeddings,
  title  = {bangla-embed-base: Compact Cross-Script Retrieval Embeddings for Bangla, Banglish, and English},
  author = {Aber Islam},
  year   = {2026},
  url    = {https://github.com/iamaber/bangla-embeddings}
}
```
