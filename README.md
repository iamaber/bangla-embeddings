<div align="center">

# banglatok-embed

A 107M-parameter retrieval embedding model (`iamaber/banglatok-embed-base`) for Bangla, Banglish, English, and code-mixed text, built on the [`banglatok`](https://github.com/iamaber/banglatok) (`bn-bpe-28k`, `v0.6.3`) tokenizer.

5.3x smaller than `BAAI/bge-m3` (`107M` / `427 MB` vs `567M` / `2.27 GB`), 2.0x higher nDCG@10 on romanized Bengali (`belebele-bn-latn` `0.7735` vs `0.3870`; synthetic-Banglish MIRACL `0.7363` vs `0.0303`), and close to `BAAI/bge-m3` on native Bangla (`0.8330` dense vs `0.8490`). Weights are licensed `CC-BY-SA-4.0` (commercial use needs legal review); code is `MIT`.

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-iamaber%2Fbanglatok--embed--base-FFD21E?style=flat-square)](https://huggingface.co/iamaber/banglatok-embed-base)
[![Playground](https://img.shields.io/badge/Playground-banglatok--playground-00B4D8?style=flat-square)](https://huggingface.co/spaces/iamaber/banglatok-playground)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue?style=flat-square)](LICENSE)
[![Weights License: CC BY-SA 4.0](https://img.shields.io/badge/Weights%20License-CC%20BY--SA%204.0-green?style=flat-square)](https://creativecommons.org/licenses/by-sa/4.0/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square)](pyproject.toml)
[![SentenceTransformers](https://img.shields.io/badge/SentenceTransformers-Ready-orange?style=flat-square)](https://huggingface.co/iamaber/banglatok-embed-base)
[![Tokenizer: banglatok](https://img.shields.io/badge/Tokenizer-bn--bpe--28k-8A2BE2?style=flat-square)](https://github.com/iamaber/banglatok)

<p>
  <a href="#why-this-model-exists">Why this model exists</a> |
  <a href="#quick-start">Quick start</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="#script-gated-hybrid-search">Hybrid search</a> |
  <a href="#how-the-model-was-trained">Training</a> |
  <a href="#reproduce-and-evaluate">Reproduce</a> |
  <a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="assets/benchmark_comparison.svg" alt="Benchmark comparison of banglatok-embed-base against multilingual-e5-base, multilingual-e5-large, and bge-m3" width="100%"/>
</p>

## Why this model exists

People searching in Bangladesh type Bengali in Latin script (Banglish), native Bengali script, English, and mixed queries. Large multilingual encoders handle native Bengali and English well, yet drop sharply on romanized Bengali. On `belebele-bn-latn`, `BAAI/bge-m3` scores `0.3870` nDCG@10 and `intfloat/multilingual-e5-large` scores `0.3283`.

`iamaber/banglatok-embed-base` targets that romanized retrieval gap in a compact model while staying close to 567M-parameter multilingual baselines on native Bangla and English product search.

- **Compact tokenizer and footprint.** The model uses the pinned 27,760-token `bn-bpe-28k` tokenizer from [banglatok](https://github.com/iamaber/banglatok) instead of a 250k XLM-R vocabulary. That cuts embedding parameters from `256M` to `21.3M` and brings total size to `106.8M` parameters (`427 MB` FP32 safetensors), 5.3x smaller than `BAAI/bge-m3` (`567M`, `2.27 GB`).
- **2.0x nDCG@10 on romanized Bengali, close to `bge-m3` on native Bangla.** Pure dense `banglatok-embed-base` doubles `BAAI/bge-m3` on `belebele-bn-latn` (`0.7735` vs `0.3870`), reaches `0.7363` vs `0.0303` on synthetic-Banglish `miracl-bn-dev`, beats `intfloat/multilingual-e5-base` on all 8 benchmarks, and stays close to `BAAI/bge-m3` on native Bangla (`0.8330` vs `0.8490`, with `indicqa-bn-eval` at `0.8391` vs `0.8362` within noise on 250 documents). On in-domain cross-script bitext (`banglatlit-bn-test` + `dakshina-bn-test`), it reaches `0.9946` mean (note that Dakshina `dev` and BanglaTLit `train` are in training while baselines are zero-shot).
- **Optional script-gated BM25 hybrid retrieval.** Pairing `banglatok-embed-base` with [`src/banglatok_embed/hybrid.py`](src/banglatok_embed/hybrid.py) at the single dev-chosen weight `bm25_weight=0.10` lifts native Bangla mean to `0.8629` and zero-shot `wands-en` to `0.6985`. The script gate disables BM25 for Latin-script queries searching Bengali passages. BM25 was not evaluated on `BAAI/bge-m3` or `multilingual-e5` baselines; lexical fusion would also lift them.
- **Audited data, zero WANDS leakage, and clear licensing.** Weights are `CC-BY-SA-4.0` (commercial use needs legal review; code is `MIT`). All `42,994` documents and `480` queries of `wayfair/WANDS` are excluded from training and verified at zero exact and zero 8-word shingle matches.

<p align="center">
  <img src="assets/efficiency_pareto.svg" alt="Quality versus parameter count on romanized Bengali and native Bangla for banglatok-embed-base and baselines" width="100%"/>
</p>

## Quick start

### Use SentenceTransformers

Install `sentence-transformers`:

```bash
pip install -U sentence-transformers
```

Encode queries with `prompt_name="query"` and documents with `prompt_name="passage"`:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("iamaber/banglatok-embed-base")

queries = [
    "dhaka theke sylhet train er time koto?",
    "বাংলাদেশের জাতীয় ফুল কী?",
    "modern oak dining table for 6 people",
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
# tensor([[0.6283, 0.3200, 0.2838],
#         [0.2680, 0.6802, 0.2507],
#         [0.3459, 0.2917, 0.8130]])
```

Always pass `prompt_name="query"` (prepends `"query: "`) for queries and `prompt_name="passage"` (prepends `"passage: "`) for documents. Output vectors have 768 dimensions and unit L2 norm.

### Use Hugging Face Transformers

If you do not install `sentence-transformers`, load the encoder with `transformers`, apply mean pooling over non-padding tokens, and L2-normalize the result:

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model_id = "iamaber/banglatok-embed-base"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id).eval()


def encode(texts: list[str]) -> torch.Tensor:
    batch = tokenizer(
        texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
    )
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).float()
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=-1)


q = encode(["query: dhaka theke sylhet train er time koto?"])
p = encode(["passage: ঢাকা থেকে সিলেটগামী পারাবত এক্সপ্রেস সকাল ৬টা ৩০ মিনিটে ছাড়ে।"])
print(float(q @ p.T))
```

### Use script-gated hybrid search

Install this package (`pip install -e .`) to combine dense vectors with [`src/banglatok_embed/hybrid.py`](src/banglatok_embed/hybrid.py). The hybrid module requires only Python and NumPy.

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

## Benchmarks

Every score below comes from the frozen 8-benchmark suite (`scripts/benchmark_suite.py --suite full`, `bf16`, `max_length=512`, `candidate_mode=full`, `errors=0`, `work_items=62,479`). `wands-en` is held out zero-shot. Pure dense and hybrid scores sit in separate rows.

### Summary comparison (nDCG@10)

| Model | Parameters | Disk size | `belebele-bn-latn` (zero-shot) | Bangla-script mean | `wands-en` (zero-shot) | Cross-script bitext (in-domain) |
|---|---:|---:|---:|---:|---:|---:|
| `intfloat/multilingual-e5-base` (dense) | 278M | 1.11 GB | `0.2312` | `0.7956` | `0.5838` | `0.5244` |
| `intfloat/multilingual-e5-large` (dense) | 559M | 2.24 GB | `0.3283` | `0.8388` | `0.6649` | `0.6609` |
| `BAAI/bge-m3` (dense) | 567M | 2.27 GB | `0.3870` | `0.8490` | `0.6762` | `0.7060` |
| `iamaber/banglatok-embed-base` (dense) | 107M | 427 MB | `0.7735` | `0.8330` | `0.6484` | `0.9946` |
| `iamaber/banglatok-embed-base` + BM25 (`w=0.10`) | 107M | 427 MB | `0.7735` (gated) | `0.8629` | `0.6985` | `0.9946` (gated) |

Notes on evaluation fairness:

- **Cross-script bitext (in-domain)** averages `banglatlit-bn-test` (`0.9921`) and `dakshina-bn-test` (`0.9971`). Both test splits are strictly held out from training, but Dakshina `dev` and BanglaTLit `train` are in training whereas `e5` and `bge-m3` baselines are zero-shot. It is therefore kept separate and excluded from composite averages.
- **Hybrid BM25 (`w=0.10`)** uses a single dev-chosen weight across the entire suite. BM25 was not evaluated on `BAAI/bge-m3` or `multilingual-e5` baselines, and lexical fusion would also lift those models.
- **Small corpus caveat:** `indicqa-bn-eval` contains 250 documents; dense `0.8391` vs `BAAI/bge-m3` `0.8362` is within measurement noise.

### Full 8-benchmark breakdown (nDCG@10)

| Benchmark | Corpus docs | `e5-base` (dense) | `e5-large` (dense) | `bge-m3` (dense) | `banglatok-embed-base` (dense) | `banglatok-embed-base` (`w=0.10`) |
|---|---:|---:|---:|---:|---:|---:|
| `belebele-bn-latn` (zero-shot) | 488 | `0.2312` | `0.3283` | `0.3870` | `0.7735` | `0.7735` (gated) |
| `miracl-bn-dev-synthetic-banglish` (synthetic) | 297,265 | `0.0012` | `0.0002` | `0.0303` | `0.7363` | `0.7363` (gated) |
| `belebele-bn` (zero-shot) | 488 | `0.8590` | `0.9067` | `0.9156` | `0.8820` | `0.9006` |
| `indicqa-bn-eval` (zero-shot, 250 docs) | 250 | `0.8192` | `0.8498` | `0.8362` | `0.8391` | `0.9010` |
| `miracl-bn-dev` | 297,265 | `0.7086` | `0.7601` | `0.7951` | `0.7780` | `0.7870` |
| `wands-en` (zero-shot) | 42,994 | `0.5838` | `0.6649` | `0.6762` | `0.6484` | `0.6985` |
| `banglatlit-bn-test` (in-domain bitext) | 2,500 | `0.6290` | `0.7444` | `0.7912` | `0.9921` | `0.9921` (gated) |
| `dakshina-bn-test` (in-domain bitext) | 4,995 | `0.4198` | `0.5774` | `0.6208` | `0.9971` | `0.9971` (gated) |

### Size and query latency

| Model | Total parameters | Embedding parameters | Disk size (FP32) | Colab L4 `miracl-bn` p50 | Apple M5 MPS `fp16` p50 (`w=0.10`) |
|---|---:|---:|---:|---:|---:|
| `BAAI/bge-m3` | 566.7M | 256.0M | 2,271 MB | 77.0 ms | Not measured |
| `intfloat/multilingual-e5-large` | 559.9M | 256.0M | 2,240 MB | 75.0 ms | Not measured |
| `iamaber/banglatok-embed-base` | 106.8M | 21.3M | 427 MB | 32.9 ms | 6.5 to 8.0 ms |

## Script-gated hybrid search

Reciprocal Rank Fusion dropped `belebele-bn` nDCG@10 by `0.035` to `0.131` in local measurements. Lexical BM25 also finds zero token overlap when a Latin-script Banglish query searches Bengali-script documents.

[`src/banglatok_embed/hybrid.py`](src/banglatok_embed/hybrid.py) avoids both failure modes with three rules:

1. **Max-normalized linear fusion.** The scorer computes `dense_cos + bm25_weight * (bm25 / max_bm25)` when a query has at least one positive BM25 hit.
2. **Automatic script gating.** `is_cross_script_banglish` checks whether the corpus contains Bengali characters (`U+0980` to `U+09FF`) while the query contains none. When true, it skips BM25 for that query. All `8,744` cross-script queries in `--suite full` were gated automatically.
3. **Chunked exact top-k.** `chunked_hybrid_top_k` scores large corpora without allocating a full query-by-document matrix. It indexes 50k documents in 1.5s and adds about 2 ms per query.

## How the model was trained

```mermaid
flowchart LR
    T1["Teachers: 0.4 e5-large + 0.6 bge-m3"] --> S1["Stage 1: Dual-teacher dense distillation<br/>236.5k docs + 69.2k Banglish parallel, max_length 512"]
    S1 --> S2A["Stage 2a: Bengali specialist<br/>bge-reranker-v2-m3 listwise KL, KDT 4.0, len 384"]
    S1 --> S2B["Stage 2b: English product specialist<br/>bge-reranker-v2-m3 listwise KL, 54.5k ESCI, KDT 2.0"]
    S1 --> M["Stage 3: Three-way checkpoint soup<br/>0.35 base + 0.35 BN + 0.30 EN"]
    S2A --> M
    S2B --> M
    M --> OUT["iamaber/banglatok-embed-base<br/>107M, 768 dims, bn-bpe-28k"]
    OUT --> HYB["Optional script-gated BM25 fusion<br/>bm25_weight 0.10, pure NumPy"]
```

Three findings shaped the final `hc07-r2-soup-3way` checkpoint:

- **Verify the teacher ceiling first.** Reranking the student's top-30 candidates with `BAAI/bge-reranker-v2-m3` reached `0.8978` Bangla-script mean with `93.5%` to `97.2%` Recall@30, confirming that top-rank scoring was the bottleneck.
- **Match KD temperature to teacher margins.** With Margin-MSE and weight-1.0 InfoNCE, hard negatives drowned out the reranker signal and dropped Bengali-only runs by `0.033`. Switching to `listwise_kd_loss` (`src/banglatok_embed/losses.py`) with `info_nce_weight=0.05` and `kd_temperature=4.0` (matching Bengali's median teacher margin of `9.47`) raised `belebele-bn` by `+0.029`, `indicqa-bn-eval` by `+0.027`, and `belebele-bn-latn` by `+0.050`.
- **Train specialists separately, then soup.** Linearly interpolating the Stage-1 continuation anchor (`0.35`), Bengali specialist (`0.35`), and English product specialist (`0.30`) with `scripts/soup_checkpoints.py` beat every individual specialist on all 8 benchmarks.

## Reproduce and evaluate

Clone the repository and install dependencies with `uv`:

```bash
git clone https://github.com/iamaber/banglatok-embed.git
cd banglatok-embed
uv sync --extra eval --extra dev
```

Verify the pinned `bn-bpe-28k` tokenizer and run tests and lint checks:

```bash
uv run python scripts/verify_tokenizer.py
uv run --extra eval --extra dev pytest -q tests
uv run --extra dev ruff check src scripts tests
```

Run the frozen benchmark suite against the published Hugging Face model:

```bash
# Pure dense evaluation
uv run --extra eval python scripts/benchmark_suite.py --suite full \
  --model iamaber/banglatok-embed-base --pooling mean \
  --query-prefix "query: " --passage-prefix "passage: " --tag dense-check

# Script-gated hybrid evaluation (dense + BM25 w=0.10)
uv run --extra eval python scripts/benchmark_suite.py --suite full \
  --model iamaber/banglatok-embed-base --pooling mean \
  --query-prefix "query: " --passage-prefix "passage: " \
  --bm25-weight 0.10 --tag hybrid10-check
```

See [docs/DATASETS.md](docs/DATASETS.md) for dataset provenance, licenses, and anti-leakage rules.

## Tokenizer and licensing

- Code in this repository uses the [MIT License](LICENSE).
- Published weights at [iamaber/banglatok-embed-base](https://huggingface.co/iamaber/banglatok-embed-base) use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (**commercial use needs legal review**) because the model bundles the `bn-bpe-28k` tokenizer (`CC-BY-SA-4.0`) and trains on share-alike datasets (`Dakshina`, `OpenSLR-53`, and `SWIM-IR`).
- No non-commercial (`NC` or `NC-SA`) dataset is used for training or checkpoint selection. `SWIM-IR` carries a `CC-BY-SA-4.0` dataset license, while its upstream synthetic queries were generated by Google PaLM-2. Review commercial terms before deploying the weights in commercial products.
- Pinned `bn-bpe-28k` SHA-256 digests verified by `scripts/verify_tokenizer.py`:
  - `bn-bpe-28k.json`: `d976c61f5a97256d97985e707648197e7af6824fa9a146f1ca4b83f70c4d6906`
  - `bn-bpe-28k.bntok`: `508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd`

## Related projects

- [iamaber/banglatok-embed-base on Hugging Face](https://huggingface.co/iamaber/banglatok-embed-base) hosts the 107M SentenceTransformers weights and model card.
- [iamaber/banglatok on GitHub](https://github.com/iamaber/banglatok) provides the `bn-bpe-28k` (`v0.6.3`) tokenizer used by this model.
- [iamaber/banglatok-playground on Hugging Face Spaces](https://huggingface.co/spaces/iamaber/banglatok-playground) provides an interactive playground for the `banglatok` tokenizer and retrieval model.

## Citation

```bibtex
@misc{islam2026banglatokembed,
  title  = {banglatok-embed-base: Compact Cross-Script Retrieval Embeddings for Bangla, Banglish, and English},
  author = {Aber Islam},
  year   = {2026},
  url    = {https://github.com/iamaber/banglatok-embed}
}
```
