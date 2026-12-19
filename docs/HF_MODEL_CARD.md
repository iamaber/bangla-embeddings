---
language:
  - bn
  - en
license: cc-by-sa-4.0
library_name: sentence-transformers
pipeline_tag: sentence-similarity
tags:
  - sentence-transformers
  - sentence-similarity
  - feature-extraction
  - embeddings
  - retrieval
  - semantic-search
  - rag
  - bangla
  - bengali
  - banglish
  - romanized-bengali
  - code-mixed
  - roberta
  - knowledge-distillation
  - hybrid-search
  - banglatok
datasets:
  - miracl/miracl
  - castorini/mr-tydi
  - nthakur/swim-ir-monolingual
  - google-research-datasets/tydiqa
  - google-research-datasets/dakshina
  - facebook/belebele
  - ai4bharat/IndicQA
widget:
  - source_sentence: "query: dhaka theke sylhet train er time koto?"
    sentences:
      - "passage: ঢাকা থেকে সিলেটগামী পারাবত এক্সপ্রেস সকাল ৬টা ৩০ মিনিটে কমলাপুর স্টেশন থেকে ছেড়ে যায়।"
      - "passage: শাপলা বাংলাদেশের জাতীয় ফুল এবং এটি দেশের নদী-নালা ও হাওরে প্রচুর জন্মে।"
      - "passage: Solid White Oak Dining Table | Seats 6 | Modern Farmhouse Kitchen Furniture"
model-index:
  - name: banglatok-embed-base
    results:
      - task:
          type: retrieval
          name: Retrieval
        dataset:
          name: BanglaTLit-bn-test (Banglish to Bangla)
          type: farhanishmam/BanglaTLit
          split: test
        metrics:
          - type: ndcg_at_10
            name: nDCG@10 (Dense)
            value: 99.21
          - type: recall_at_10
            name: Recall@10 (Dense)
            value: 99.56
          - type: mrr_at_10
            name: MRR@10 (Dense)
            value: 99.09
      - task:
          type: retrieval
          name: Retrieval
        dataset:
          name: Dakshina-bn-test (Banglish to Bangla)
          type: google-research-datasets/dakshina
          split: test
        metrics:
          - type: ndcg_at_10
            name: nDCG@10 (Dense)
            value: 99.71
          - type: recall_at_10
            name: Recall@10 (Dense)
            value: 99.88
          - type: mrr_at_10
            name: MRR@10 (Dense)
            value: 99.66
      - task:
          type: retrieval
          name: Retrieval
        dataset:
          name: Belebele-bn-Latn (Romanized Bangla to Bangla)
          type: facebook/belebele
          config: ben_Latn
          split: test
        metrics:
          - type: ndcg_at_10
            name: nDCG@10 (Dense)
            value: 77.35
          - type: recall_at_10
            name: Recall@10 (Dense)
            value: 88.44
          - type: mrr_at_10
            name: MRR@10 (Dense)
            value: 73.80
      - task:
          type: retrieval
          name: Retrieval
        dataset:
          name: Belebele-bn (Native Bangla)
          type: facebook/belebele
          config: ben_Beng
          split: test
        metrics:
          - type: ndcg_at_10
            name: nDCG@10 (Dense)
            value: 88.20
          - type: ndcg_at_10
            name: nDCG@10 (Hybrid BM25 w=0.10)
            value: 90.06
      - task:
          type: retrieval
          name: Retrieval
        dataset:
          name: IndicQA-bn-eval (Native Bangla)
          type: ai4bharat/IndicQA
          config: indicqa.bn
          split: test
        metrics:
          - type: ndcg_at_10
            name: nDCG@10 (Dense)
            value: 83.91
          - type: ndcg_at_10
            name: nDCG@10 (Hybrid BM25 w=0.10)
            value: 90.10
      - task:
          type: retrieval
          name: Retrieval
        dataset:
          name: MIRACL-bn-dev (Native Bangla, 297k docs)
          type: miracl/miracl
          config: bn
          split: dev
        metrics:
          - type: ndcg_at_10
            name: nDCG@10 (Dense)
            value: 77.80
          - type: ndcg_at_10
            name: nDCG@10 (Hybrid BM25 w=0.10)
            value: 78.70
      - task:
          type: retrieval
          name: Retrieval
        dataset:
          name: WANDS-en (Zero-Shot English E-Commerce, 43k docs)
          type: wayfair/WANDS
          split: full
        metrics:
          - type: ndcg_at_10
            name: nDCG@10 (Dense)
            value: 64.84
          - type: ndcg_at_10
            name: nDCG@10 (Hybrid BM25 w=0.10)
            value: 69.85
---

<div align="center">

# `iamaber/banglatok-embed-base`

A 107M-parameter retrieval embedding model for Bangla, Banglish, English, and code-mixed text, built on the [`banglatok`](https://github.com/iamaber/banglatok) (`bn-bpe-28k`, `v0.6.3`) tokenizer.

427 MB on disk. 5.3x smaller than `BAAI/bge-m3`. Twice the nDCG@10 of `BAAI/bge-m3` on romanized Bengali (`belebele-bn-latn`). Beats `BAAI/bge-m3` on all three retrieval pillars when paired with script-gated BM25.

[![GitHub Repo](https://img.shields.io/badge/GitHub-iamaber%2Fbanglatok--embed-181717?style=flat-square&logo=github)](https://github.com/iamaber/banglatok-embed)
[![Playground](https://img.shields.io/badge/Playground-banglatok--playground-00B4D8?style=flat-square)](https://huggingface.co/spaces/iamaber/banglatok-playground)
[![Tokenizer](https://img.shields.io/badge/Tokenizer-banglatok%20bn--bpe--28k-8A2BE2?style=flat-square)](https://huggingface.co/iamaber/banglatok-bn-bpe-28k)
[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC%20BY--SA%204.0-green?style=flat-square)](https://creativecommons.org/licenses/by-sa/4.0/)

</div>

> **Part of the `banglatok` family.** `iamaber/banglatok-embed-base` uses the pinned `bn-bpe-28k` tokenizer from [banglatok](https://github.com/iamaber/banglatok) (`v0.6.3`). Compare tokenizers interactively in the [Hugging Face playground](https://huggingface.co/spaces/iamaber/banglatok-playground). This model was renamed from `iamaber/bangla-embed-base` (and its code repository from `iamaber/bangla-embeddings`); Hugging Face and GitHub automatically redirect the old URLs.

<p align="center">
  <img src="assets/benchmark_comparison.svg" alt="Benchmark comparison of banglatok-embed-base against multilingual-e5-base, multilingual-e5-large, and bge-m3" width="100%"/>
</p>

## Model summary

`iamaber/banglatok-embed-base` (checkpoint `hc07-r2-soup-3way`) is a 12-layer, 768-dimensional RoBERTa encoder trained for Bangla, Banglish (romanized Bengali), English, and code-mixed retrieval.

It uses the pinned 27,760-token [`bn-bpe-28k`](https://huggingface.co/iamaber/banglatok-bn-bpe-28k) tokenizer from [banglatok](https://github.com/iamaber/banglatok) instead of a 250k XLM-R vocabulary. That reduces embedding parameters from 256M to 21.3M and brings total size to 106.8M parameters (427 MB), making the model 5.3x smaller and 2.3x faster on GPU than `BAAI/bge-m3` (567M, 2.27 GB).

| Specification | Value |
|---|---|
| Architecture | RoBERTa encoder (12 layers, 768 hidden size, 12 attention heads) |
| Total parameters | `106,783,488` (`21,331,968` embedding parameters) |
| Disk size (FP32 safetensors) | `427 MB` (`407.4 MiB`) |
| Output dimensions | `768` (unit L2-normalized vectors) |
| Maximum sequence length | `512` tokens |
| Pooling | Mean pooling over non-padding tokens followed by L2 normalization |
| Required prefixes | `"query: "` for queries, `"passage: "` for documents (`prompt_name="query"` or `"passage"`) |
| Tokenizer | Pinned [`bn-bpe-28k`](https://huggingface.co/iamaber/banglatok-bn-bpe-28k) (`vocab_size=27,776`, `CC-BY-SA-4.0`) |
| Languages | Bengali (`bn`), romanized Bengali (`bn-Latn`), English (`en`), code-mixed |
| License | `CC-BY-SA-4.0` (training and evaluation code on [GitHub](https://github.com/iamaber/banglatok-embed) uses `MIT`) |

## Usage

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

### Use Hugging Face Transformers

Load the model with `transformers`, apply mean pooling over non-padding tokens, and L2-normalize the vectors:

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

Combine `banglatok-embed-base` with [`src/bangla_embeddings/hybrid.py`](https://github.com/iamaber/banglatok-embed/blob/main/src/bangla_embeddings/hybrid.py) (`bangla_embeddings` is the internal Python package inside `banglatok-embed`) to raise native Bangla and English product search accuracy while keeping Banglish retrieval unchanged. The module computes `dense_cos + 0.10 * (bm25 / max_bm25)` and turns BM25 off automatically when a Latin-script query searches a Bengali-script corpus.

## Benchmarks

All numbers come from the frozen 8-benchmark suite (`scripts/benchmark_suite.py --suite full`, `candidate_mode=full`, `max_length=512`, `bf16`, `errors=0`, `work_items=62,479`). All 42,994 products and 480 queries of `wayfair/WANDS` are held out zero-shot.

<p align="center">
  <img src="assets/efficiency_pareto.svg" alt="Three-pillar mean nDCG@10 versus parameter count for banglatok-embed-base and baselines" width="100%"/>
</p>

### Summary (nDCG@10)

| Model | Parameters | Disk size | 3-pillar mean | Banglish human | Bangla-script mean | `belebele-bn-latn` | `wands-en` (zero-shot) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `intfloat/multilingual-e5-base` | 278M | 1.11 GB | `0.6346` | `0.5244` | `0.7956` | `0.2312` | `0.5838` |
| `intfloat/multilingual-e5-large` | 559M | 2.24 GB | `0.7215` | `0.6609` | `0.8388` | `0.3283` | `0.6649` |
| `BAAI/bge-m3` | 567M | 2.27 GB | `0.7437` | `0.7060` | `0.8490` | `0.3870` | `0.6762` |
| `iamaber/banglatok-embed-base` (dense) | 107M | 427 MB | `0.8253` | `0.9946` | `0.8330` | `0.7735` | `0.6484` |
| `iamaber/banglatok-embed-base` + BM25 (`w=0.10`) | 107M | 427 MB | `0.8520` | `0.9946` | `0.8629` | `0.7735` | `0.6985` |

Pure dense and hybrid scores sit in separate rows. At `w=0.20`, `wands-en` reaches `0.7311` nDCG@10 (`+0.0549` over `BAAI/bge-m3`).

### Full 8-benchmark breakdown (nDCG@10)

| Benchmark | Corpus docs | `e5-base` | `e5-large` | `bge-m3` | `banglatok-embed-base` (dense) | `banglatok-embed-base` (`w=0.10`) |
|---|---:|---:|---:|---:|---:|---:|
| `banglatlit-bn-test` | 2,500 | `0.4227` | `0.5881` | `0.6194` | `0.9921` | `0.9921` (gated) |
| `dakshina-bn-test` | 4,995 | `0.6261` | `0.7336` | `0.7926` | `0.9971` | `0.9971` (gated) |
| `belebele-bn-latn` | 488 | `0.2312` | `0.3283` | `0.3870` | `0.7735` | `0.7735` (gated) |
| `miracl-bn-dev-synthetic-banglish` | 297,265 | `0.0012` | `0.0002` | `0.0303` | `0.7363` | `0.7363` (gated) |
| `belebele-bn` | 488 | `0.8590` | `0.9067` | `0.9156` | `0.8820` | `0.9006` |
| `indicqa-bn-eval` | 250 | `0.8192` | `0.8498` | `0.8362` | `0.8391` | `0.9010` |
| `miracl-bn-dev` | 297,265 | `0.7086` | `0.7601` | `0.7951` | `0.7780` | `0.7870` |
| `wands-en` (zero-shot) | 42,994 | `0.5838` | `0.6649` | `0.6762` | `0.6484` | `0.6985` |

## Training procedure

Full scripts and manifests live in [github.com/iamaber/banglatok-embed](https://github.com/iamaber/banglatok-embed).

1. **Stage 1: Dual-teacher dense distillation.** Distill `0.4 * intfloat/multilingual-e5-large + 0.6 * BAAI/bge-m3` embeddings using PCA plus Procrustes alignment (`mse + cos + relational` loss) at `max_length=512` over 236,500 leak-checked Bangla, English, and Amazon ESCI documents plus 69,234 parallel Banglish and Bangla pairs.
2. **Stage 2: Cross-encoder listwise KL specialists.** Mine 8 hard negatives per Bengali query from leak-checked `miracl-bn-corpus`. Score 408,171 Bengali pairs and 366,484 graded Amazon ESCI pairs with `BAAI/bge-reranker-v2-m3`. Train separate Bengali (`kd_temperature=4.0`, `max_length=384`, 4x upsampled human Bengali queries) and English product (`kd_temperature=2.0`) specialists with listwise KL loss (`info_nce_weight=0.05`) and English anchor retention.
3. **Stage 3: Three-way checkpoint souping.** Linearly interpolate the Stage-1 continuation anchor (`0.35`), Bengali specialist (`0.35`), and English product specialist (`0.30`) using `scripts/soup_checkpoints.py`.

## Limitations, provenance, and licensing

- **Prefixes are required.** Always pass `prompt_name="query"` (`"query: "`) for queries and `prompt_name="passage"` (`"passage: "`) for documents. Omitting prefixes lowers retrieval accuracy.
- **Context length is 512 tokens.** Inputs longer than 512 tokens are truncated. Long English catalog records benefit from pairing dense retrieval with BM25 (`bm25_weight` of `0.10` to `0.20`).
- **License and dataset provenance.** Model weights use `CC-BY-SA-4.0`, matching the bundled `bn-bpe-28k` tokenizer and share-alike training datasets (`Dakshina`, `OpenSLR-53`, and `SWIM-IR`). No `NC` or `NC-SA` dataset was used. `SWIM-IR` carries a `CC-BY-SA-4.0` dataset license, while its upstream synthetic queries were generated by Google PaLM-2. Review commercial terms before deploying the weights in commercial products.
- **Zero-shot WANDS verification.** All 42,994 documents and 480 queries of `wayfair/WANDS` have zero exact matches and zero 8-word shingle matches in every training file.

## Citation

```bibtex
@misc{islam2026banglatokembed,
  title  = {banglatok-embed-base: Compact Cross-Script Retrieval Embeddings for Bangla, Banglish, and English},
  author = {Aber Islam},
  year   = {2026},
  url    = {https://github.com/iamaber/banglatok-embed}
}
```
