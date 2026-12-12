"""Evaluate a Hugging Face text encoder on a staged retrieval source."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter
from typing import Any, TypedDict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import DATA_SOURCES, sha256_file, write_manifest  # noqa: E402
from scripts.metrics import evaluate_rankings  # noqa: E402

DEFAULT_MODEL = str(REPO_ROOT / "models" / "bangla-embed-28k-compact")
DEFAULT_QUERY_PREFIX = "query: "
DEFAULT_PASSAGE_PREFIX = "passage: "
POOLING_CHOICES = ("mean", "cls")
OUTPUT_DIR = REPO_ROOT / "outputs" / "eval"
Embedder = Callable[[list[str]], np.ndarray]


def resolve_model_selection(model: str) -> tuple[str, str]:
    if model != DEFAULT_MODEL:
        return model, model
    checkpoint = Path(model).resolve()
    return str(checkpoint), checkpoint.name


@dataclass
class RetrievalDataset:
    documents: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    provenance: dict[str, str]


class EncoderStats(TypedDict):
    model_revision: str | None
    device: str
    dtype: str
    max_length: int
    total_params: int
    embedding_params: int
    model_size_bytes: int


def _jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as inp:
        for line in inp:
            if line.strip():
                yield json.loads(line)


def load_dataset(
    source: str, query_file: str | Path | None = None, *, sources_root: Path = DATA_SOURCES
) -> RetrievalDataset:
    """Load staged data; a query override may be absolute or relative to the source."""
    source_dir = (sources_root / source).resolve()
    if not source_dir.is_relative_to(sources_root.resolve()):
        raise ValueError(f"Source escapes {sources_root}: {source}")
    manifest_path = source_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    provenance = {"source": source, "source_manifest_sha256": sha256_file(manifest_path)}
    if "split" in manifest:
        provenance["source_split"] = manifest["split"]

    files = manifest["files"]
    if "pairs.jsonl" in files:
        if query_file is not None:
            raise ValueError("--query-file is not supported for pairs.jsonl sources")
        documents, queries, qrels = {}, {}, {}
        for row in _jsonl(source_dir / "pairs.jsonl"):
            pair_id = row["id"]
            documents[pair_id] = row["bn"]
            queries[pair_id] = row["banglish"] if "banglish" in row else row["en"]
            qrels[pair_id] = {pair_id: 1}
        provenance["query_file"] = "pairs.jsonl"
    else:
        corpus_dir = (source_dir / manifest.get("corpus_source", ".")).resolve()
        if not corpus_dir.is_relative_to(sources_root.resolve()):
            raise ValueError(f"{manifest_path}: corpus_source escapes {sources_root}")
        if corpus_dir != source_dir:
            provenance["corpus_manifest_sha256"] = sha256_file(corpus_dir / "manifest.json")
        documents = {row["id"]: row["text"] for row in _jsonl(corpus_dir / "documents.jsonl")}
        query_path = source_dir / (query_file or "queries.jsonl")
        queries = {row["id"]: row["text"] for row in _jsonl(query_path)}
        qrels = {qid: {} for qid in queries}
        for row in _jsonl(source_dir / "qrels.jsonl"):
            qid, did = row["query_id"], row["document_id"]
            if qid in qrels:
                if did not in documents:
                    raise ValueError(f"{source}: judgment references missing document {did!r}")
                qrels[qid][did] = row["grade"]
        provenance["query_file"] = str(query_file or "queries.jsonl")
        provenance["query_file_sha256"] = sha256_file(query_path)

    if not documents or not queries:
        raise ValueError(f"{source}: evaluation requires at least one document and one query")
    return RetrievalDataset(documents, queries, qrels, provenance)


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Select scores descending, breaking ties by the lower input index."""
    split = scores.size - k
    if split <= 0:
        return np.argsort(-scores, kind="stable")
    partition = np.argpartition(scores, (split - 1, split))
    selected = partition[split:]
    cutoff = scores[selected[0]]
    if scores[partition[split - 1]] == cutoff:
        above = selected[scores[selected] > cutoff]
        tied = np.flatnonzero(scores == cutoff)[: k - above.size]
        selected = np.concatenate((above, tied))
    return selected[np.lexsort((selected, -scores[selected]))]


def chunked_top_k(
    queries: np.ndarray,
    documents: np.ndarray,
    k: int = 10,
    *,
    chunk_size: int = 16_384,
    query_chunk_size: int = 128,
) -> np.ndarray:
    """Return top document indices by dot product without a full score matrix."""
    if k < 1 or chunk_size < 1 or query_chunk_size < 1:
        raise ValueError("k and chunk sizes must be positive")
    k = min(k, len(documents))
    result = np.empty((len(queries), k), dtype=np.intp)
    if not k:
        return result
    for qstart in range(0, len(queries), query_chunk_size):
        query_block = queries[qstart : qstart + query_chunk_size]
        best_ids = result[qstart : qstart + len(query_block)]
        best_scores = np.empty(best_ids.shape, dtype=np.result_type(queries, documents))
        seen = 0
        for start in range(0, len(documents), chunk_size):
            scores = query_block @ documents[start : start + chunk_size].T
            for row, row_scores in enumerate(scores):
                local = top_indices(row_scores, k)
                ids = local + start
                values = row_scores[local]
                if seen:
                    ids = np.concatenate((best_ids[row, :seen], ids))
                    values = np.concatenate((best_scores[row, :seen], values))
                    order = np.lexsort((ids, -values))[:k]
                    ids, values = ids[order], values[order]
                best_ids[row, : ids.size] = ids
                best_scores[row, : values.size] = values
            seen = min(k, seen + scores.shape[1])
    return result


def encode_documents(
    documents: Mapping[str, str],
    embed: Embedder,
    *,
    passage_prefix: str = DEFAULT_PASSAGE_PREFIX,
    batch_size: int = 16,
) -> tuple[list[str], np.ndarray, float]:
    """Encode a document mapping once in length-sorted batches."""
    doc_ids = list(documents)
    if not doc_ids:
        probe = embed([passage_prefix])
        return doc_ids, np.empty((0, probe.shape[1]), dtype=np.float32), 0.0
    vectors, docs_per_second = _encode(documents, embed, passage_prefix, batch_size)
    return doc_ids, vectors, docs_per_second


def _encode(
    texts: Mapping[str, str], embed: Embedder, prefix: str, batch_size: int
) -> tuple[np.ndarray, float]:
    start = perf_counter()
    items = [(idx, prefix + text) for idx, text in enumerate(texts.values())]
    order = sorted(items, key=lambda pair: len(pair[1]), reverse=True)
    batches = batched(order, batch_size)
    first_batch = next(batches)
    first_vecs = embed([text for _, text in first_batch])
    vectors = np.empty((len(items), first_vecs.shape[1]), dtype=np.float32)
    for pos, (orig_idx, _) in enumerate(first_batch):
        vectors[orig_idx] = first_vecs[pos]
    for batch in batches:
        batch_vecs = embed([text for _, text in batch])
        for pos, (orig_idx, _) in enumerate(batch):
            vectors[orig_idx] = batch_vecs[pos]
    return vectors, len(items) / (perf_counter() - start)


def evaluate_dataset(
    dataset: RetrievalDataset,
    embed: Embedder,
    *,
    candidate_mode: str = "full",
    query_prefix: str = DEFAULT_QUERY_PREFIX,
    passage_prefix: str = DEFAULT_PASSAGE_PREFIX,
    batch_size: int = 16,
    chunk_size: int = 16_384,
    precomputed_docs: tuple[list[str], np.ndarray, float] | None = None,
) -> dict[str, float | int]:
    """Evaluate retrieval with normalized vectors; count all encodes as work."""
    if candidate_mode == "full":
        documents = dataset.documents
    elif candidate_mode == "judged":
        judged = {did for grades in dataset.qrels.values() for did in grades}
        documents = {did: text for did, text in dataset.documents.items() if did in judged}
    else:
        raise ValueError(f"Unknown candidate mode: {candidate_mode}")

    queries, queries_per_second = _encode(dataset.queries, embed, query_prefix, batch_size)
    if precomputed_docs is not None:
        doc_ids, vectors, docs_per_second = precomputed_docs
        encoded_docs = 0
    elif documents:
        doc_ids, vectors, docs_per_second = encode_documents(
            documents, embed, passage_prefix=passage_prefix, batch_size=batch_size
        )
        encoded_docs = len(documents)
    else:
        doc_ids = []
        vectors = np.empty((0, queries.shape[1]), dtype=np.float32)
        docs_per_second = 0.0
        encoded_docs = 0
    query_ids = list(dataset.queries)
    if candidate_mode == "judged":
        doc_index = {did: idx for idx, did in enumerate(doc_ids)}
        candidates = [
            np.array(sorted(doc_index[did] for did in dataset.qrels[qid]), dtype=np.intp)
            for qid in query_ids
        ]

    def search(embeddings: np.ndarray, query_offset: int = 0) -> Iterator[np.ndarray]:
        if candidate_mode == "full":
            yield from chunked_top_k(embeddings, vectors, chunk_size=chunk_size)
        else:
            for i, query in enumerate(embeddings, query_offset):
                indices = candidates[i]
                yield indices[top_indices(vectors[indices] @ query, 10)]

    rankings = {
        qid: [doc_ids[idx] for idx in indices]
        for qid, indices in zip(query_ids, search(queries), strict=True)
    }
    scores = evaluate_rankings(rankings, dataset.qrels)

    # Measure warmed single-query retrieval against the precomputed document index.
    def run_single(idx: int) -> None:
        vector = embed([query_prefix + dataset.queries[query_ids[idx]]])
        next(search(vector, idx))

    run_single(0)
    latencies = []
    for idx in np.linspace(0, len(query_ids) - 1, min(32, len(query_ids)), dtype=int):
        start = perf_counter()
        run_single(idx)
        latencies.append((perf_counter() - start) * 1000)
    p50, p95 = np.percentile(latencies, [50, 95])
    return {
        **scores,
        "errors": 0,
        "work_items": encoded_docs + len(query_ids) + len(latencies) + 1,
        "num_encoded_documents": encoded_docs,
        "docs_per_second": docs_per_second,
        "queries_per_second": queries_per_second,
        "single_query_p50_ms": float(p50),
        "single_query_p95_ms": float(p95),
    }


def _checkpoint_size(directory: Path) -> int:
    for filename in ("model.safetensors", "pytorch_model.bin"):
        weight_path = directory / filename
        if weight_path.is_file():
            return weight_path.stat().st_size
        index_path = directory / f"{filename}.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            return sum(
                (directory / shard).stat().st_size for shard in set(index["weight_map"].values())
            )
    raise FileNotFoundError(f"No Hugging Face model weights found in {directory}")


def load_encoder(
    model_name: str, *, device: str, dtype: str, max_length: int, pooling: str = "mean"
) -> tuple[Embedder, EncoderStats]:
    if pooling not in POOLING_CHOICES:
        raise ValueError(f"Unknown pooling strategy: {pooling}")
    try:
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install the eval extra with `uv sync --extra eval --extra dev`.") from exc
    from huggingface_hub import hf_hub_download

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
    target = torch.device(device)
    if dtype == "auto":
        dtype = "fp32"
        if target.type == "cuda":
            with torch.cuda.device(target):
                dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    precision = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]

    directory = Path(model_name).expanduser()
    revision = None
    if directory.is_dir():
        model_name = str(directory.resolve())
    elif directory.is_absolute() or model_name.startswith(("./", "../")):
        raise FileNotFoundError(f"Local checkpoint directory not found: {directory}")
    else:
        directory = Path(hf_hub_download(model_name, "config.json")).parent
        revision = directory.name
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    model_kwargs: dict[str, Any] = {}
    if config.model_type in {"bert", "roberta", "xlm-roberta"}:
        model_kwargs["add_pooling_layer"] = False
    model = AutoModel.from_pretrained(
        model_name, config=config, revision=revision, torch_dtype=precision, **model_kwargs
    )
    model.to(target).eval()
    max_length = min(max_length, tokenizer.model_max_length)

    def embed(texts: list[str]) -> np.ndarray:
        with torch.inference_mode():
            inputs = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_attention_mask=True,
                return_tensors="pt",
            ).to(target)
            hidden = model(**inputs).last_hidden_state
            if pooling == "cls":
                pooled = hidden[:, 0].to(dtype=torch.float32)
            else:
                mask = inputs["attention_mask"].bool().unsqueeze(-1)
                pooled = hidden.masked_fill(~mask, 0).sum(dim=1, dtype=torch.float32)
                pooled /= mask.sum(dim=1).clamp_min(1)
            return torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu().numpy()

    return embed, {
        "model_revision": revision,
        "device": str(target),
        "dtype": dtype,
        "max_length": max_length,
        "total_params": sum(p.numel() for p in model.parameters()),
        "embedding_params": sum(p.numel() for p in model.get_input_embeddings().parameters()),
        "model_size_bytes": _checkpoint_size(directory),
    }


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def add_encoder_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-length", type=_positive_int, default=512)
    parser.add_argument("--batch-size", type=_positive_int, default=16)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    parser.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="auto")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="source directory under data/sources")
    parser.add_argument("--query-file", help="alternate JSONL, relative to the source or absolute")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--pooling", choices=POOLING_CHOICES, default="mean")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--passage-prefix", default=DEFAULT_PASSAGE_PREFIX)
    add_encoder_arguments(parser)
    parser.add_argument("--candidate-mode", choices=("full", "judged"), default="full")
    parser.add_argument("--name", help="report filename stem")
    args = parser.parse_args(argv)
    args.model, model_label = resolve_model_selection(args.model)
    default_name = "__".join(
        (model_label, args.source, Path(args.query_file or "queries").stem, args.candidate_mode)
    )
    name = args.name if args.name is not None else re.sub(r"[^\w.-]+", "-", default_name)
    if not re.fullmatch(r"[\w.-]+", name) or name in {".", ".."}:
        parser.error("--name must be a filename stem (letters, numbers, _, -, .)")

    dataset = load_dataset(args.source, args.query_file)
    embed, model_stats = load_encoder(
        args.model,
        device=args.device,
        dtype=args.dtype,
        max_length=args.max_length,
        pooling=args.pooling,
    )
    scores = evaluate_dataset(
        dataset,
        embed,
        candidate_mode=args.candidate_mode,
        query_prefix=args.query_prefix,
        passage_prefix=args.passage_prefix,
        batch_size=args.batch_size,
    )
    path = OUTPUT_DIR / f"{name}.json"
    write_manifest(
        path,
        {
            **vars(args),
            **dataset.provenance,
            **model_stats,
            **scores,
            "name": name,
        },
    )

    print(
        f"{args.model} · {args.source}/{dataset.provenance['query_file']} · {args.candidate_mode}"
    )
    print("| Metric | Value |\n| --- | ---: |")
    for key, label in (("recall@10", "Recall@10"), ("ndcg@10", "nDCG@10"), ("mrr@10", "MRR@10")):
        print(f"| {label} | {scores[key]:.4f} |")
    scored, skipped = scores["num_queries"], scores["num_skipped_no_positive"]
    print(f"| Queries scored / skipped | {scored} / {skipped} |")
    print(f"| Errors / work items (text encodes) | {scores['errors']} / {scores['work_items']} |")
    total, embedding = model_stats["total_params"], model_stats["embedding_params"]
    print(f"| Params total / embedding | {total:,} / {embedding:,} |")
    print(f"| Model weights on disk (MiB) | {model_stats['model_size_bytes'] / 2**20:.2f} |")
    docs_per_sec, queries_per_sec = scores["docs_per_second"], scores["queries_per_second"]
    print(f"| Docs/s / queries/s | {docs_per_sec:.2f} / {queries_per_sec:.2f} |")
    p50, p95 = scores["single_query_p50_ms"], scores["single_query_p95_ms"]
    print(f"| Single-query p50 / p95 (ms) | {p50:.2f} / {p95:.2f} |")
    print(f"\nReport: {path}")


if __name__ == "__main__":
    main()
