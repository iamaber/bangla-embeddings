"""Benchmark warmed embedding latency for several encoders in alternating passes.

Each pass runs every model in --models order (A, B, A, B, ...). Per model and pass the timer
covers only:
- documents: embed() over the fixed Bangla documents in --batch-size batches, which includes
  tokenization, the forward pass, pooling, L2 normalization, and the copy to CPU NumPy;
- single queries: for each fixed Banglish query, embed() of that one query plus an exact
  top-10 dot-product search over that pass's document vectors.
Prefixing, warmup, model loading, and output validation run outside the timer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import TypedDict, cast

import numpy as np

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import write_manifest  # noqa: E402
from scripts.eval_retrieval import (  # noqa: E402
    DEFAULT_PASSAGE_PREFIX,
    DEFAULT_QUERY_PREFIX,
    POOLING_CHOICES,
    REPO_ROOT,
    Embedder,
    RetrievalDataset,
    add_encoder_arguments,
    load_dataset,
    load_encoder,
    top_indices,
)

SOURCE = "banglatlit-bn-test"
NUM_DOCUMENTS = 256
NUM_QUERIES = 32
NUM_PASSES = 5
TOP_K = 10
UNIT_TOLERANCE = 1e-3
DEFAULT_OUT = REPO_ROOT / "outputs" / "benchmarks" / "latency.json"
SPEC_FIELDS = ("name", "model", "pooling", "query_prefix", "passage_prefix")
TIMED_SCOPE = {
    "docs_per_second": (
        f"{NUM_DOCUMENTS} passage-prefixed documents / wall time of embed() over batches of "
        "batch_size: tokenization, forward pass, pooling, L2 normalization, copy to CPU NumPy"
    ),
    "single_query_ms": (
        f"per query: embed() of one prefixed query plus exact top-{TOP_K} dot-product search "
        f"over the pass's {NUM_DOCUMENTS} document vectors"
    ),
    "excluded": "model loading, warmup, prefixing, validation, and concatenation",
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model: str
    pooling: str = "mean"
    query_prefix: str = DEFAULT_QUERY_PREFIX
    passage_prefix: str = DEFAULT_PASSAGE_PREFIX


def _spec_from_mapping(value: object) -> ModelSpec:
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError(f"model entry must be a JSON object, got {value!r}")
    unknown = value.keys() - set(SPEC_FIELDS)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown model keys: {sorted(unknown)}")
    if not {"name", "model"} <= value.keys():
        raise argparse.ArgumentTypeError(f"model entry needs name and model: {value!r}")
    if not all(isinstance(field, str) for field in value.values()):
        raise argparse.ArgumentTypeError(f"model fields must be strings: {value!r}")
    spec = ModelSpec(**cast(dict[str, str], value))
    if not spec.name or not spec.model:
        raise argparse.ArgumentTypeError(f"model name and model must be non-empty: {value!r}")
    if spec.pooling not in POOLING_CHOICES:
        raise argparse.ArgumentTypeError(f"{spec.name}: pooling must be one of {POOLING_CHOICES}")
    return spec


def _model_specs(token: str) -> list[ModelSpec]:
    """Parse a JSON object/array, a JSON file, or name::model::pooling::qprefix::pprefix."""
    if token.lstrip().startswith(("{", "[")):
        text = token
    elif "::" in token:
        parts = token.split("::")
        if len(parts) != len(SPEC_FIELDS):
            raise argparse.ArgumentTypeError(
                f"expected name::model::pooling::query_prefix::passage_prefix, got {token!r}"
            )
        return [_spec_from_mapping(dict(zip(SPEC_FIELDS, parts, strict=True)))]
    else:
        path = Path(token)
        if not path.is_file():
            raise argparse.ArgumentTypeError(f"not a model spec, JSON value, or file: {token!r}")
        text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid model JSON: {exc}") from exc
    entries = value if isinstance(value, list) else [value]
    if not entries:
        raise argparse.ArgumentTypeError("model JSON array is empty")
    return [_spec_from_mapping(entry) for entry in entries]


def _stable_key(identifier: str) -> str:
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()


def select_benchmark(dataset: RetrievalDataset) -> tuple[list[str], list[str]]:
    """Pick fixed query and document IDs by SHA-256 order; every query's positives are included."""
    query_ids = [
        qid
        for qid in sorted(dataset.queries, key=_stable_key)
        if any(grade > 0 for grade in dataset.qrels[qid].values())
    ][:NUM_QUERIES]
    selected = dict.fromkeys(
        did for qid in query_ids for did, grade in sorted(dataset.qrels[qid].items()) if grade > 0
    )
    for did in sorted(dataset.documents, key=_stable_key):
        if len(selected) >= NUM_DOCUMENTS:
            break
        selected.setdefault(did)
    if len(query_ids) != NUM_QUERIES or len(selected) != NUM_DOCUMENTS:
        raise SystemExit(
            f"{SOURCE}: need {NUM_QUERIES} judged queries whose positives fit in "
            f"{NUM_DOCUMENTS} documents; selected {len(query_ids)} queries, {len(selected)} docs"
        )
    return sorted(selected, key=_stable_key), query_ids


def _invalid_rows(vectors: object, rows: int, dim: int) -> int:
    """Count rows that are not finite unit vectors; a wrong shape breaks the embed contract."""
    if (
        not isinstance(vectors, np.ndarray)
        or vectors.shape != (rows, dim)
        or not np.issubdtype(vectors.dtype, np.floating)
    ):
        shape = getattr(vectors, "shape", type(vectors).__name__)
        raise ValueError(f"embed returned {shape}; expected floating ({rows}, {dim})")
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(vectors).all(axis=1) & np.isclose(norms, 1.0, atol=UNIT_TOLERANCE)
    return rows - int(valid.sum())


def _search(
    embed: Embedder, text: str, documents: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vector = embed([text])
    scores = documents @ vector[0]
    return vector, scores, top_indices(scores, TOP_K)


def _invalid_query(vector: np.ndarray, scores: np.ndarray, top: np.ndarray, dim: int) -> bool:
    return (
        bool(_invalid_rows(vector, 1, dim))
        or len(top) != min(TOP_K, len(scores))
        or not np.isfinite(scores).all()
        or not scores.any()
    )


def _warm(embed: Embedder, doc_batches: list[list[str]], query: str) -> int:
    """Run one document batch and one query search untimed; return the embedding width."""
    documents = embed(doc_batches[0])
    if not isinstance(documents, np.ndarray) or documents.ndim != 2 or documents.shape[1] < 1:
        raise ValueError(f"embed returned {getattr(documents, 'shape', documents)!r} on warmup")
    dim = documents.shape[1]
    if _invalid_rows(documents, len(doc_batches[0]), dim):
        raise SystemExit("Invalid embeddings on warmup; no report written")
    vector, _, _ = _search(embed, query, documents)
    if _invalid_rows(vector, 1, dim):
        raise SystemExit("Invalid query embedding or scores on warmup; no report written")
    return dim


PassResult = TypedDict(
    "PassResult",
    {
        "pass": int,
        "errors": int,
        "work_items": int,
        "document_seconds": float,
        "docs_per_second": float,
        "single_query_p50_ms": float,
        "single_query_p95_ms": float,
        "single_query_ms": list[float],
    },
)


def run_pass(
    index: int, embed: Embedder, doc_batches: list[list[str]], queries: list[str], dim: int
) -> PassResult:
    start = perf_counter()
    outputs = [embed(batch) for batch in doc_batches]
    document_seconds = perf_counter() - start
    errors = sum(
        _invalid_rows(output, len(batch), dim)
        for output, batch in zip(outputs, doc_batches, strict=True)
    )
    documents = outputs[0] if len(outputs) == 1 else np.concatenate(outputs)

    latencies = []
    for text in queries:
        start = perf_counter()
        result = _search(embed, text, documents)
        latencies.append((perf_counter() - start) * 1000)
        if _invalid_query(*result, dim):
            errors += 1

    p50, p95 = np.percentile(latencies, [50, 95])
    return {
        "pass": index,
        "errors": errors,
        "work_items": len(documents) + len(latencies),
        "document_seconds": document_seconds,
        "docs_per_second": len(documents) / document_seconds,
        "single_query_p50_ms": float(p50),
        "single_query_p95_ms": float(p95),
        "single_query_ms": latencies,
    }


def _aggregate(values: list[float]) -> dict[str, float]:
    return {"median": median(values), "min": min(values), "max": max(values)}


def _uptime() -> str:
    return subprocess.run(["uptime"], capture_output=True, text=True, check=True).stdout.strip()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=_model_specs,
        required=True,
        help="JSON object(s) or array, JSON file, or name::model::pooling::qprefix::pprefix",
    )
    add_encoder_arguments(parser)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    specs = [spec for group in args.models for spec in group]
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        parser.error("model names must be unique")

    dataset = load_dataset(SOURCE)
    doc_ids, query_ids = select_benchmark(dataset)
    documents = [dataset.documents[did] for did in doc_ids]
    queries = [dataset.queries[qid] for qid in query_ids]

    encoders = {}
    for spec in specs:
        embed, stats = load_encoder(
            spec.model,
            device=args.device,
            dtype=args.dtype,
            max_length=args.max_length,
            pooling=spec.pooling,
        )
        doc_batches = [
            [spec.passage_prefix + text for text in batch]
            for batch in batched(documents, args.batch_size)
        ]
        prefixed_queries = [spec.query_prefix + text for text in queries]
        dim = _warm(embed, doc_batches, prefixed_queries[0])
        encoders[spec.name] = (embed, stats, doc_batches, prefixed_queries, dim)

    uptime_before = _uptime()
    passes: dict[str, list[PassResult]] = {name: [] for name in names}
    for index in range(1, NUM_PASSES + 1):
        for name, (embed, _, doc_batches, prefixed_queries, dim) in encoders.items():
            passes[name].append(run_pass(index, embed, doc_batches, prefixed_queries, dim))
    uptime_after = _uptime()

    errors = {name: sum(run["errors"] for run in runs) for name, runs in passes.items()}
    if any(errors.values()):
        raise SystemExit(f"Invalid embeddings or scores per model: {errors}; no report written")

    models = {}
    rows = []
    for spec in specs:
        stats = encoders[spec.name][1]
        runs = passes[spec.name]
        docs = _aggregate([run["docs_per_second"] for run in runs])
        p50 = _aggregate([run["single_query_p50_ms"] for run in runs])
        p95 = _aggregate([run["single_query_p95_ms"] for run in runs])
        disk_mb = stats["model_size_bytes"] / 1e6
        summary = {
            "docs_per_second": docs,
            "single_query_p50_ms": p50,
            "single_query_p95_ms": p95,
            "total_params": _aggregate([stats["total_params"]]),
            "embedding_params": _aggregate([stats["embedding_params"]]),
            "disk_mb": _aggregate([disk_mb]),
        }
        models[spec.name] = {**asdict(spec), **stats, "summary": summary, "passes": runs}
        rows.append(
            f"| {spec.name} | {docs['median']:.1f} ({docs['min']:.1f}-{docs['max']:.1f})"
            f" | {p50['median']:.2f} ({p50['min']:.2f}-{p50['max']:.2f})"
            f" | {p95['median']:.2f} ({p95['min']:.2f}-{p95['max']:.2f})"
            f" | {stats['total_params']:,} | {stats['embedding_params']:,} | {disk_mb:.1f} |"
        )

    work_items = len(documents) + len(queries)
    write_manifest(
        args.out,
        {
            "status": "ok",
            "errors": 0,
            "num_passes": NUM_PASSES,
            "work_items_per_pass": work_items,
            "pass_order": names,
            "timed_scope": TIMED_SCOPE,
            "requested": {
                "device": args.device,
                "dtype": args.dtype,
                "batch_size": args.batch_size,
                "max_length": args.max_length,
                "models": [asdict(spec) for spec in specs],
            },
            "environment": {
                "uptime_before": uptime_before,
                "uptime_after": uptime_after,
                "cpu_count": os.cpu_count(),
                "platform": platform.platform(),
                "python": platform.python_version(),
            },
            "dataset": {
                **dataset.provenance,
                "selection": (
                    f"first {NUM_QUERIES} judged queries and fill documents by SHA-256 of ID; "
                    "every query's positive documents included"
                ),
                "num_documents": len(documents),
                "num_queries": len(queries),
                "mean_document_chars": sum(map(len, documents)) / len(documents),
                "mean_query_chars": sum(map(len, queries)) / len(queries),
                "document_ids": doc_ids,
                "query_ids": query_ids,
            },
            "models": models,
        },
    )

    print(
        f"{SOURCE} · {len(documents)} docs · {len(queries)} queries · {NUM_PASSES} passes"
        f" · errors 0 / {work_items} work items per pass"
    )
    print(
        "| Model | Docs/s | Query p50 ms | Query p95 ms |"
        " Total params | Embedding params | Disk MB |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    print("\n".join(rows))
    print(f"\nReport: {args.out}")


if __name__ == "__main__":
    main()
