"""Score contrastive rows with a cross-encoder teacher for stored-score MarginMSE.

Runs on a GPU (Colab). Rows from ``--sources`` with ``lang`` in ``--langs`` get
``teacher_pos_score`` (float) and ``teacher_neg_scores`` (list aligned with ``negatives``):
raw ``BAAI/bge-reranker-v2-m3`` logits. Candidates are each row's existing negatives plus, with
``--mine-k``, dense top-k passages from ``miracl-bn-corpus`` minus every MIRACL-dev / Mr. TyDi
test held-out article and every passage matching the eval deny index. Candidates scoring within
``--false-negative-margin`` of the positive are dropped as likely false negatives; the hardest
``--keep-negatives`` remain. Other rows pass through unscored unless ``--scored-only``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.check_leakage import build_eval_index, canonicalize  # noqa: E402
from scripts.common import DATA_SOURCES, sha256_file, write_jsonl, write_manifest  # noqa: E402

RERANKER = "BAAI/bge-reranker-v2-m3"
RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"  # HF card: Apache-2.0
MINER = "BAAI/bge-m3"
MINER_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"  # HF card: MIT
DEFAULT_SOURCES = ("miracl-bn-train", "mrtydi-bn-train")
CORPUS_MIN_CHARS, CORPUS_MAX_CHARS = 40, 1800


def log(message: str) -> None:
    print(f"[score_reranker] {message}", flush=True)


def select_negatives(
    pos_score: float, candidates: dict[str, float], keep: int, margin: float
) -> tuple[list[str], list[float], int]:
    """Return the ``keep`` hardest candidates scoring below ``pos_score - margin``.

    The third value counts candidates dropped as likely false negatives.
    """
    eligible = sorted(
        ((score, text) for text, score in candidates.items() if score < pos_score - margin),
        key=lambda item: -item[0],
    )[:keep]
    dropped = sum(score >= pos_score - margin for score in candidates.values())
    return [text for _, text in eligible], [score for score, _ in eligible], dropped


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _relevant_texts_by_query(sources_dir: Path, corpus: dict[str, str]) -> dict[str, set[str]]:
    """MIRACL-train relevant passages per canonical query text (grade > 0)."""
    train = sources_dir / "miracl-bn-train"
    if not (train / "queries.jsonl").is_file():
        return {}
    query_text = {
        row["id"]: canonicalize(row["text"]) for row in _iter_jsonl(train / "queries.jsonl")
    }
    relevant: dict[str, set[str]] = defaultdict(set)
    for row in _iter_jsonl(train / "qrels.jsonl"):
        text = corpus.get(row["document_id"])
        if row["grade"] > 0 and text is not None and row["query_id"] in query_text:
            relevant[query_text[row["query_id"]]].add(canonicalize(text))
    return relevant


def load_mining_pool(sources_dir: Path) -> tuple[list[str], dict[str, str], dict[str, int]]:
    """Return clean pool texts, the full id->text corpus map, and exclusion counts."""
    index = build_eval_index(sources_dir, require_complete=True)
    if not index.held_out_articles:
        raise SystemExit("eval index has no held-out articles; refusing to mine unaudited")
    corpus: dict[str, str] = {}
    pool: list[str] = []
    stats = {"corpus": 0, "held_out_article": 0, "length": 0, "deny_match": 0}
    start = time.perf_counter()
    for row in _iter_jsonl(sources_dir / "miracl-bn-corpus" / "documents.jsonl"):
        text = row["text"].strip()
        corpus[row["id"]] = text
        stats["corpus"] += 1
        if row["id"].partition("#")[0] in index.held_out_articles:
            stats["held_out_article"] += 1
        elif not CORPUS_MIN_CHARS <= len(text) <= CORPUS_MAX_CHARS:
            stats["length"] += 1
        elif index.match(text) is not None:
            stats["deny_match"] += 1
        else:
            pool.append(text)
    stats["pool"] = len(pool)
    log(f"mining pool {stats} in {time.perf_counter() - start:.0f}s")
    return pool, corpus, stats


def encode(model, tokenizer, texts, *, prefix, pooling, max_length, batch_size, device):
    import torch

    from scripts.train_teacher import encode_texts

    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    out = torch.empty((len(texts), model.config.hidden_size), dtype=torch.float16, device=device)
    start = time.perf_counter()
    with torch.inference_mode():
        for begin in range(0, len(order), batch_size):
            ids = order[begin : begin + batch_size]
            out[ids] = encode_texts(
                model,
                tokenizer,
                [prefix + texts[i] for i in ids],
                device=device,
                max_length=max_length,
                pooling=pooling,
            ).half()
            if begin // batch_size % 200 == 0:
                rate = (begin + len(ids)) / (time.perf_counter() - start)
                log(f"encoded {begin + len(ids)}/{len(texts)} ({rate:.0f} texts/s)")
    return out


def score_pairs(model, tokenizer, pairs, *, max_length, batch_size, device):
    """Return reranker logits aligned with ``pairs`` (NaN where non-finite) and the error count."""
    import torch

    order = sorted(range(len(pairs)), key=lambda i: -(len(pairs[i][0]) + len(pairs[i][1])))
    scores = [math.nan] * len(pairs)
    errors = 0
    start = time.perf_counter()
    with torch.inference_mode():
        for begin in range(0, len(order), batch_size):
            ids = order[begin : begin + batch_size]
            inputs = tokenizer(
                [pairs[i][0] for i in ids],
                [pairs[i][1] for i in ids],
                padding=True,
                truncation="longest_first",
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**inputs).logits.view(-1).float().tolist()
            for i, value in zip(ids, logits, strict=True):
                if math.isfinite(value):
                    scores[i] = value
                else:
                    errors += 1
            if begin // batch_size % 100 == 0:
                rate = (begin + len(ids)) / (time.perf_counter() - start)
                log(f"scored {begin + len(ids)}/{len(pairs)} pairs ({rate:.0f} pairs/s)")
    seconds = time.perf_counter() - start
    return scores, errors, seconds


def _quantiles(values: list[float]) -> dict[str, float] | None:
    if len(values) < 2:
        return None
    cuts = statistics.quantiles(values, n=10)
    return {"p10": cuts[0], "p50": cuts[4], "p90": cuts[8], "mean": statistics.fmean(values)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, required=True, help="contrastive JSONL")
    parser.add_argument("--output", type=Path, required=True, help="scored contrastive JSONL")
    parser.add_argument("--sources", default=",".join(DEFAULT_SOURCES))
    parser.add_argument("--langs", default="bn", help="comma-separated row langs to score")
    parser.add_argument("--scored-only", action="store_true", help="drop unscored rows")
    parser.add_argument("--max-rows", type=int, help="score at most this many rows (smoke runs)")
    parser.add_argument("--reranker", default=RERANKER)
    parser.add_argument("--reranker-revision", default=RERANKER_REVISION)
    parser.add_argument("--reranker-max-length", type=int, default=512)
    parser.add_argument("--reranker-batch-size", type=int, default=64)
    parser.add_argument("--keep-negatives", type=int, default=7)
    parser.add_argument(
        "--false-negative-margin",
        type=float,
        default=0.5,
        help="drop candidates whose logit is >= positive logit minus this margin; a large "
        "negative value keeps every candidate (listwise KD soft-labels them)",
    )
    parser.add_argument(
        "--min-best-score",
        type=float,
        default=None,
        help="drop rows whose best logit (positive or any candidate) is below this",
    )
    parser.add_argument("--mine-k", type=int, default=0, help="dense top-k candidates per query")
    parser.add_argument("--miner", default=MINER, help="HF id or local student checkpoint")
    parser.add_argument("--miner-revision", default=MINER_REVISION)
    parser.add_argument("--miner-pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument("--miner-prefix-mode", choices=("none", "e5"), default="none")
    parser.add_argument("--miner-max-length", type=int, default=256)
    parser.add_argument("--miner-batch-size", type=int, default=256)
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.keep_negatives < 1 or args.mine_k < 0:
        parser.error("--keep-negatives must be >= 1 and --mine-k nonnegative")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.train_teacher import E5_PREFIXES, load_hf

    device = torch.device(args.device)
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        bf16_ok = major >= 8 and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        dtype = torch.float32
    sources = {s.strip() for s in args.sources.split(",") if s.strip()}
    langs = {s.strip() for s in args.langs.split(",") if s.strip()}
    rows = list(_iter_jsonl(args.input))
    selected = [
        i for i, row in enumerate(rows) if row["source"] in sources and row.get("lang") in langs
    ][: args.max_rows]
    log(f"{len(rows)} rows; scoring {len(selected)} ({sorted(sources)}, langs {sorted(langs)})")

    # Every positive of any row sharing a query is off-limits as that query's negative.
    forbidden: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        forbidden[canonicalize(row["query"])].add(canonicalize(row["positive"]))
    candidates: dict[int, list[str]] = {
        i: list(dict.fromkeys(n for n in rows[i]["negatives"] if n != rows[i]["positive"]))
        for i in selected
    }

    miner_info = None
    pool_stats = None
    mined_added = 0
    if args.mine_k:
        pool, corpus, pool_stats = load_mining_pool(args.sources_dir)
        for query, texts in _relevant_texts_by_query(args.sources_dir, corpus).items():
            forbidden[query] |= texts
        del corpus
        miner, miner_tok, miner_info = load_hf(
            args.miner, args.miner_revision, device=device, dtype=dtype
        )
        miner.eval()
        query_prefix, passage_prefix = E5_PREFIXES if args.miner_prefix_mode == "e5" else ("", "")
        encode_kwargs = {
            "pooling": args.miner_pooling,
            "max_length": args.miner_max_length,
            "batch_size": args.miner_batch_size,
            "device": device,
        }
        pool_emb = encode(miner, miner_tok, pool, prefix=passage_prefix, **encode_kwargs)
        queries = list(dict.fromkeys(rows[i]["query"] for i in selected))
        query_emb = encode(miner, miner_tok, queries, prefix=query_prefix, **encode_kwargs)
        del miner
        mine_k = min(args.mine_k, len(pool))
        if mine_k < 1:
            raise SystemExit("mining pool is empty")
        mined: dict[str, list[str]] = {}
        for begin in range(0, len(queries), 512):
            top = (query_emb[begin : begin + 512] @ pool_emb.T).topk(mine_k, dim=1).indices
            for query, hits in zip(queries[begin : begin + 512], top.tolist(), strict=True):
                mined[query] = [pool[h] for h in hits]
        del pool_emb
        for i in selected:
            before = len(candidates[i])
            candidates[i] = list(dict.fromkeys(candidates[i] + mined[rows[i]["query"]]))
            mined_added += len(candidates[i]) - before
        miner_info = miner_info | {
            "pooling": args.miner_pooling,
            "prefix_mode": args.miner_prefix_mode,
            "max_length": args.miner_max_length,
            "k": args.mine_k,
        }

    excluded_known_positives = 0
    for i in selected:
        blocked = forbidden[canonicalize(rows[i]["query"])]
        kept = [text for text in candidates[i] if canonicalize(text) not in blocked]
        excluded_known_positives += len(candidates[i]) - len(kept)
        candidates[i] = kept

    pair_index: dict[tuple[str, str], int] = {}
    for i in selected:
        for text in (rows[i]["positive"], *candidates[i]):
            pair_index.setdefault((rows[i]["query"], text), len(pair_index))
    pairs = list(pair_index)
    log(f"{len(pairs)} unique (query, passage) pairs; {mined_added} mined candidates added")

    tokenizer = AutoTokenizer.from_pretrained(args.reranker, revision=args.reranker_revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.reranker, revision=args.reranker_revision
    )
    model.to(device=device, dtype=dtype).eval()
    scores, errors, seconds = score_pairs(
        model,
        tokenizer,
        pairs,
        max_length=args.reranker_max_length,
        batch_size=args.reranker_batch_size,
        device=device,
    )
    log(f"scored {len(pairs)} pairs in {seconds:.0f}s ({len(pairs) / max(seconds, 1e-9):.1f}/s)")

    dropped_false_negatives = 0
    error_rows = 0
    rows_without_negatives = 0
    low_best_rows = 0
    pos_scores: list[float] = []
    margins: list[float] = []
    selected_set = set(selected)
    dropped_rows: set[int] = set()
    for i in selected:
        row = rows[i]
        pos = scores[pair_index[(row["query"], row["positive"])]]
        if math.isnan(pos):
            error_rows += 1
            selected_set.discard(i)
            dropped_rows.add(i)
            continue
        scored = {
            text: scores[pair_index[(row["query"], text)]]
            for text in candidates[i]
            if not math.isnan(scores[pair_index[(row["query"], text)]])
        }
        if args.min_best_score is not None and max([pos, *scored.values()]) < args.min_best_score:
            low_best_rows += 1
            selected_set.discard(i)
            dropped_rows.add(i)
            continue
        negatives, neg_scores, dropped = select_negatives(
            pos, scored, args.keep_negatives, args.false_negative_margin
        )
        dropped_false_negatives += dropped
        rows_without_negatives += not negatives
        pos_scores.append(pos)
        margins.extend(pos - score for score in neg_scores)
        row["negatives"] = negatives
        row["teacher_pos_score"] = pos
        row["teacher_neg_scores"] = neg_scores

    input_sha256 = sha256_file(args.input)
    out_rows = (
        row
        for i, row in enumerate(rows)
        if i not in dropped_rows and (i in selected_set or not args.scored_only)
    )
    tmp = args.output.with_name(args.output.name + ".tmp")
    written = write_jsonl(tmp, out_rows)
    os.replace(tmp, args.output)
    manifest = {
        "stage": "reranker_scores",
        "reranker": {
            "model_id": args.reranker,
            "revision": args.reranker_revision,
            "license": "Apache-2.0",
            "dtype": str(dtype).removeprefix("torch."),
            "max_length": args.reranker_max_length,
            "score": "raw logit",
        },
        "miner": miner_info,
        "mining_pool": pool_stats,
        "input": {"path": str(args.input), "sha256": input_sha256, "records": len(rows)},
        "output": {"path": str(args.output), **written},
        "filters": {
            "sources": sorted(sources),
            "langs": sorted(langs),
            "scored_only": args.scored_only,
            "min_best_score": args.min_best_score,
        },
        "counts": {
            "rows_scored": len(selected_set),
            "rows_passthrough": 0 if args.scored_only else len(rows) - len(selected),
            "pairs_scored": len(pairs),
            "mined_candidates_added": mined_added,
            "excluded_known_positives": excluded_known_positives,
            "dropped_false_negatives": dropped_false_negatives,
            "rows_without_negatives": rows_without_negatives,
            "errors_nonfinite_scores": errors,
            "error_rows_dropped": error_rows,
            "low_best_score_rows_dropped": low_best_rows,
        },
        "keep_negatives": args.keep_negatives,
        "false_negative_margin": args.false_negative_margin,
        "teacher_pos_score": _quantiles(pos_scores),
        "teacher_margin": _quantiles(margins),
        "throughput": {"seconds": seconds, "pairs_per_second": len(pairs) / max(seconds, 1e-9)},
    }
    write_manifest(args.output.with_name(args.output.stem + ".manifest.json"), manifest)
    log(json.dumps(manifest["counts"]))
    log(f"teacher margin quantiles {manifest['teacher_margin']}")


if __name__ == "__main__":
    main()
