"""Score contrastive rows with a cross-encoder teacher for stored-score MarginMSE."""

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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.check_leakage import build_eval_index, canonicalize  # noqa: E402
from scripts.common import (  # noqa: E402
    DATA_SOURCES,
    iter_jsonl,
    sha256_file,
    write_jsonl,
    write_manifest,
)

RERANKER = "BAAI/bge-reranker-v2-m3"
RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
MINER = "BAAI/bge-m3"
MINER_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DEFAULT_SOURCES = ("miracl-bn-train", "mrtydi-bn-train")
CORPUS_MIN_CHARS, CORPUS_MAX_CHARS = 40, 1800


def log(message: str) -> None:
    print(f"[score_reranker] {message}", flush=True)


def select_negatives(
    pos_score: float, candidates: dict[str, float], keep: int, margin: float
) -> tuple[list[str], list[float], int]:
    """Return the ``keep`` hardest candidates scoring below ``pos_score - margin``."""
    cutoff = pos_score - margin
    eligible = sorted(((s, t) for t, s in candidates.items() if s < cutoff), key=lambda x: -x[0])[
        :keep
    ]
    return (
        [t for _, t in eligible],
        [s for s, _ in eligible],
        sum(s >= cutoff for s in candidates.values()),
    )


def _relevant_texts_by_query(sources_dir: Path, corpus: dict[str, str]) -> dict[str, set[str]]:
    train = sources_dir / "miracl-bn-train"
    if not (train / "queries.jsonl").is_file():
        return {}
    q_text = {row["id"]: canonicalize(row["text"]) for row in iter_jsonl(train / "queries.jsonl")}
    relevant: dict[str, set[str]] = defaultdict(set)
    for row in iter_jsonl(train / "qrels.jsonl"):
        if (
            row["grade"] > 0
            and (text := corpus.get(row["document_id"])) is not None
            and row["query_id"] in q_text
        ):
            relevant[q_text[row["query_id"]]].add(canonicalize(text))
    return relevant


def load_mining_pool(sources_dir: Path) -> tuple[list[str], dict[str, str], dict[str, int]]:
    index = build_eval_index(sources_dir, require_complete=True)
    if not index.held_out_articles:
        raise SystemExit("eval index has no held-out articles; refusing to mine unaudited")
    corpus: dict[str, str] = {}
    pool: list[str] = []
    stats = {"corpus": 0, "held_out_article": 0, "length": 0, "deny_match": 0}
    start = time.perf_counter()
    for row in iter_jsonl(sources_dir / "miracl-bn-corpus" / "documents.jsonl"):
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
    store_dtype = torch.float32 if device.type == "cpu" else torch.float16
    out = torch.empty((len(texts), model.config.hidden_size), dtype=store_dtype, device=device)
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
            ).to(store_dtype)
            if begin // batch_size % 200 == 0:
                rate = (begin + len(ids)) / max(time.perf_counter() - start, 1e-9)
                log(f"encoded {begin + len(ids)}/{len(texts)} ({rate:.0f} texts/s)")
    return out


def score_pairs(model, tokenizer, pairs, *, max_length, batch_size, device):
    """Return reranker logits aligned with ``pairs`` (NaN where non-finite) and error count."""
    import torch

    order = sorted(range(len(pairs)), key=lambda i: -(len(pairs[i][0]) + len(pairs[i][1])))
    scores, errors, start = [math.nan] * len(pairs), 0, time.perf_counter()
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
            for i, value in zip(ids, model(**inputs).logits.view(-1).float().tolist(), strict=True):
                if math.isfinite(value):
                    scores[i] = value
                else:
                    errors += 1
            if begin // batch_size % 100 == 0:
                rate = (begin + len(ids)) / max(time.perf_counter() - start, 1e-9)
                log(f"scored {begin + len(ids)}/{len(pairs)} pairs ({rate:.0f} pairs/s)")
    return scores, errors, time.perf_counter() - start


def _quantiles(values: list[float]) -> dict[str, float] | None:
    if len(values) < 2:
        return None
    cuts = statistics.quantiles(values, n=10)
    return {"p10": cuts[0], "p50": cuts[4], "p90": cuts[8], "mean": statistics.fmean(values)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("--input", type=Path, required=True)
    add("--output", type=Path, required=True)
    add("--sources", default=",".join(DEFAULT_SOURCES))
    add("--langs", default="bn")
    add("--scored-only", action="store_true")
    add("--max-rows", type=int)
    add("--reranker", default=RERANKER)
    add("--reranker-revision", default=RERANKER_REVISION)
    add("--reranker-max-length", type=int, default=512)
    add("--reranker-batch-size", type=int, default=64)
    add("--keep-negatives", type=int, default=7)
    add("--false-negative-margin", type=float, default=0.5)
    add("--min-best-score", type=float, default=None)
    add("--mine-k", type=int, default=0)
    add("--miner", default=MINER)
    add("--miner-revision", default=MINER_REVISION)
    add("--miner-pooling", choices=("cls", "mean"), default="cls")
    add("--miner-prefix-mode", choices=("none", "e5"), default="none")
    add("--miner-max-length", type=int, default=256)
    add("--miner-batch-size", type=int, default=256)
    add("--sources-dir", type=Path, default=DATA_SOURCES)
    add("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.keep_negatives < 1 or args.mine_k < 0:
        parser.error("--keep-negatives must be >= 1 and --mine-k nonnegative")
    if args.max_rows is not None and args.max_rows < 0:
        parser.error("--max-rows must be nonnegative")
    if not math.isfinite(args.false_negative_margin):
        parser.error("--false-negative-margin must be finite")
    for name in (
        "reranker_max_length",
        "reranker_batch_size",
        "miner_max_length",
        "miner_batch_size",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.train_teacher import E5_PREFIXES, _cuda_bf16_supported, load_hf

    device = torch.device(args.device)
    dtype = (
        (torch.bfloat16 if _cuda_bf16_supported(torch, device) else torch.float16)
        if device.type == "cuda"
        else torch.float32
    )
    sources = {s.strip() for s in args.sources.split(",") if s.strip()}
    langs = {s.strip() for s in args.langs.split(",") if s.strip()}
    input_sha256 = sha256_file(args.input)
    rows = list(iter_jsonl(args.input))
    selected = [i for i, r in enumerate(rows) if r["source"] in sources and r.get("lang") in langs][
        : args.max_rows
    ]
    log(f"{len(rows)} rows; scoring {len(selected)} ({sorted(sources)}, langs {sorted(langs)})")

    known_pos: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        known_pos[canonicalize(row["query"])].add(canonicalize(row["positive"]))
    candidates = {
        i: list(dict.fromkeys(n for n in rows[i]["negatives"] if n != rows[i]["positive"]))
        for i in selected
    }

    miner_info = pool_stats = None
    mined_added = 0
    if args.mine_k and selected:
        pool, corpus, pool_stats = load_mining_pool(args.sources_dir)
        if not pool:
            raise SystemExit("mining pool is empty")
        for query, texts in _relevant_texts_by_query(args.sources_dir, corpus).items():
            known_pos[query] |= texts
        del corpus
        miner, miner_tok, miner_info = load_hf(
            args.miner, args.miner_revision, device=device, dtype=dtype
        )
        miner.eval()
        q_prefix, p_prefix = E5_PREFIXES if args.miner_prefix_mode == "e5" else ("", "")
        enc_kw = dict(
            pooling=args.miner_pooling,
            max_length=args.miner_max_length,
            batch_size=args.miner_batch_size,
            device=device,
        )
        pool_emb = encode(miner, miner_tok, pool, prefix=p_prefix, **enc_kw)
        queries = list(dict.fromkeys(rows[i]["query"] for i in selected))
        query_emb = encode(miner, miner_tok, queries, prefix=q_prefix, **enc_kw)
        del miner
        mine_k = min(args.mine_k, len(pool))
        mined = {
            q: [pool[h] for h in hits]
            for begin in range(0, len(queries), 512)
            for q, hits in zip(
                queries[begin : begin + 512],
                (query_emb[begin : begin + 512] @ pool_emb.T).topk(mine_k, dim=1).indices.tolist(),
                strict=True,
            )
        }
        del pool_emb
        for i in selected:
            before = len(candidates[i])
            candidates[i] = list(dict.fromkeys(candidates[i] + mined[rows[i]["query"]]))
            mined_added += len(candidates[i]) - before
        miner_info |= {
            "pooling": args.miner_pooling,
            "prefix_mode": args.miner_prefix_mode,
            "max_length": args.miner_max_length,
            "k": args.mine_k,
        }

    excluded_known_positives = 0
    for i in selected:
        blocked = known_pos[canonicalize(rows[i]["query"])]
        kept = [t for t in candidates[i] if canonicalize(t) not in blocked]
        excluded_known_positives += len(candidates[i]) - len(kept)
        candidates[i] = kept

    pair_index: dict[tuple[str, str], int] = {}
    for i in selected:
        for text in (rows[i]["positive"], *candidates[i]):
            pair_index.setdefault((rows[i]["query"], text), len(pair_index))
    pairs = list(pair_index)
    log(f"{len(pairs)} unique (query, passage) pairs; {mined_added} mined candidates added")

    tokenizer = AutoTokenizer.from_pretrained(args.reranker, revision=args.reranker_revision)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            args.reranker, revision=args.reranker_revision
        )
        .to(device=device, dtype=dtype)
        .eval()
    )
    scores, errors, seconds = score_pairs(
        model,
        tokenizer,
        pairs,
        max_length=args.reranker_max_length,
        batch_size=args.reranker_batch_size,
        device=device,
    )
    log(f"scored {len(pairs)} pairs in {seconds:.0f}s ({len(pairs) / max(seconds, 1e-9):.1f}/s)")

    dropped_fn = error_rows = rows_no_neg = low_best_rows = 0
    pos_scores: list[float] = []
    margins: list[float] = []
    selected_set, dropped_rows = set(selected), set()
    for i in selected:
        row = rows[i]
        pos = scores[pair_index[(row["query"], row["positive"])]]
        if math.isnan(pos):
            error_rows += 1
            selected_set.discard(i)
            dropped_rows.add(i)
            continue
        scored = {
            t: s
            for t in candidates[i]
            if not math.isnan(s := scores[pair_index[(row["query"], t)]])
        }
        if args.min_best_score is not None and max([pos, *scored.values()]) < args.min_best_score:
            low_best_rows += 1
            selected_set.discard(i)
            dropped_rows.add(i)
            continue
        negatives, neg_scores, dropped = select_negatives(
            pos, scored, args.keep_negatives, args.false_negative_margin
        )
        dropped_fn += dropped
        rows_no_neg += not negatives
        pos_scores.append(pos)
        margins.extend(pos - s for s in neg_scores)
        if isinstance(orig_grades := row.get("grades"), list) and len(orig_grades) == len(
            row["negatives"]
        ):
            grade_map = dict(zip(row["negatives"], orig_grades, strict=True))
            if all(t in grade_map for t in negatives):
                row["grades"] = [grade_map[t] for t in negatives]
            else:
                row.pop("grades", None)
        else:
            row.pop("grades", None)
        row["negatives"], row["teacher_pos_score"], row["teacher_neg_scores"] = (
            negatives,
            pos,
            neg_scores,
        )

    tmp = args.output.with_name(args.output.name + ".tmp")
    written = write_jsonl(
        tmp,
        (
            r
            for i, r in enumerate(rows)
            if i not in dropped_rows and (i in selected_set or not args.scored_only)
        ),
    )
    os.replace(tmp, args.output)
    manifest = {
        "stage": "reranker_scores",
        "reranker": {
            "model_id": args.reranker,
            "revision": args.reranker_revision,
            "license": "Apache-2.0" if args.reranker == RERANKER else None,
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
            "max_rows": args.max_rows,
            "min_best_score": args.min_best_score,
        },
        "counts": {
            "rows_scored": len(selected_set),
            "rows_passthrough": 0 if args.scored_only else len(rows) - len(selected),
            "pairs_scored": len(pairs),
            "mined_candidates_added": mined_added,
            "excluded_known_positives": excluded_known_positives,
            "dropped_false_negatives": dropped_fn,
            "rows_without_negatives": rows_no_neg,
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
