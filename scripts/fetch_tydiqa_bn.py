#!/usr/bin/env python3
"""Stage TyDi QA Bengali (primary task, train) and build eval-clean contrastive rows for KD."""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.check_leakage import (  # noqa: E402
    ARTICLE_EVAL_SOURCES,
    build_eval_index,
    canonicalize,
)
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    hf_input_entry,
    iter_jsonl,
    normalized,
    read_json,
    sha256_file,
    write_jsonl,
    write_manifest,
)

REPO_ID = "google-research-datasets/tydiqa"
REVISION = "da78f23f9119363459acbaf46bf89426ff26c259"
CARD_URL = f"https://huggingface.co/datasets/{REPO_ID}/blob/{REVISION}/README.md"
SHARD_SHA256 = (
    "700742a20446def778bc9a0cbc3b352767e6744a5095cade74916aa4bec8545f",
    "669ea731c5beac5e25ce13a05473ff8b5002e2c7cfbbc28384d7a0a8732666c6",
    "e044ed9f7998869c0eb4166f3dcf319f9723021c040a035cdf073f8889c33e30",
    "1a0ab58b585872d023beb40b31c24a042674ccb138fb89553a7b6a58e71c99c1",
    "7bf5aee844705343ba65b277966c66fe134b78c265f813975d796033ba78ba6a",
    "7a56b52b3edcfa23b2c416f88b65722571b80ec74f5268ad3f32d7f3eb913c00",
    "0267fb184abc39c0425b021ac448238af819ae1d07b1f24d632cea9edbd25efd",
    "67b81b4c366631c672c17cb3309338b7ed5e10acad334a109ce2c9e9086e0275",
    "e8c9301416094e8f828a32cd3c50ddede5ce0530d2782aeaf38d265d047e85ac",
    "b946277ab62d31073d73320d8dcf753462d9d9af9eb3d21f3fe69285ddf1ed94",
    "dca1aa4b9891b8ca927e93358f3db928c18fd195c5406644506c9df9f01a0938",
    "572162a06b6390dbfe94889cdb984dddaf2105ce140f12619a766da7c23bf6d4",
)
SHARDS = {
    f"primary_task/train-{i:05d}-of-{len(SHARD_SHA256):05d}.parquet": sha
    for i, sha in enumerate(SHARD_SHA256)
}
COLUMNS = (
    "question_text document_title document_url language document_plaintext "
    "passage_answer_candidates annotations"
).split()
LICENSE = "Apache-2.0"
SOURCE = "tydiqa-bn-train"
STAGE_DIR = DATA_SOURCES / "tydiqa-bn"
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "kd-r1" / "contrastive_tydi.jsonl"
DEFAULT_EXISTING = (
    DATA_DIR / "prepared" / "hillclimb-v5-clean" / "contrastive_train.jsonl",
    DATA_DIR / "prepared" / "kd-r1" / "contrastive_swim.jsonl",
)
MAX_NEGATIVES = 7
NEGATIVE_MIN_CHARS, NEGATIVE_MAX_CHARS = 40, 1800
Deny = Callable[[str], str | None]


def log(message: str) -> None:
    print(f"[fetch_tydiqa_bn] {message}", flush=True)


def extract_passages(plaintext: str, starts: Iterable[int], ends: Iterable[int]) -> list[str]:
    data = plaintext.encode("utf-8")
    return [
        normalized(data[s:e].decode("utf-8", errors="replace"))
        for s, e in zip(starts, ends, strict=True)
    ]


def answer_index(annotations: list[int], n_passages: int) -> int | None:
    votes = Counter(i for i in annotations if 0 <= i < n_passages)
    return max(votes, key=lambda i: (votes[i], -i)) if votes else None


def build_row(item: dict[str, Any], deny: Deny) -> tuple[dict[str, Any] | None, Counter[str]]:
    stats: Counter[str] = Counter()
    passages: list[str] = item["passages"]
    answer = answer_index(item["passage_annotations"], len(passages))
    if answer is None:
        stats["no_passage_answer"] += 1
        return None, stats
    if not passages[answer]:
        stats["empty_positive"] += 1
        return None, stats
    title = item["title"]
    positive = f"{title} | {passages[answer]}" if title else passages[answer]
    if (hit := deny(positive) or deny(passages[answer])) is not None:
        stats[f"deny_positive:{hit}"] += 1
        return None, stats

    answered = {i for i in item["passage_annotations"] if i >= 0}
    seen = {canonicalize(passages[answer])}
    negatives: list[str] = []
    for j in sorted(
        (j for j in range(len(passages)) if j not in answered), key=lambda j: (abs(j - answer), j)
    ):
        if len(negatives) == MAX_NEGATIVES:
            break
        text = passages[j]
        if not NEGATIVE_MIN_CHARS <= len(text) <= NEGATIVE_MAX_CHARS:
            stats["negative_length"] += 1
            continue
        if (key := canonicalize(text)) in seen:
            stats["negative_duplicate"] += 1
            continue
        seen.add(key)
        negative = f"{title} | {text}" if title else text
        if (hit := deny(negative) or deny(text)) is not None:
            stats[f"deny_negative:{hit}"] += 1
            continue
        negatives.append(negative)

    return {
        "id": f"{SOURCE}:{item['id']}",
        "query": item["query"],
        "positive": positive,
        "negatives": negatives,
        "lang": "bn",
        "source": SOURCE,
        "title": title,
        "document_url": item["url"],
        "answer_passage_index": answer,
    }, stats


def stage(sources_dir: Path = DATA_SOURCES) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    items, inputs, ids = [], [], set()
    duplicate_items = 0
    for name, expected in SHARDS.items():
        path = Path(hf_hub_download(REPO_ID, name, repo_type="dataset", revision=REVISION))
        if (digest := sha256_file(path)) != expected:
            raise ValueError(f"{name}: sha256 {digest} != pinned {expected}")
        inputs.append(hf_input_entry(REPO_ID, REVISION, name, digest))
        table = pq.read_table(path, columns=COLUMNS, filters=[("language", "=", "bengali")])
        for raw in table.to_pylist():
            query, url = normalized(raw["question_text"]), raw["document_url"]
            item_id = hashlib.sha256(f"{url}\n{query}".encode()).hexdigest()[:16]
            if item_id in ids:
                duplicate_items += 1
                continue
            ids.add(item_id)
            cands = raw["passage_answer_candidates"]
            items.append(
                {
                    "id": item_id,
                    "query": query,
                    "title": normalized(raw["document_title"]),
                    "url": url,
                    "passage_annotations": raw["annotations"]["passage_answer_candidate_index"],
                    "passages": extract_passages(
                        raw["document_plaintext"],
                        cands["plaintext_start_byte"],
                        cands["plaintext_end_byte"],
                    ),
                }
            )
        log(f"{name}: {len(items)} Bengali items so far")
    stage_dir = sources_dir / "tydiqa-bn"
    manifest: dict[str, Any] = {
        "source": "TyDi QA Bengali (primary task, train split)",
        "source_url": f"https://huggingface.co/datasets/{REPO_ID}",
        "card_url": CARD_URL,
        "license": LICENSE,
        "attribution": "Clark et al., TyDi QA, TACL 2020.",
        "use": "Human Bengali questions with annotated Wikipedia passages for KD training.",
        "split": "train",
        "inputs": inputs,
        "files": {"items.jsonl": write_jsonl(stage_dir / "items.jsonl", items)},
        "duplicate_raw_items_skipped": duplicate_items,
    }
    write_manifest(stage_dir / "manifest.json", manifest)
    log(f"staged {len(items)} items under {stage_dir}")
    return items, manifest


def held_out_titles(sources_dir: Path, articles: set[str]) -> tuple[set[str], int]:
    """Canonical titles of held-out article IDs read from eval corpora."""
    titles, mapped, paths = set(), set(), set()
    for name in ARTICLE_EVAL_SOURCES:
        eval_dir = sources_dir / name
        doc_path = eval_dir / "documents.jsonl"
        if not doc_path.is_file():
            doc_path = (
                eval_dir
                / read_json(eval_dir / "manifest.json")["corpus_source"]
                / "documents.jsonl"
            ).resolve()
        paths.add(doc_path)
    for path in sorted(paths):
        for row in iter_jsonl(path):
            art = str(row.get("id", "")).partition("#")[0]
            if art not in articles:
                continue
            raw_title = row.get("title")
            if not raw_title and " | " in str(row.get("text", "")):
                raw_title = str(row["text"]).partition(" | ")[0]
            if title := canonicalize(raw_title):
                titles.add(title)
                mapped.add(art)
    if articles and not mapped:
        raise ValueError("failed to map any held-out article IDs to corpus titles")
    return titles, len(mapped)


def load_existing_queries(paths: Iterable[Path]) -> dict[str, str]:
    seen: dict[str, str] = {}
    for path in paths:
        for row in iter_jsonl(path):
            seen.setdefault(canonicalize(row["query"]), row.get("source", path.name))
    return seen


def build_rows(
    items: list[dict[str, Any]], *, existing: Iterable[Path], sources_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    index = build_eval_index(sources_dir, require_complete=True)
    if not index.held_out_articles:
        raise SystemExit("eval index has no held-out articles; refusing to build unaudited rows")
    titles, mapped = held_out_titles(sources_dir, index.held_out_articles)
    log(f"held-out titles: {len(titles)} from {mapped}/{len(index.held_out_articles)} articles")
    seen_queries = load_existing_queries(existing)
    counts: dict[str, int] = {"raw": len(items)}
    deny_hits: Counter[str] = Counter()

    def keep(name: str, survivors: list[Any]) -> list[Any]:
        counts[f"after_{name}"] = len(survivors)
        log(f"after_{name}: {len(survivors)}")
        return survivors

    def deny(text: str) -> str | None:
        hit = index.match(text)
        return None if hit is None else f"{hit['eval_source']}:{hit['eval_kind']}"

    items = keep(
        "passage_answer",
        [
            i
            for i in items
            if answer_index(i["passage_annotations"], len(i["passages"])) is not None
        ],
    )
    items = keep("held_out_title", [i for i in items if canonicalize(i["title"]) not in titles])
    items = keep(
        "eval_deny_query",
        [
            i
            for i in items
            if (hit := deny(i["query"])) is None or deny_hits.update([f"query:{hit}"])
        ],
    )

    built, row_stats = [], Counter()
    for item in items:
        row, stats = build_row(item, deny)
        row_stats.update(stats)
        if row is not None:
            built.append(row)
    deny_hits.update(
        {
            k.removeprefix("deny_"): v
            for k, v in row_stats.items()
            if k.startswith(("deny_positive:", "deny_negative:"))
        }
    )
    rows = keep("positive_and_eval_deny_positive", built)

    overlap: Counter[str] = Counter()
    rows = keep(
        "existing_train_query",
        [
            r
            for r in rows
            if (src := seen_queries.get(canonicalize(r["query"]))) is None or overlap.update([src])
        ],
    )

    unique, q_keys, p_keys = [], set(), set()
    for row in rows:
        qk, pk = canonicalize(row["query"]), canonicalize(row["positive"])
        if qk not in q_keys and pk not in p_keys:
            q_keys.add(qk)
            p_keys.add(pk)
            unique.append(row)
    rows = keep("dedupe_query_and_passage", unique)

    return rows, {
        "counts": counts,
        "row_build_drops": {
            k: v for k, v in sorted(row_stats.items()) if not k.startswith("deny_")
        },
        "eval_deny_hits": dict(deny_hits.most_common()),
        "existing_query_overlap_by_source": dict(overlap.most_common()),
        "negatives_per_row": dict(sorted(Counter(len(r["negatives"]) for r in rows).items())),
        "positives_over_1800_chars": sum(len(r["positive"]) > NEGATIVE_MAX_CHARS for r in rows),
        "held_out_titles": {
            "held_out_articles": len(index.held_out_articles),
            "articles_with_title": mapped,
            "distinct_titles": len(titles),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--existing", type=Path, nargs="+", default=list(DEFAULT_EXISTING))
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    args = parser.parse_args(argv)

    items, source_manifest = stage(args.sources_dir)
    rows, report = build_rows(items, existing=args.existing, sources_dir=args.sources_dir)
    written = write_jsonl(args.output, rows)

    def _ref(p: Path) -> dict[str, str]:
        return {"path": str(p), "sha256": sha256_file(p)}

    write_manifest(
        args.output.with_name(f"{args.output.stem}.manifest.json"),
        {
            "stage": "tydiqa_bn_contrastive",
            "source": SOURCE,
            "license": LICENSE,
            "card_url": CARD_URL,
            "revision": REVISION,
            "source_manifest": _ref(args.sources_dir / "tydiqa-bn" / "manifest.json"),
            "inputs": source_manifest["inputs"],
            "existing_queries": [_ref(p) for p in args.existing],
            **report,
            "files": {args.output.name: written},
        },
    )
    log(f"wrote {written['records']} rows to {args.output}")


if __name__ == "__main__":
    main()
