#!/usr/bin/env python3
"""Stage TyDi QA Bengali (primary task, train) and build eval-clean contrastive rows for KD scoring.

Stages the Bengali rows of the pinned ``google-research-datasets/tydiqa`` ``primary_task`` train
shards under ``data/sources/tydiqa-bn/`` (question, title and byte-offset-extracted passage
candidates) and writes rows in the ``contrastive_train.jsonl`` schema: the annotated answer
passage as positive and up to seven other passages of the same article, nearest first, as
negatives (``source='tydiqa-bn-train'``, ``lang='bn'``) for ``scripts.score_reranker``. Because
TyDi QA train overlaps 100% of MIRACL dev queries, rows must be filtered through held-out article
titles and ``EvalDenyIndex`` (on both ``title | body`` and raw passage body) before training. The
dev split is never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.check_leakage import (  # noqa: E402
    ARTICLE_EVAL_SOURCES,
    build_eval_index,
    canonicalize,
)
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

REPO_ID = "google-research-datasets/tydiqa"
REVISION = "da78f23f9119363459acbaf46bf89426ff26c259"  # HF card: license apache-2.0
CARD_URL = f"https://huggingface.co/datasets/{REPO_ID}/blob/{REVISION}/README.md"
# LFS sha256 of each pinned train shard (from the HF tree API at REVISION), in shard order.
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
COLUMNS = [
    "question_text",
    "document_title",
    "document_url",
    "language",
    "document_plaintext",
    "passage_answer_candidates",
    "annotations",
]
LICENSE = "Apache-2.0"
SOURCE = "tydiqa-bn-train"
STAGE_DIR = DATA_SOURCES / "tydiqa-bn"
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "kd-r1" / "contrastive_tydi.jsonl"
DEFAULT_EXISTING = (
    DATA_DIR / "prepared" / "hillclimb-v5-clean" / "contrastive_train.jsonl",
    DATA_DIR / "prepared" / "kd-r1" / "contrastive_swim.jsonl",
)
MAX_NEGATIVES = 7
NEGATIVE_MIN_CHARS = 40
NEGATIVE_MAX_CHARS = 1800
DOC_ID = re.compile(r'^\{"id":\s*"(\d+)#')

Deny = Callable[[str], str | None]


def log(message: str) -> None:
    print(f"[fetch_tydiqa_bn] {message}", flush=True)


def extract_passages(plaintext: str, starts: Iterable[int], ends: Iterable[int]) -> list[str]:
    """Slice passage candidates out of ``plaintext`` by UTF-8 byte offsets, normalized."""
    data = plaintext.encode("utf-8")
    return [
        normalized(data[start:end].decode("utf-8", errors="replace"))
        for start, end in zip(starts, ends, strict=True)
    ]


def answer_index(annotations: list[int], n_passages: int) -> int | None:
    """Majority annotated passage index (lowest index on ties); None if no passage answer."""
    votes = Counter(i for i in annotations if 0 <= i < n_passages)
    if not votes:
        return None
    return max(votes, key=lambda i: (votes[i], -i))


def build_row(item: dict[str, Any], deny: Deny) -> tuple[dict[str, Any] | None, Counter[str]]:
    """Build one contrastive row from a staged TyDi item.

    ``deny(text)`` returns an eval-source label when ``text`` leaks held-out data. Returns
    ``(None, stats)`` when the item has no usable positive or its positive is denied; negatives
    that are denied are dropped individually and counted in ``stats``.
    """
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
    positive = f"{title} | {passages[answer]}"
    hit = deny(positive) or deny(passages[answer])
    if hit is not None:
        stats[f"deny_positive:{hit}"] += 1
        return None, stats

    answered = {i for i in item["passage_annotations"] if i >= 0}
    seen = {canonicalize(passages[answer])}
    negatives: list[str] = []
    order = sorted(
        (j for j in range(len(passages)) if j not in answered),
        key=lambda j: (abs(j - answer), j),
    )
    for j in order:
        if len(negatives) == MAX_NEGATIVES:
            break
        text = passages[j]
        if not NEGATIVE_MIN_CHARS <= len(text) <= NEGATIVE_MAX_CHARS:
            stats["negative_length"] += 1
            continue
        key = canonicalize(text)
        if key in seen:
            stats["negative_duplicate"] += 1
            continue
        seen.add(key)
        negative = f"{title} | {text}"
        hit = deny(negative) or deny(text)
        if hit is not None:
            stats[f"deny_negative:{hit}"] += 1
            continue
        negatives.append(negative)

    row = {
        "id": f"{SOURCE}:{item['id']}",
        "query": item["query"],
        "positive": positive,
        "negatives": negatives,
        "lang": "bn",
        "source": SOURCE,
        "title": title,
        "document_url": item["url"],
        "answer_passage_index": answer,
    }
    return row, stats


def _item_id(query: str, url: str) -> str:
    return hashlib.sha256(f"{url}\n{query}".encode()).hexdigest()[:16]


def stage() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download the pinned train shards, verify sha256, and stage Bengali items."""
    items: list[dict[str, Any]] = []
    inputs: list[dict[str, str]] = []
    ids: set[str] = set()
    duplicate_items = 0
    for name, expected in SHARDS.items():
        path = Path(hf_hub_download(REPO_ID, name, repo_type="dataset", revision=REVISION))
        digest = sha256_file(path)
        if digest != expected:
            raise ValueError(f"{name}: sha256 {digest} != pinned {expected}")
        inputs.append(
            {
                "url": f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{name}",
                "revision": REVISION,
                "sha256": digest,
            }
        )
        table = pq.read_table(path, columns=COLUMNS, filters=[("language", "=", "bengali")])
        for raw in table.to_pylist():
            candidates = raw["passage_answer_candidates"]
            query, url = normalized(raw["question_text"]), raw["document_url"]
            item_id = _item_id(query, url)
            if item_id in ids:
                duplicate_items += 1
                continue
            ids.add(item_id)
            items.append(
                {
                    "id": item_id,
                    "query": query,
                    "title": normalized(raw["document_title"]),
                    "url": url,
                    "passage_annotations": raw["annotations"]["passage_answer_candidate_index"],
                    "passages": extract_passages(
                        raw["document_plaintext"],
                        candidates["plaintext_start_byte"],
                        candidates["plaintext_end_byte"],
                    ),
                }
            )
        log(f"{name}: {len(items)} Bengali items so far")
    files = {"items.jsonl": write_jsonl(STAGE_DIR / "items.jsonl", items)}
    manifest: dict[str, Any] = {
        "source": "TyDi QA Bengali (primary task, train split)",
        "source_url": f"https://huggingface.co/datasets/{REPO_ID}",
        "card_url": CARD_URL,
        "license": LICENSE,
        "attribution": (
            "Clark et al., TyDi QA: A Benchmark for Information-Seeking Question Answering in "
            "Typologically Diverse Languages, TACL 2020."
        ),
        "use": "Human Bengali questions with annotated Wikipedia answer passages for KD training.",
        "split": "train",
        "inputs": inputs,
        "limitations": [
            (
                "Dev split is not read; train split overlaps MIRACL dev queries and must always "
                "be filtered through held-out article titles and EvalDenyIndex."
            ),
            "Passages are byte-offset slices of document_plaintext, NFC + whitespace normalized.",
            "Item id is sha256(document_url + newline + question)[:16]; HF rows carry no id.",
        ],
        "files": files,
        "duplicate_raw_items_skipped": duplicate_items,
    }
    write_manifest(STAGE_DIR / "manifest.json", manifest)
    log(f"staged {len(items)} items under {STAGE_DIR}")
    return items, manifest


def held_out_titles(sources_dir: Path, articles: set[str]) -> tuple[set[str], int]:
    """Canonical titles of held-out article ids, read from the eval corpora ('title | text')."""
    titles: set[str] = set()
    mapped: set[str] = set()
    paths: set[Path] = set()
    for name in ARTICLE_EVAL_SOURCES:
        eval_dir = sources_dir / name
        manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
        if (eval_dir / "documents.jsonl").is_file():
            paths.add(eval_dir / "documents.jsonl")
        else:
            paths.add((eval_dir / manifest["corpus_source"] / "documents.jsonl").resolve())
    for path in sorted(paths):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                match = DOC_ID.match(line)
                if match is None or match.group(1) not in articles:
                    continue
                row = json.loads(line)
                title = canonicalize(row["text"].partition(" | ")[0])
                if title:
                    titles.add(title)
                    mapped.add(match.group(1))
    return titles, len(mapped)


def load_existing_queries(paths: Iterable[Path]) -> dict[str, str]:
    """Canonical query -> source of the first existing training row with that query."""
    seen: dict[str, str] = {}
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    seen.setdefault(canonicalize(row["query"]), row.get("source", path.name))
    return seen


def build_rows(
    items: list[dict[str, Any]],
    *,
    existing: Iterable[Path],
    sources_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter, build and dedupe rows; return rows and a report of step counts and hits."""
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
    query_ok: list[dict[str, Any]] = []
    for item in items:
        hit = deny(item["query"])
        if hit is None:
            query_ok.append(item)
        else:
            deny_hits[f"query:{hit}"] += 1
    items = keep("eval_deny_query", query_ok)

    built: list[dict[str, Any]] = []
    row_stats: Counter[str] = Counter()
    for item in items:
        row, stats = build_row(item, deny)
        row_stats.update(stats)
        if row is not None:
            built.append(row)
    for key, value in row_stats.items():
        if key.startswith(("deny_positive:", "deny_negative:")):
            deny_hits[key.replace("deny_", "", 1)] += value
    rows = keep("positive_and_eval_deny_positive", built)

    existing_overlap: Counter[str] = Counter()
    fresh: list[dict[str, Any]] = []
    for row in rows:
        source = seen_queries.get(canonicalize(row["query"]))
        if source is None:
            fresh.append(row)
        else:
            existing_overlap[source] += 1
    rows = keep("existing_train_query", fresh)

    unique: list[dict[str, Any]] = []
    query_keys: set[str] = set()
    passage_keys: set[str] = set()
    for row in rows:
        query_key, passage_key = canonicalize(row["query"]), canonicalize(row["positive"])
        if query_key not in query_keys and passage_key not in passage_keys:
            query_keys.add(query_key)
            passage_keys.add(passage_key)
            unique.append(row)
    rows = keep("dedupe_query_and_passage", unique)

    report = {
        "counts": counts,
        "row_build_drops": {
            k: v for k, v in sorted(row_stats.items()) if not k.startswith("deny_")
        },
        "eval_deny_hits": dict(deny_hits.most_common()),
        "existing_query_overlap_by_source": dict(existing_overlap.most_common()),
        "negatives_per_row": dict(sorted(Counter(len(r["negatives"]) for r in rows).items())),
        "positives_over_1800_chars": sum(len(r["positive"]) > NEGATIVE_MAX_CHARS for r in rows),
        "held_out_titles": {
            "held_out_articles": len(index.held_out_articles),
            "articles_with_title": mapped,
            "distinct_titles": len(titles),
        },
    }
    return rows, report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--existing", type=Path, nargs="+", default=list(DEFAULT_EXISTING), help="dedupe queries"
    )
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    args = parser.parse_args(argv)

    items, source_manifest = stage()
    rows, report = build_rows(items, existing=args.existing, sources_dir=args.sources_dir)
    written = write_jsonl(args.output, rows)
    write_manifest(
        args.output.with_name(f"{args.output.stem}.manifest.json"),
        {
            "stage": "tydiqa_bn_contrastive",
            "source": SOURCE,
            "license": LICENSE,
            "card_url": CARD_URL,
            "revision": REVISION,
            "source_manifest": {
                "path": str(STAGE_DIR / "manifest.json"),
                "sha256": sha256_file(STAGE_DIR / "manifest.json"),
            },
            "inputs": source_manifest["inputs"],
            "existing_queries": [
                {"path": str(path), "sha256": sha256_file(path)} for path in args.existing
            ],
            "filters": {
                "passage_answer": "any annotation has passage_answer_candidate_index >= 0; "
                "positive = majority-voted passage (lowest index on ties)",
                "held_out_title": "document_title canonically equals a title of a MIRACL-dev / "
                "Mr. TyDi-test judged article (ids mapped to titles via the eval corpora)",
                "eval_deny": "check_leakage.build_eval_index(require_complete=True).match on "
                "query and '<title> | <passage>' positive (row dropped) and negatives (negative "
                "dropped)",
                "negatives": f"up to {MAX_NEGATIVES} non-answer passages of the same article, "
                f"{NEGATIVE_MIN_CHARS}-{NEGATIVE_MAX_CHARS} chars, nearest the answer first, "
                "canonical-deduped",
                "existing_train_query": "canonical query not in --existing files",
                "dedupe": "canonical query and canonical positive, first in shard order",
            },
            **report,
            "files": {args.output.name: written},
        },
    )
    log(f"wrote {written['records']} rows to {args.output}")


if __name__ == "__main__":
    main()
