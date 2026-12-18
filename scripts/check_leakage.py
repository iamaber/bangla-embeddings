#!/usr/bin/env python3
"""Audit staged train and unlabeled sources for exact and near-duplicate eval leakage."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import DATA_DIR, DATA_SOURCES, write_manifest  # noqa: E402
from scripts.generate_banglish_views import STYLES, romanize  # noqa: E402

PUNCT_OR_SYMBOL_RE = re.compile(r"[^\w\s\u0980-\u09ff]", flags=re.UNICODE)
SHINGLE_WORDS = 8
MIN_SHARED_SHINGLES = 3
MIN_CONTAINMENT = 0.80
DEFAULT_REPORT = DATA_DIR / "reports" / "leakage-audit.json"
RETRIEVAL_EVAL_SOURCES = ("miracl-bn-dev", "mrtydi-bn-test", "belebele-bn", "indicqa-bn-eval")
PAIR_EVAL_SOURCES = ("dakshina-bn-test", "banglatlit-bn-test")
ARTICLE_EVAL_SOURCES = ("miracl-bn-dev", "mrtydi-bn-test")


def canonicalize(text: str | None) -> str:
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", text.replace("\u200c", "").replace("\u200d", "")).casefold()
    cleaned = PUNCT_OR_SYMBOL_RE.sub(" ", norm)
    return " ".join(cleaned.split())


def _fold_bengali_vowel_length(canonical_text: str) -> str:
    return canonical_text.replace("ী", "ি").replace("ূ", "ু")


def word_shingles(canonical_text: str, k: int = SHINGLE_WORDS) -> set[str]:
    words = canonical_text.split()
    if len(words) < k:
        return set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


@dataclass(frozen=True)
class EvalItem:
    source: str
    kind: str
    record_id: str
    canonical: str
    shingle_count: int


class EvalDenyIndex:
    def __init__(self) -> None:
        self.items: list[EvalItem] = []
        self.exact_map: dict[str, list[int]] = defaultdict(list)
        self.query_spellings: dict[str, int] = {}
        self.shingle_map: dict[str, list[int]] = defaultdict(list)
        self.held_out_articles: set[str] = set()

    def add(self, source: str, kind: str, record_id: str, text: str) -> None:
        canon = canonicalize(text)
        if not canon:
            return
        shingles = word_shingles(canon)
        idx = len(self.items)
        self.items.append(
            EvalItem(
                source=source,
                kind=kind,
                record_id=record_id,
                canonical=canon,
                shingle_count=len(shingles),
            )
        )
        self.exact_map[canon].append(idx)
        if kind == "query" and re.search(r"[\u0980-\u09ff]", canon):
            self.query_spellings.setdefault(_fold_bengali_vowel_length(canon), idx)
        for sh in shingles:
            self.shingle_map[sh].append(idx)

    def match(self, text: str) -> dict[str, Any] | None:
        canon = canonicalize(text)
        if not canon:
            return None

        exact_hits = self.exact_map.get(canon)
        match_id = (
            exact_hits[0]
            if exact_hits
            else self.query_spellings.get(_fold_bengali_vowel_length(canon))
        )
        if match_id is not None:
            item = self.items[match_id]
            return {
                "match_type": "exact",
                "eval_source": item.source,
                "eval_kind": item.kind,
                "eval_id": item.record_id,
                "containment": 1.0,
                "shared_shingles": item.shingle_count,
            }

        shingles = word_shingles(canon)
        if len(shingles) < MIN_SHARED_SHINGLES:
            return None

        counts: Counter[int] = Counter()
        for sh in shingles:
            for idx in self.shingle_map.get(sh, ()):
                counts[idx] += 1

        best: dict[str, Any] | None = None
        best_score = 0.0
        for idx, shared in counts.items():
            if shared < MIN_SHARED_SHINGLES:
                continue
            item = self.items[idx]
            denom = min(len(shingles), item.shingle_count)
            if denom == 0:
                continue
            containment = shared / denom
            if containment >= MIN_CONTAINMENT and containment > best_score:
                best_score = containment
                best = {
                    "match_type": "shingle",
                    "eval_source": item.source,
                    "eval_kind": item.kind,
                    "eval_id": item.record_id,
                    "containment": round(containment, 4),
                    "shared_shingles": shared,
                }
        return best


def iter_jsonl_or_gz(path: Path) -> Iterable[dict[str, Any]]:
    if path.suffix == ".gz":
        inp = gzip.open(path, "rt", encoding="utf-8")
    else:
        inp = path.open(encoding="utf-8")
    with inp:
        for line in inp:
            if line.strip():
                yield json.loads(line)


def _index_retrieval_eval(
    index: EvalDenyIndex, sources_dir: Path, name: str, *, require_complete: bool
) -> None:
    eval_dir = sources_dir / name
    if not eval_dir.is_dir():
        return
    manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    for row in iter_jsonl_or_gz(eval_dir / "queries.jsonl"):
        index.add(name, "query", row["id"], row["text"])
        for style in STYLES:
            synthetic = romanize(row["text"], style, 0)
            index.add(name, "query_synthetic", f"{row['id']}:{style}", synthetic)
    if (eval_dir / "queries_latn.jsonl").is_file():
        for row in iter_jsonl_or_gz(eval_dir / "queries_latn.jsonl"):
            index.add(name, "query_latn", row["id"], row["text"])

    judged_doc_ids = {row["document_id"] for row in iter_jsonl_or_gz(eval_dir / "qrels.jsonl")}
    judged_articles: set[str] = set()
    if name in ARTICLE_EVAL_SOURCES:
        judged_articles = {doc_id.partition("#")[0] for doc_id in judged_doc_ids}
        index.held_out_articles.update(judged_articles)
    if (eval_dir / "documents.jsonl").is_file():
        doc_path = eval_dir / "documents.jsonl"
    elif "corpus_source" in manifest:
        doc_path = (eval_dir / manifest["corpus_source"] / "documents.jsonl").resolve()
    else:
        return

    remaining_docs = judged_doc_ids.copy() if require_complete else None
    for row in iter_jsonl_or_gz(doc_path):
        doc_id = row["id"]
        if doc_id in judged_doc_ids:
            before = len(index.items)
            index.add(name, "judged_doc", doc_id, row["text"])
            if remaining_docs is not None and len(index.items) > before:
                remaining_docs.discard(doc_id)
        elif name in ARTICLE_EVAL_SOURCES and doc_id.partition("#")[0] in judged_articles:
            index.add(name, "article_passage", doc_id, row["text"])
    if remaining_docs:
        raise ValueError(f"{name}: missing held-out documents: {', '.join(sorted(remaining_docs))}")


def build_eval_index(
    sources_dir: Path = DATA_SOURCES,
    banglatok_dir: Path | None = None,
    *,
    require_complete: bool = False,
) -> EvalDenyIndex:
    index = EvalDenyIndex()
    for name in RETRIEVAL_EVAL_SOURCES:
        _index_retrieval_eval(index, sources_dir, name, require_complete=require_complete)

    for pair_source in PAIR_EVAL_SOURCES:
        pair_path = sources_dir / pair_source / "pairs.jsonl"
        if pair_path.is_file():
            for row in iter_jsonl_or_gz(pair_path):
                index.add(pair_source, "pair_bn", row["id"], row["bn"])
                index.add(pair_source, "pair_banglish", row["id"], row["banglish"])

    if require_complete:
        covered: dict[str, set[str]] = defaultdict(set)
        for item in index.items:
            covered[item.source].add(item.kind)
        required = {name: {"query", "judged_doc"} for name in RETRIEVAL_EVAL_SOURCES}
        required["belebele-bn"].add("query_latn")
        required.update({name: {"pair_bn", "pair_banglish"} for name in PAIR_EVAL_SOURCES})
        missing = [
            f"{name} ({', '.join(sorted(kinds - covered[name]))})"
            for name, kinds in required.items()
            if not kinds <= covered[name]
        ]
        if missing:
            raise ValueError(f"missing held-out evaluation coverage: {', '.join(missing)}")

    if banglatok_dir is not None:
        for split in ("validation", "test"):
            for ext in (".jsonl", ".jsonl.gz"):
                cand = banglatok_dir / "data" / "processed" / f"{split}{ext}"
                if cand.is_file():
                    for i, row in enumerate(iter_jsonl_or_gz(cand), 1):
                        index.add(
                            f"banglatok-{split}",
                            "holdout",
                            str(row.get("id", i)),
                            row["text"],
                        )
                    break
    return index


def index_wands_holdout(
    index: EvalDenyIndex,
    queries: Iterable[dict[str, Any]],
    qrels: Iterable[dict[str, Any]],
    documents: Iterable[dict[str, Any]],
) -> None:
    eval_ids: set[str] = set()
    before = len(index.items)
    for row in queries:
        eval_ids.add(row["id"])
        index.add("wands-en", "query", row["id"], row["text"])
    if len(index.items) == before:
        raise ValueError("wands-en: no indexable held-out queries")

    eval_docs: set[str] = set()
    train_docs: set[str] = set()
    for row in qrels:
        if row["grade"] > 0:
            pool = eval_docs if row["query_id"] in eval_ids else train_docs
            pool.add(row["document_id"])
    eval_docs.difference_update(train_docs)
    for row in documents:
        if row["id"] in eval_docs:
            index.add("wands-en", "eval_only_relevant_doc", row["id"], row["text"])


def audit_records(
    index: EvalDenyIndex, records: Iterable[tuple[str, str, str]], max_examples: int = 10
) -> dict[str, Any]:
    scanned = 0
    exact_hits = 0
    shingle_hits = 0
    by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    by_eval_source: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for bucket, record_id, text in records:
        scanned += 1
        by_bucket[bucket]["scanned"] += 1
        hit = index.match(text)
        if hit is None:
            continue
        if hit["match_type"] == "exact":
            exact_hits += 1
            by_bucket[bucket]["exact"] += 1
        else:
            shingle_hits += 1
            by_bucket[bucket]["shingle"] += 1
        by_eval_source[f"{hit['eval_source']}:{hit['eval_kind']}"] += 1
        if len(examples) < max_examples:
            examples.append(
                {
                    "bucket": bucket,
                    "record_id": record_id,
                    **hit,
                    "text_preview": text[:160],
                }
            )

    return {
        "scanned": scanned,
        "exact_hits": exact_hits,
        "shingle_hits": shingle_hits,
        "total_hits": exact_hits + shingle_hits,
        "buckets": {k: dict(v) for k, v in sorted(by_bucket.items())},
        "by_eval_target": dict(by_eval_source),
        "examples": examples,
    }


def _iter_source_records(sources_dir: Path, rel_name: str) -> Iterable[tuple[str, str, str]]:
    src_dir = sources_dir / rel_name
    if rel_name == "miracl-bn-train":
        for row in iter_jsonl_or_gz(src_dir / "queries.jsonl"):
            yield ("query", row["id"], row["text"])
        judged_ids = {row["document_id"] for row in iter_jsonl_or_gz(src_dir / "qrels.jsonl")}
        manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        doc_path = (src_dir / manifest["corpus_source"] / "documents.jsonl").resolve()
        for row in iter_jsonl_or_gz(doc_path):
            if row["id"] in judged_ids:
                yield ("judged_doc", row["id"], row["text"])
        return

    if (src_dir / "documents.jsonl").is_file():
        for row in iter_jsonl_or_gz(src_dir / "documents.jsonl"):
            yield ("document", row["id"], row["text"])
    if (src_dir / "transcripts.jsonl").is_file():
        for row in iter_jsonl_or_gz(src_dir / "transcripts.jsonl"):
            yield ("transcript", row["id"], row["text"])
    if (src_dir / "reviews.jsonl").is_file():
        for row in iter_jsonl_or_gz(src_dir / "reviews.jsonl"):
            yield ("review", row["id"], row["text"])
    if (src_dir / "pairs.jsonl").is_file():
        for row in iter_jsonl_or_gz(src_dir / "pairs.jsonl"):
            if "bn" in row:
                yield ("pair_bn", row["id"], row["bn"])
                other_key = "banglish" if "banglish" in row else "en"
                yield (f"pair_{other_key}", row["id"], row[other_key])
            elif "query" in row and "text" in row:
                yield ("pair_query", row["id"], row["query"])
                yield ("pair_text", row["id"], row["text"])
                title = row.get("title")
                if isinstance(title, str) and title.strip():
                    yield ("pair_titled_text", row["id"], f"{title.strip()} | {row['text']}")
            else:
                raise ValueError(
                    f"{src_dir / 'pairs.jsonl'}: expected bn+(en|banglish) or query+text"
                )
    if (src_dir / "items.jsonl").is_file():
        for row in iter_jsonl_or_gz(src_dir / "items.jsonl"):
            yield ("item_query", row["id"], row["query"])
            title = row.get("title")
            clean_title = title.strip() if isinstance(title, str) and title.strip() else ""
            for idx, passage in enumerate(row.get("passages", ())):
                pid = f"{row['id']}#{idx}"
                yield ("item_passage", pid, passage)
                if clean_title:
                    yield ("item_titled_passage", pid, f"{clean_title} | {passage}")
    if (src_dir / "queries.jsonl").is_file():
        for row in iter_jsonl_or_gz(src_dir / "queries.jsonl"):
            yield ("query", row["id"], row["text"])


def run_audit(
    sources_dir: Path = DATA_SOURCES,
    banglatok_dir: Path | None = None,
    report_path: Path = DEFAULT_REPORT,
) -> dict[str, Any]:
    index = build_eval_index(sources_dir=sources_dir, banglatok_dir=banglatok_dir)
    train_candidates = [
        "miracl-bn-train",
        "dakshina-bn-dev",
        "banglatok-reuse/wikipedia-bn",
        "banglatok-reuse/tatoeba-bn-en",
        "openslr53-bn",
        "ecomreviews-bd",
        "wands-en",
        "esci-en",
        "swim-ir-bn",
        "tydiqa-bn",
    ]
    results: dict[str, Any] = {}
    for rel_name in train_candidates:
        if not (sources_dir / rel_name).is_dir():
            continue
        res = audit_records(index, _iter_source_records(sources_dir, rel_name))
        results[rel_name] = res
        print(
            f"{rel_name:30s} | scanned={res['scanned']:7d} | exact={res['exact_hits']:5d} | "
            f"shingle={res['shingle_hits']:5d} | buckets={res['buckets']}"
        )

    payload = {
        "eval_items_indexed": len(index.items),
        "unique_eval_shingles": len(index.shingle_map),
        "sources": results,
    }
    write_manifest(report_path, payload)
    print(f"Wrote leakage audit report -> {report_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--banglatok-dir",
        type=Path,
        default=None,
        help="Optional path to banglatok checkout to include frozen-v1 val/test in deny index.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    run_audit(sources_dir=DATA_SOURCES, banglatok_dir=args.banglatok_dir, report_path=args.out)


if __name__ == "__main__":
    main()
