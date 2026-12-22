#!/usr/bin/env python3
"""Audit staged train and unlabeled sources for exact and near-duplicate eval leakage."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (  # noqa: E402
    BENGALI_RE,
    DATA_DIR,
    DATA_SOURCES,
    iter_jsonl_or_gz,
    read_json,
    write_manifest,
)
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
    return " ".join(PUNCT_OR_SYMBOL_RE.sub(" ", norm).split())


def text_digest(text: str) -> bytes:
    return hashlib.blake2b(canonicalize(text).encode("utf-8"), digest_size=16).digest()


def load_wands_exact(sources_dir: Path) -> set[bytes]:
    wands_dir = sources_dir / "wands-en"
    return {
        text_digest(str(row["text"]))
        for fn in ("documents.jsonl", "queries.jsonl")
        if (wands_dir / fn).is_file()
        for row in iter_jsonl_or_gz(wands_dir / fn)
    }


def _fold_bengali_vowel_length(canonical_text: str) -> str:
    return canonical_text.replace("ী", "ি").replace("ূ", "ু")


def word_shingles(canonical_text: str, k: int = SHINGLE_WORDS) -> set[str]:
    words = canonical_text.split()
    return (
        {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}
        if len(words) >= k
        else set()
    )


@dataclass(frozen=True)
class EvalItem:
    source: str
    kind: str
    record_id: str
    canonical: str
    shingle_count: int


def _hit(match_type: str, item: EvalItem, containment: float, shared: int) -> dict[str, Any]:
    return {
        "match_type": match_type,
        "eval_source": item.source,
        "eval_kind": item.kind,
        "eval_id": item.record_id,
        "containment": containment,
        "shared_shingles": shared,
    }


class EvalDenyIndex:
    def __init__(self) -> None:
        self.items: list[EvalItem] = []
        self.exact_map: dict[str, list[int]] = defaultdict(list)
        self.query_spellings: dict[str, int] = {}
        self.shingle_map: dict[str, list[int]] = defaultdict(list)
        self.held_out_articles: set[str] = set()

    def add(self, source: str, kind: str, record_id: str, text: str) -> None:
        if not (canon := canonicalize(text)):
            return
        shingles = word_shingles(canon)
        idx = len(self.items)
        self.items.append(EvalItem(source, kind, record_id, canon, len(shingles)))
        self.exact_map[canon].append(idx)
        if kind == "query" and BENGALI_RE.search(canon):
            self.query_spellings.setdefault(_fold_bengali_vowel_length(canon), idx)
        for sh in shingles:
            self.shingle_map[sh].append(idx)

    def match(self, text: str) -> dict[str, Any] | None:
        if not (canon := canonicalize(text)):
            return None
        exact_hits = self.exact_map.get(canon)
        match_id = (
            exact_hits[0]
            if exact_hits
            else self.query_spellings.get(_fold_bengali_vowel_length(canon))
        )
        if match_id is not None:
            item = self.items[match_id]
            return _hit("exact", item, 1.0, item.shingle_count)
        shingles = word_shingles(canon)
        if len(shingles) < MIN_SHARED_SHINGLES:
            return None
        counts = Counter(idx for sh in shingles for idx in self.shingle_map.get(sh, ()))
        best, best_score = None, 0.0
        for idx, shared in counts.items():
            if shared < MIN_SHARED_SHINGLES:
                continue
            item = self.items[idx]
            denom = min(len(shingles), item.shingle_count)
            containment = shared / denom if denom else 0.0
            if containment >= MIN_CONTAINMENT and containment > best_score:
                best_score, best = containment, _hit("shingle", item, round(containment, 4), shared)
        return best


def _safe_corpus_docs(src_dir: Path, corpus_rel: str, sources_dir: Path) -> Path:
    doc_path = (src_dir / corpus_rel / "documents.jsonl").resolve()
    if not doc_path.is_relative_to(sources_dir.resolve()):
        raise ValueError(f"{src_dir}: corpus_source escapes {sources_dir}")
    return doc_path


def _index_retrieval_eval(
    index: EvalDenyIndex, sources_dir: Path, name: str, *, require_complete: bool
) -> None:
    eval_dir = sources_dir / name
    if not eval_dir.is_dir():
        return
    manifest = read_json(eval_dir / "manifest.json")
    for row in iter_jsonl_or_gz(eval_dir / "queries.jsonl"):
        index.add(name, "query", row["id"], row["text"])
        for style in STYLES:
            index.add(
                name, "query_synthetic", f"{row['id']}:{style}", romanize(row["text"], style, 0)
            )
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
        doc_path = _safe_corpus_docs(eval_dir, manifest["corpus_source"], sources_dir)
    else:
        return

    remaining = judged_doc_ids.copy() if require_complete else None
    for row in iter_jsonl_or_gz(doc_path):
        doc_id = row["id"]
        if doc_id in judged_doc_ids:
            before = len(index.items)
            index.add(name, "judged_doc", doc_id, row["text"])
            if remaining is not None and len(index.items) > before:
                remaining.discard(doc_id)
        elif name in ARTICLE_EVAL_SOURCES and doc_id.partition("#")[0] in judged_articles:
            index.add(name, "article_passage", doc_id, row["text"])
    if remaining:
        raise ValueError(f"{name}: missing held-out documents: {', '.join(sorted(remaining))}")


def build_eval_index(
    sources_dir: Path = DATA_SOURCES, *, require_complete: bool = False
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
            (eval_docs if row["query_id"] in eval_ids else train_docs).add(row["document_id"])
    eval_docs -= train_docs
    for row in documents:
        if row["id"] in eval_docs:
            index.add("wands-en", "eval_only_relevant_doc", row["id"], row["text"])


def load_eval_index_with_wands(sources_dir: Path, wands_eval_queries: Path) -> EvalDenyIndex:
    """Build complete eval deny index plus the WANDS eval holdout."""
    index = build_eval_index(sources_dir, require_complete=True)
    wands = sources_dir / "wands-en"
    index_wands_holdout(
        index,
        iter_jsonl_or_gz(wands_eval_queries),
        iter_jsonl_or_gz(wands / "qrels.jsonl"),
        iter_jsonl_or_gz(wands / "documents.jsonl"),
    )
    return index


def audit_records(
    index: EvalDenyIndex, records: Iterable[tuple[str, str, str]], max_examples: int = 10
) -> dict[str, Any]:
    scanned = exact_hits = shingle_hits = 0
    by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    by_eval_source: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for bucket, record_id, text in records:
        scanned += 1
        by_bucket[bucket]["scanned"] += 1
        hit = index.match(text)
        if hit is None:
            continue
        is_exact = hit["match_type"] == "exact"
        exact_hits += int(is_exact)
        shingle_hits += int(not is_exact)
        by_bucket[bucket]["exact" if is_exact else "shingle"] += 1
        by_eval_source[f"{hit['eval_source']}:{hit['eval_kind']}"] += 1
        if len(examples) < max_examples:
            examples.append(
                {"bucket": bucket, "record_id": record_id, **hit, "text_preview": text[:160]}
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
        doc_path = _safe_corpus_docs(
            src_dir, read_json(src_dir / "manifest.json")["corpus_source"], sources_dir
        )
        for row in iter_jsonl_or_gz(doc_path):
            if row["id"] in judged_ids:
                yield ("judged_doc", row["id"], row["text"])
        return

    for filename, bucket in (
        ("documents.jsonl", "document"),
        ("transcripts.jsonl", "transcript"),
        ("reviews.jsonl", "review"),
        ("queries.jsonl", "query"),
    ):
        if (path := src_dir / filename).is_file():
            for row in iter_jsonl_or_gz(path):
                yield (bucket, row["id"], row["text"])
    if (pairs_path := src_dir / "pairs.jsonl").is_file():
        for row in iter_jsonl_or_gz(pairs_path):
            if "bn" in row:
                yield ("pair_bn", row["id"], row["bn"])
                other = "banglish" if "banglish" in row else "en"
                yield (f"pair_{other}", row["id"], row[other])
            elif "query" in row and "text" in row:
                yield ("pair_query", row["id"], row["query"])
                yield ("pair_text", row["id"], row["text"])
                if isinstance(title := row.get("title"), str) and title.strip():
                    yield ("pair_titled_text", row["id"], f"{title.strip()} | {row['text']}")
            else:
                raise ValueError(f"{pairs_path}: expected bn+(en|banglish) or query+text")
    if (items_path := src_dir / "items.jsonl").is_file():
        for row in iter_jsonl_or_gz(items_path):
            yield ("item_query", row["id"], row["query"])
            title = row.get("title")
            clean_title = title.strip() if isinstance(title, str) and title.strip() else ""
            for idx, passage in enumerate(row.get("passages", ())):
                pid = f"{row['id']}#{idx}"
                yield ("item_passage", pid, passage)
                if clean_title:
                    yield ("item_titled_passage", pid, f"{clean_title} | {passage}")


def run_audit(
    sources_dir: Path = DATA_SOURCES,
    report_path: Path = DEFAULT_REPORT,
    *,
    require_complete: bool = True,
) -> dict[str, Any]:
    index = build_eval_index(sources_dir=sources_dir, require_complete=require_complete)
    train_candidates = (
        "miracl-bn-train",
        "dakshina-bn-dev",
        "banglatlit-bn-train",
        "banglatlit-pt",
        "bnsentmix-bn",
        "banglatok-reuse/wikipedia-bn",
        "banglatok-reuse/tatoeba-bn-en",
        "openslr53-bn",
        "ecomreviews-bd",
        "wands-en",
        "esci-en",
        "swim-ir-bn",
        "tydiqa-bn",
    )
    results: dict[str, Any] = {}
    skipped: list[str] = []
    for rel_name in train_candidates:
        if not (sources_dir / rel_name).is_dir():
            skipped.append(rel_name)
            continue
        res = results[rel_name] = audit_records(index, _iter_source_records(sources_dir, rel_name))
        print(
            f"{rel_name:30s} | scanned={res['scanned']:7d} | exact={res['exact_hits']:5d} | "
            f"shingle={res['shingle_hits']:5d} | buckets={res['buckets']}"
        )

    payload = {
        "eval_items_indexed": len(index.items),
        "unique_eval_shingles": len(index.shingle_map),
        "skipped_sources": skipped,
        "sources": results,
    }
    write_manifest(report_path, payload)
    print(f"Wrote leakage audit report -> {report_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    run_audit(sources_dir=DATA_SOURCES, report_path=parser.parse_args().out)


if __name__ == "__main__":
    main()
