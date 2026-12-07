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

PUNCT_OR_SYMBOL_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
SHINGLE_WORDS = 8
MIN_SHARED_SHINGLES = 3
MIN_CONTAINMENT = 0.80
DEFAULT_REPORT = DATA_DIR / "reports" / "leakage-audit.json"


def canonicalize(text: str | None) -> str:
    """Normalize NFC, casefold, strip punctuation/symbols, and collapse spaces."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", text).casefold()
    cleaned = PUNCT_OR_SYMBOL_RE.sub(" ", norm)
    return " ".join(cleaned.split())


def word_shingles(canonical_text: str, k: int = SHINGLE_WORDS) -> set[str]:
    """Return unique k-word shingles from canonicalized text."""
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
    """In-memory exact + 8-word shingle index over held-out evaluation sets."""

    def __init__(self) -> None:
        self.items: list[EvalItem] = []
        self.exact_map: dict[str, list[int]] = defaultdict(list)
        self.shingle_map: dict[str, list[int]] = defaultdict(list)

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
        for sh in shingles:
            self.shingle_map[sh].append(idx)

    def match(self, text: str) -> dict[str, Any] | None:
        """Return first exact or >=80% shingle containment match against the eval index."""
        canon = canonicalize(text)
        if not canon:
            return None

        exact_hits = self.exact_map.get(canon)
        if exact_hits:
            item = self.items[exact_hits[0]]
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


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8") as inp:  # type: ignore[call-overload]
        for line in inp:
            if line.strip():
                yield json.loads(line)


def _index_retrieval_eval(index: EvalDenyIndex, sources_dir: Path, name: str) -> None:
    eval_dir = sources_dir / name
    if not eval_dir.is_dir():
        return
    manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    for row in _iter_jsonl(eval_dir / "queries.jsonl"):
        index.add(name, "query", row["id"], row["text"])
    if (eval_dir / "queries_latn.jsonl").is_file():
        for row in _iter_jsonl(eval_dir / "queries_latn.jsonl"):
            index.add(name, "query_latn", row["id"], row["text"])

    judged_doc_ids = {row["document_id"] for row in _iter_jsonl(eval_dir / "qrels.jsonl")}
    if (eval_dir / "documents.jsonl").is_file():
        doc_path = eval_dir / "documents.jsonl"
    elif "corpus_source" in manifest:
        doc_path = (eval_dir / manifest["corpus_source"] / "documents.jsonl").resolve()
    else:
        return

    for row in _iter_jsonl(doc_path):
        if row["id"] in judged_doc_ids:
            index.add(name, "judged_doc", row["id"], row["text"])


def build_eval_index(
    sources_dir: Path = DATA_SOURCES, banglatok_dir: Path | None = None
) -> EvalDenyIndex:
    index = EvalDenyIndex()
    for name in ("miracl-bn-dev", "mrtydi-bn-test", "belebele-bn"):
        _index_retrieval_eval(index, sources_dir, name)

    dak_test = sources_dir / "dakshina-bn-test" / "pairs.jsonl"
    if dak_test.is_file():
        for row in _iter_jsonl(dak_test):
            index.add("dakshina-bn-test", "pair_bn", row["id"], row["bn"])
            index.add("dakshina-bn-test", "pair_banglish", row["id"], row["banglish"])

    if banglatok_dir is not None:
        for split in ("validation", "test"):
            for ext in (".jsonl", ".jsonl.gz"):
                cand = banglatok_dir / "data" / "processed" / f"{split}{ext}"
                if cand.is_file():
                    for i, row in enumerate(_iter_jsonl(cand), 1):
                        index.add(
                            f"banglatok-{split}",
                            "holdout",
                            str(row.get("id", i)),
                            row["text"],
                        )
                    break
    return index


def audit_records(
    index: EvalDenyIndex, records: Iterable[tuple[str, str, str]], max_examples: int = 10
) -> dict[str, Any]:
    """Audit (bucket, record_id, text) tuples against an EvalDenyIndex."""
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
        for row in _iter_jsonl(src_dir / "queries.jsonl"):
            yield ("query", row["id"], row["text"])
        judged_ids = {row["document_id"] for row in _iter_jsonl(src_dir / "qrels.jsonl")}
        manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        doc_path = (src_dir / manifest["corpus_source"] / "documents.jsonl").resolve()
        for row in _iter_jsonl(doc_path):
            if row["id"] in judged_ids:
                yield ("judged_doc", row["id"], row["text"])
        return

    if (src_dir / "documents.jsonl").is_file():
        for row in _iter_jsonl(src_dir / "documents.jsonl"):
            yield ("document", row["id"], row["text"])
    if (src_dir / "transcripts.jsonl").is_file():
        for row in _iter_jsonl(src_dir / "transcripts.jsonl"):
            yield ("transcript", row["id"], row["text"])
    if (src_dir / "reviews.jsonl").is_file():
        for row in _iter_jsonl(src_dir / "reviews.jsonl"):
            yield ("review", row["id"], row["text"])
    if (src_dir / "pairs.jsonl").is_file():
        for row in _iter_jsonl(src_dir / "pairs.jsonl"):
            yield ("pair_bn", row["id"], row["bn"])
            other_key = "banglish" if "banglish" in row else "en"
            yield (f"pair_{other_key}", row["id"], row[other_key])
    if (src_dir / "queries.jsonl").is_file():
        for row in _iter_jsonl(src_dir / "queries.jsonl"):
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
