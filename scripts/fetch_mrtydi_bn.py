#!/usr/bin/env python3
"""Fetch and stage Mr. TyDi v1.1 Bengali test split into data/sources/mrtydi-bn-test/."""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import (  # noqa: E402
    DATA_SOURCES,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

TOPICS_REPO = "castorini/mr-tydi"
TOPICS_REV = "1d43c80218d06d0ef80f5b172ccabd848b948bc1"
TOPICS_FILE = "mrtydi-v1.1-bengali/ir-format-data/topics.test.txt"
QRELS_FILE = "mrtydi-v1.1-bengali/ir-format-data/qrels.test.txt"

CORPUS_REPO = "castorini/mr-tydi-corpus"
CORPUS_REV = "3a3aa212bbe94a8cc0dc858710a3dad49d532054"
CORPUS_FILE = "mrtydi-v1.1-bengali/corpus.jsonl.gz"

OUTPUT_DIR = DATA_SOURCES / "mrtydi-bn-test"


def _doc_text(row: dict) -> str:
    title = normalized(row.get("title"))
    body = normalized(row.get("contents") or row.get("text"))
    if title and body:
        return f"{title} | {body}"
    return title or body


def main() -> None:
    topics_path = Path(
        hf_hub_download(TOPICS_REPO, TOPICS_FILE, repo_type="dataset", revision=TOPICS_REV)
    )
    qrels_path = Path(
        hf_hub_download(TOPICS_REPO, QRELS_FILE, repo_type="dataset", revision=TOPICS_REV)
    )
    corpus_gz = Path(
        hf_hub_download(CORPUS_REPO, CORPUS_FILE, repo_type="dataset", revision=CORPUS_REV)
    )

    doc_ids: set[str] = set()

    def iter_docs():
        with gzip.open(corpus_gz, "rt", encoding="utf-8") as inp:
            for line in inp:
                if not line.strip():
                    continue
                row = json.loads(line)
                doc_id = str(row.get("id") or row.get("docid") or "").strip()
                if not doc_id:
                    raise ValueError(f"Missing doc id in {CORPUS_FILE}: {row}")
                if doc_id in doc_ids:
                    raise ValueError(f"Duplicate doc id {doc_id} in {CORPUS_FILE}")
                doc_ids.add(doc_id)
                record = {"id": doc_id, "text": _doc_text(row)}
                title = normalized(row.get("title"))
                if title:
                    record["title"] = title
                yield record

    documents_meta = write_jsonl(OUTPUT_DIR / "documents.jsonl", iter_docs())

    queries: list[dict[str, str]] = []
    raw_to_id: dict[str, str] = {}
    with topics_path.open("r", encoding="utf-8") as inp:
        for line in inp:
            line = line.rstrip("\r\n")
            if not line:
                continue
            raw_qid, query_text = line.split("\t", 1)
            qid = f"mrtydi-bn-test-{raw_qid.strip()}"
            if raw_qid in raw_to_id:
                raise ValueError(f"Duplicate topic ID {raw_qid}")
            raw_to_id[raw_qid] = qid
            queries.append({"id": qid, "text": normalized(query_text)})

    qrels: list[dict[str, object]] = []
    grade_counts: Counter[int] = Counter()
    with qrels_path.open("r", encoding="utf-8") as inp:
        for line in inp:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 4:
                raise ValueError(f"Unexpected TREC qrel row: {line!r}")
            raw_qid, _, doc_id, raw_grade = parts
            if raw_qid not in raw_to_id:
                raise ValueError(f"Dangling query ID {raw_qid}")
            if doc_id not in doc_ids:
                raise ValueError(f"Dangling doc ID {doc_id}")
            grade = int(raw_grade)
            if grade not in (0, 1):
                raise ValueError(f"Unexpected Mr. TyDi grade {grade}")
            grade_counts[grade] += 1
            qrels.append({"query_id": raw_to_id[raw_qid], "document_id": doc_id, "grade": grade})

    files = {
        "documents.jsonl": documents_meta,
        "queries.jsonl": write_jsonl(OUTPUT_DIR / "queries.jsonl", queries),
        "qrels.jsonl": write_jsonl(OUTPUT_DIR / "qrels.jsonl", qrels),
    }

    manifest = {
        "source": "Mr. TyDi v1.1 Bengali (test)",
        "source_url": "https://huggingface.co/datasets/castorini/mr-tydi",
        "license": "Apache-2.0",
        "attribution": (
            "Zhang et al., Mr. TyDi: A Multi-Lingual Benchmark for Dense Retrieval, "
            "MRL @ EMNLP 2021."
        ),
        "use": (
            "Held-out evaluation only (Tier 3 native Bangla retrieval and Tier-1 Banglish "
            "retyping 2-annotator robustness subset). Never train or distill."
        ),
        "split": "test",
        "grade_scale": sorted(grade_counts),
        "grade_counts": {str(k): v for k, v in sorted(grade_counts.items())},
        "inputs": [
            {
                "url": f"https://huggingface.co/datasets/{TOPICS_REPO}/resolve/{TOPICS_REV}/{TOPICS_FILE}",
                "revision": TOPICS_REV,
                "sha256": sha256_file(topics_path),
            },
            {
                "url": f"https://huggingface.co/datasets/{TOPICS_REPO}/resolve/{TOPICS_REV}/{QRELS_FILE}",
                "revision": TOPICS_REV,
                "sha256": sha256_file(qrels_path),
            },
            {
                "url": f"https://huggingface.co/datasets/{CORPUS_REPO}/resolve/{CORPUS_REV}/{CORPUS_FILE}",
                "revision": CORPUS_REV,
                "sha256": sha256_file(corpus_gz),
            },
        ],
        "files": files,
    }
    write_manifest(OUTPUT_DIR / "manifest.json", manifest)
    print(
        f"Staged mrtydi-bn-test: {documents_meta['records']} docs, "
        f"{len(queries)} queries, {len(qrels)} qrels"
    )


if __name__ == "__main__":
    main()
