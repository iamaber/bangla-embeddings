#!/usr/bin/env python3
"""Fetch and stage MIRACL Bengali corpus, dev, and train splits into data/sources/."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (  # noqa: E402
    DATA_SOURCES,
    format_doc_text,
    hf_input_entry,
    iter_jsonl_or_gz,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

TOPICS_REPO = "miracl/miracl"
TOPICS_REV = "5be20db9509754dadad47689368639fcec739c00"
CORPUS_REPO = "miracl/miracl-corpus"
CORPUS_REV = "d921ec7e349ce0d28daf30b2da9da5ee698bef0d"
CORPUS_FILE = "miracl-corpus-v1.0-bn/docs-0.jsonl.gz"
CORPUS_DIR = DATA_SOURCES / "miracl-bn-corpus"
ATTRIBUTION = (
    "Zhang et al., MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse "
    "Languages, TACL 2023."
)


def stage_trec_corpus(corpus_gz: Path, out_path: Path, label: str) -> tuple[dict, set[str]]:
    """Write gzipped JSONL corpus to documents.jsonl and return (file_meta, doc_ids)."""
    doc_ids: set[str] = set()

    def iter_docs():
        for row in iter_jsonl_or_gz(corpus_gz):
            doc_id = str(row.get("docid") or row.get("id") or "").strip()
            if not doc_id or doc_id in doc_ids:
                raise ValueError(f"Missing or duplicate docid {doc_id!r} in {label}")
            doc_ids.add(doc_id)
            rec = {
                "id": doc_id,
                "text": format_doc_text(row.get("title"), row.get("text") or row.get("contents")),
            }
            if title := normalized(row.get("title")):
                rec["title"] = title
            yield rec

    return write_jsonl(out_path, iter_docs()), doc_ids


def load_trec_topics(path: Path, id_prefix: str) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Read TSV topics into normalized query records and raw->staged ID map."""
    queries: list[dict[str, str]] = []
    raw_to_id: dict[str, str] = {}
    with path.open(encoding="utf-8") as inp:
        for line in inp:
            if not (line := line.rstrip("\r\n")):
                continue
            raw_qid, query_text = line.split("\t", 1)
            raw_qid = raw_qid.strip()
            if raw_qid in raw_to_id:
                raise ValueError(f"Duplicate topic ID {raw_qid} in {path}")
            qid = f"{id_prefix}-{raw_qid}"
            raw_to_id[raw_qid] = qid
            queries.append({"id": qid, "text": normalized(query_text)})
    return queries, raw_to_id


def load_trec_qrels(
    path: Path, raw_to_id: dict[str, str], valid_doc_ids: set[str]
) -> tuple[list[dict[str, object]], Counter[int]]:
    """Read 4-column binary TREC qrels and validate IDs against topics and corpus."""
    qrels: list[dict[str, object]] = []
    grades: Counter[int] = Counter()
    with path.open(encoding="utf-8") as inp:
        for line in inp:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 4:
                raise ValueError(f"Unexpected TREC qrel row in {path}: {line!r}")
            raw_qid, _, doc_id, raw_grade = parts
            if raw_qid not in raw_to_id:
                raise ValueError(f"Dangling query ID {raw_qid} in {path}")
            if doc_id not in valid_doc_ids:
                raise ValueError(f"Dangling doc ID {doc_id} in {path}")
            grade = int(raw_grade)
            if grade not in (0, 1):
                raise ValueError(f"Unexpected grade {grade} in {path}")
            grades[grade] += 1
            qrels.append({"query_id": raw_to_id[raw_qid], "document_id": doc_id, "grade": grade})
    return qrels, grades


def main() -> None:
    corpus_gz = Path(
        hf_hub_download(CORPUS_REPO, CORPUS_FILE, repo_type="dataset", revision=CORPUS_REV)
    )
    corpus_meta, doc_ids = stage_trec_corpus(corpus_gz, CORPUS_DIR / "documents.jsonl", CORPUS_FILE)
    write_manifest(
        CORPUS_DIR / "manifest.json",
        {
            "source": "MIRACL-corpus Bengali (miracl-corpus-v1.0-bn)",
            "source_url": f"https://huggingface.co/datasets/{CORPUS_REPO}",
            "license": "Apache-2.0",
            "attribution": ATTRIBUTION,
            "use": "Shared Bengali Wikipedia passage corpus for MIRACL dev eval and train.",
            "inputs": [
                hf_input_entry(CORPUS_REPO, CORPUS_REV, CORPUS_FILE, sha256_file(corpus_gz))
            ],
            "files": {"documents.jsonl": corpus_meta},
        },
    )
    print(f"Staged miracl-bn-corpus: {corpus_meta['records']} docs")

    for split in ("dev", "train"):
        topics_rel = f"miracl-v1.0-bn/topics/topics.miracl-v1.0-bn-{split}.tsv"
        qrels_rel = f"miracl-v1.0-bn/qrels/qrels.miracl-v1.0-bn-{split}.tsv"
        topics_path = Path(
            hf_hub_download(TOPICS_REPO, topics_rel, repo_type="dataset", revision=TOPICS_REV)
        )
        qrels_path = Path(
            hf_hub_download(TOPICS_REPO, qrels_rel, repo_type="dataset", revision=TOPICS_REV)
        )
        queries, raw_to_id = load_trec_topics(topics_path, f"miracl-bn-{split}")
        qrels, grades = load_trec_qrels(qrels_path, raw_to_id, doc_ids)
        split_dir = DATA_SOURCES / f"miracl-bn-{split}"
        write_manifest(
            split_dir / "manifest.json",
            {
                "source": f"MIRACL Bengali ({split})",
                "source_url": f"https://huggingface.co/datasets/{TOPICS_REPO}",
                "license": "Apache-2.0",
                "attribution": ATTRIBUTION,
                "use": (
                    "Held-out native Bengali evaluation queries and qrels. Never train or distill."
                    if split == "dev"
                    else "Supervised Bengali retrieval training split."
                ),
                "split": split,
                "corpus_source": "../miracl-bn-corpus",
                "grade_scale": sorted(grades),
                "grade_counts": {str(k): v for k, v in sorted(grades.items())},
                "inputs": [
                    hf_input_entry(TOPICS_REPO, TOPICS_REV, topics_rel, sha256_file(topics_path)),
                    hf_input_entry(TOPICS_REPO, TOPICS_REV, qrels_rel, sha256_file(qrels_path)),
                ],
                "files": {
                    "queries.jsonl": write_jsonl(split_dir / "queries.jsonl", queries),
                    "qrels.jsonl": write_jsonl(split_dir / "qrels.jsonl", qrels),
                },
            },
        )
        print(
            f"Staged miracl-bn-{split}: {len(queries)} queries, "
            f"{len(qrels)} qrels, grades={dict(grades)}"
        )


if __name__ == "__main__":
    main()
