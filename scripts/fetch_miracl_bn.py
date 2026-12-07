#!/usr/bin/env python3
"""Fetch and stage MIRACL Bengali corpus, dev, and train splits into data/sources/."""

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

TOPICS_REPO = "miracl/miracl"
TOPICS_REV = "5be20db9509754dadad47689368639fcec739c00"
CORPUS_REPO = "miracl/miracl-corpus"
CORPUS_REV = "d921ec7e349ce0d28daf30b2da9da5ee698bef0d"
CORPUS_FILE = "miracl-corpus-v1.0-bn/docs-0.jsonl.gz"

SPLITS = ("dev", "train")
CORPUS_DIR = DATA_SOURCES / "miracl-bn-corpus"


def _doc_text(row: dict) -> str:
    title = normalized(row.get("title"))
    body = normalized(row.get("text") or row.get("contents"))
    if title and body:
        return f"{title} | {body}"
    return title or body


def _load_topics(path: Path, split: str) -> tuple[list[dict[str, str]], dict[str, str]]:
    queries: list[dict[str, str]] = []
    raw_to_id: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as inp:
        for line in inp:
            line = line.rstrip("\r\n")
            if not line:
                continue
            raw_qid, query_text = line.split("\t", 1)
            qid = f"miracl-bn-{split}-{raw_qid.strip()}"
            if raw_qid in raw_to_id:
                raise ValueError(f"Duplicate topic ID {raw_qid} in {path}")
            raw_to_id[raw_qid] = qid
            queries.append({"id": qid, "text": normalized(query_text)})
    return queries, raw_to_id


def _load_qrels(
    path: Path, raw_to_id: dict[str, str], valid_doc_ids: set[str]
) -> tuple[list[dict[str, object]], Counter[int]]:
    qrels: list[dict[str, object]] = []
    grades: Counter[int] = Counter()
    with path.open("r", encoding="utf-8") as inp:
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
                raise ValueError(f"Unexpected MIRACL grade {grade} in {path}")
            grades[grade] += 1
            qrels.append({"query_id": raw_to_id[raw_qid], "document_id": doc_id, "grade": grade})
    return qrels, grades


def main() -> None:
    corpus_gz = Path(
        hf_hub_download(CORPUS_REPO, CORPUS_FILE, repo_type="dataset", revision=CORPUS_REV)
    )
    corpus_sha = sha256_file(corpus_gz)

    doc_ids: set[str] = set()

    def iter_docs():
        with gzip.open(corpus_gz, "rt", encoding="utf-8") as inp:
            for line in inp:
                if not line.strip():
                    continue
                row = json.loads(line)
                doc_id = str(row.get("docid") or row.get("id") or "").strip()
                if not doc_id:
                    raise ValueError(f"Missing docid in {CORPUS_FILE}: {row}")
                if doc_id in doc_ids:
                    raise ValueError(f"Duplicate docid {doc_id} in {CORPUS_FILE}")
                doc_ids.add(doc_id)
                record = {"id": doc_id, "text": _doc_text(row)}
                title = normalized(row.get("title"))
                if title:
                    record["title"] = title
                yield record

    corpus_file_meta = write_jsonl(CORPUS_DIR / "documents.jsonl", iter_docs())
    corpus_manifest = {
        "source": "MIRACL-corpus Bengali (miracl-corpus-v1.0-bn)",
        "source_url": "https://huggingface.co/datasets/miracl/miracl-corpus",
        "license": "Apache-2.0",
        "attribution": (
            "Zhang et al., MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse "
            "Languages, TACL 2023."
        ),
        "use": (
            "Shared Bengali Wikipedia passage corpus for MIRACL dev evaluation and "
            "train supervision."
        ),
        "inputs": [
            {
                "url": f"https://huggingface.co/datasets/{CORPUS_REPO}/resolve/{CORPUS_REV}/{CORPUS_FILE}",
                "revision": CORPUS_REV,
                "sha256": corpus_sha,
            }
        ],
        "files": {"documents.jsonl": corpus_file_meta},
    }
    write_manifest(CORPUS_DIR / "manifest.json", corpus_manifest)
    print(f"Staged miracl-bn-corpus: {corpus_file_meta['records']} docs")

    for split in SPLITS:
        topics_rel = f"miracl-v1.0-bn/topics/topics.miracl-v1.0-bn-{split}.tsv"
        qrels_rel = f"miracl-v1.0-bn/qrels/qrels.miracl-v1.0-bn-{split}.tsv"
        topics_path = Path(
            hf_hub_download(TOPICS_REPO, topics_rel, repo_type="dataset", revision=TOPICS_REV)
        )
        qrels_path = Path(
            hf_hub_download(TOPICS_REPO, qrels_rel, repo_type="dataset", revision=TOPICS_REV)
        )

        queries, raw_to_id = _load_topics(topics_path, split)
        qrels, grade_counts = _load_qrels(qrels_path, raw_to_id, doc_ids)

        split_dir = DATA_SOURCES / f"miracl-bn-{split}"
        files = {
            "queries.jsonl": write_jsonl(split_dir / "queries.jsonl", queries),
            "qrels.jsonl": write_jsonl(split_dir / "qrels.jsonl", qrels),
        }
        use_desc = (
            (
                "Held-out native Bengali evaluation queries and qrels (also source for "
                "Tier-1 Banglish retyping). Never train or distill."
            )
            if split == "dev"
            else (
                "Supervised Bengali retrieval training split with human positive and "
                "negative judgments."
            )
        )
        split_manifest = {
            "source": f"MIRACL Bengali ({split})",
            "source_url": "https://huggingface.co/datasets/miracl/miracl",
            "license": "Apache-2.0",
            "attribution": (
                "Zhang et al., MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse "
                "Languages, TACL 2023."
            ),
            "use": use_desc,
            "split": split,
            "corpus_source": "../miracl-bn-corpus",
            "grade_scale": sorted(grade_counts),
            "grade_counts": {str(k): v for k, v in sorted(grade_counts.items())},
            "inputs": [
                {
                    "url": f"https://huggingface.co/datasets/{TOPICS_REPO}/resolve/{TOPICS_REV}/{topics_rel}",
                    "revision": TOPICS_REV,
                    "sha256": sha256_file(topics_path),
                },
                {
                    "url": f"https://huggingface.co/datasets/{TOPICS_REPO}/resolve/{TOPICS_REV}/{qrels_rel}",
                    "revision": TOPICS_REV,
                    "sha256": sha256_file(qrels_path),
                },
            ],
            "files": files,
        }
        write_manifest(split_dir / "manifest.json", split_manifest)
        print(
            f"Staged miracl-bn-{split}: {len(queries)} queries, "
            f"{len(qrels)} qrels, grades={dict(grade_counts)}"
        )


if __name__ == "__main__":
    main()
