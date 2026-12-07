#!/usr/bin/env python3
"""Fetch and stage Belebele Bengali (ben_Beng + ben_Latn) into data/sources/belebele-bn/."""

from __future__ import annotations

import json
import sys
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

REPO_ID = "facebook/belebele"
REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
BEN_BENG_PATH = "data/ben_Beng.jsonl"
BEN_LATN_PATH = "data/ben_Latn.jsonl"
OUTPUT_DIR = DATA_SOURCES / "belebele-bn"


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as inp:
        return [json.loads(line) for line in inp if line.strip()]


def main() -> None:
    beng_file = Path(
        hf_hub_download(REPO_ID, BEN_BENG_PATH, repo_type="dataset", revision=REVISION)
    )
    latn_file = Path(
        hf_hub_download(REPO_ID, BEN_LATN_PATH, repo_type="dataset", revision=REVISION)
    )

    beng_rows = _load_jsonl(beng_file)
    latn_rows = _load_jsonl(latn_file)

    latn_by_key = {(row["link"], int(row["question_number"])): row for row in latn_rows}

    passage_to_doc_id: dict[tuple[str, str], str] = {}
    documents: list[dict[str, str]] = []
    queries: list[dict[str, str]] = []
    queries_latn: list[dict[str, str]] = []
    qrels: list[dict[str, object]] = []

    for row in beng_rows:
        key = (row["link"], int(row["question_number"]))
        latn_row = latn_by_key.get(key)
        if latn_row is None:
            raise ValueError(f"Missing ben_Latn alignment for {key}")

        passage = normalized(row["flores_passage"])
        passage_key = (normalized(row["link"]), passage)
        doc_id = passage_to_doc_id.get(passage_key)
        if doc_id is None:
            doc_id = f"belebele-bn-doc-{len(documents) + 1:04d}"
            passage_to_doc_id[passage_key] = doc_id
            documents.append({"id": doc_id, "text": passage, "link": normalized(row["link"])})

        qid = f"belebele-bn-q-{len(queries) + 1:04d}"
        queries.append({"id": qid, "text": normalized(row["question"])})
        queries_latn.append({"id": qid, "text": normalized(latn_row["question"])})
        qrels.append({"query_id": qid, "document_id": doc_id, "grade": 1})

    files = {
        "documents.jsonl": write_jsonl(OUTPUT_DIR / "documents.jsonl", documents),
        "queries.jsonl": write_jsonl(OUTPUT_DIR / "queries.jsonl", queries),
        "queries_latn.jsonl": write_jsonl(OUTPUT_DIR / "queries_latn.jsonl", queries_latn),
        "qrels.jsonl": write_jsonl(OUTPUT_DIR / "qrels.jsonl", qrels),
    }

    manifest = {
        "source": "Belebele Bengali (ben_Beng and ben_Latn)",
        "source_url": "https://huggingface.co/datasets/facebook/belebele",
        "license": "CC-BY-SA-4.0",
        "attribution": (
            "Bandarkar et al., The Belebele Benchmark: a Parallel Reading Comprehension "
            "Dataset in 122 Language Variants, ACL 2024."
        ),
        "use": (
            "Held-out evaluation only (Tier 3 native ben_Beng retrieval and "
            "IndicXlit-assisted ben_Latn->ben_Beng diagnostic). Never train or distill."
        ),
        "split": "test",
        "grade_scale": [1],
        "inputs": [
            {
                "url": f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{BEN_BENG_PATH}",
                "revision": REVISION,
                "sha256": sha256_file(beng_file),
            },
            {
                "url": f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{BEN_LATN_PATH}",
                "revision": REVISION,
                "sha256": sha256_file(latn_file),
            },
        ],
        "limitations": [
            (
                "queries_latn.jsonl (ben_Latn) is IndicXlit-assisted human transliteration, "
                "NOT organic natural Banglish."
            ),
            "100% passage overlap with FLORES-200 / FLORES+; keep FLORES+ out of training.",
        ],
        "files": files,
    }
    write_manifest(OUTPUT_DIR / "manifest.json", manifest)
    print(
        f"Staged belebele-bn: {len(documents)} docs, {len(queries)} queries, {len(qrels)} qrels"
    )


if __name__ == "__main__":
    main()
