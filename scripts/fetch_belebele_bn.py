#!/usr/bin/env python3
"""Fetch and stage Belebele Bengali (ben_Beng + ben_Latn) into data/sources/belebele-bn/."""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (  # noqa: E402
    DATA_SOURCES,
    hf_input_entry,
    iter_jsonl,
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


def main() -> None:
    beng_file = Path(
        hf_hub_download(REPO_ID, BEN_BENG_PATH, repo_type="dataset", revision=REVISION)
    )
    latn_file = Path(
        hf_hub_download(REPO_ID, BEN_LATN_PATH, repo_type="dataset", revision=REVISION)
    )
    latn_by_key = {(r["link"], int(r["question_number"])): r for r in iter_jsonl(latn_file)}

    passage_to_doc: dict[tuple[str, str], str] = {}
    documents, queries, queries_latn, qrels = [], [], [], []
    for row in iter_jsonl(beng_file):
        key = (row["link"], int(row["question_number"]))
        latn_row = latn_by_key.get(key)
        if latn_row is None:
            raise ValueError(f"Missing ben_Latn alignment for {key}")
        link, passage = normalized(row["link"]), normalized(row["flores_passage"])
        doc_id = passage_to_doc.get((link, passage))
        if doc_id is None:
            doc_id = passage_to_doc[(link, passage)] = f"belebele-bn-doc-{len(documents) + 1:04d}"
            documents.append({"id": doc_id, "text": passage, "link": link})
        qid = f"belebele-bn-q-{len(queries) + 1:04d}"
        queries.append({"id": qid, "text": normalized(row["question"])})
        queries_latn.append({"id": qid, "text": normalized(latn_row["question"])})
        qrels.append({"query_id": qid, "document_id": doc_id, "grade": 1})

    write_manifest(
        OUTPUT_DIR / "manifest.json",
        {
            "source": "Belebele Bengali (ben_Beng and ben_Latn)",
            "source_url": f"https://huggingface.co/datasets/{REPO_ID}",
            "license": "CC-BY-SA-4.0",
            "attribution": (
                "Bandarkar et al., The Belebele Benchmark: a Parallel Reading Comprehension "
                "Dataset in 122 Language Variants, ACL 2024."
            ),
            "use": "Held-out evaluation only. Never train or distill.",
            "split": "test",
            "grade_scale": [1],
            "inputs": [
                hf_input_entry(REPO_ID, REVISION, BEN_BENG_PATH, sha256_file(beng_file)),
                hf_input_entry(REPO_ID, REVISION, BEN_LATN_PATH, sha256_file(latn_file)),
            ],
            "limitations": [
                "queries_latn.jsonl (ben_Latn) is IndicXlit-assisted, not organic Banglish.",
                "100% passage overlap with FLORES-200 / FLORES+; keep FLORES+ out of training.",
            ],
            "files": {
                "documents.jsonl": write_jsonl(OUTPUT_DIR / "documents.jsonl", documents),
                "queries.jsonl": write_jsonl(OUTPUT_DIR / "queries.jsonl", queries),
                "queries_latn.jsonl": write_jsonl(OUTPUT_DIR / "queries_latn.jsonl", queries_latn),
                "qrels.jsonl": write_jsonl(OUTPUT_DIR / "qrels.jsonl", qrels),
            },
        },
    )
    print(f"Staged belebele-bn: {len(documents)} docs, {len(queries)} queries, {len(qrels)} qrels")


if __name__ == "__main__":
    main()
