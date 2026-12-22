#!/usr/bin/env python3
"""Fetch and stage Mr. TyDi v1.1 Bengali test split into data/sources/mrtydi-bn-test/."""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (  # noqa: E402
    DATA_SOURCES,
    hf_input_entry,
    sha256_file,
    write_jsonl,
    write_manifest,
)
from scripts.fetch_miracl_bn import (  # noqa: E402
    load_trec_qrels,
    load_trec_topics,
    stage_trec_corpus,
)

TOPICS_REPO = "castorini/mr-tydi"
TOPICS_REV = "1d43c80218d06d0ef80f5b172ccabd848b948bc1"
TOPICS_FILE = "mrtydi-v1.1-bengali/ir-format-data/topics.test.txt"
QRELS_FILE = "mrtydi-v1.1-bengali/ir-format-data/qrels.test.txt"
CORPUS_REPO = "castorini/mr-tydi-corpus"
CORPUS_REV = "3a3aa212bbe94a8cc0dc858710a3dad49d532054"
CORPUS_FILE = "mrtydi-v1.1-bengali/corpus.jsonl.gz"
OUTPUT_DIR = DATA_SOURCES / "mrtydi-bn-test"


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
    docs_meta, doc_ids = stage_trec_corpus(corpus_gz, OUTPUT_DIR / "documents.jsonl", CORPUS_FILE)
    queries, raw_to_id = load_trec_topics(topics_path, "mrtydi-bn-test")
    qrels, grades = load_trec_qrels(qrels_path, raw_to_id, doc_ids)
    write_manifest(
        OUTPUT_DIR / "manifest.json",
        {
            "source": "Mr. TyDi v1.1 Bengali (test)",
            "source_url": f"https://huggingface.co/datasets/{TOPICS_REPO}",
            "license": "Apache-2.0",
            "attribution": (
                "Zhang et al., Mr. TyDi: A Multi-Lingual Benchmark for Dense Retrieval, "
                "MRL @ EMNLP 2021."
            ),
            "use": "Held-out evaluation only. Never train or distill.",
            "split": "test",
            "grade_scale": sorted(grades),
            "grade_counts": {str(k): v for k, v in sorted(grades.items())},
            "inputs": [
                hf_input_entry(TOPICS_REPO, TOPICS_REV, TOPICS_FILE, sha256_file(topics_path)),
                hf_input_entry(TOPICS_REPO, TOPICS_REV, QRELS_FILE, sha256_file(qrels_path)),
                hf_input_entry(CORPUS_REPO, CORPUS_REV, CORPUS_FILE, sha256_file(corpus_gz)),
            ],
            "files": {
                "documents.jsonl": docs_meta,
                "queries.jsonl": write_jsonl(OUTPUT_DIR / "queries.jsonl", queries),
                "qrels.jsonl": write_jsonl(OUTPUT_DIR / "qrels.jsonl", qrels),
            },
        },
    )
    print(
        f"Staged mrtydi-bn-test: {docs_meta['records']} docs, "
        f"{len(queries)} queries, {len(qrels)} qrels"
    )


if __name__ == "__main__":
    main()
