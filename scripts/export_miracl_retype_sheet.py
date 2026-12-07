#!/usr/bin/env python3
"""Export Tier-1 human Banglish retyping packet from MIRACL dev and Mr. TyDi test queries."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    normalized,
    sha256_file,
    write_manifest,
)

MIRACL_DEV_QUERIES = DATA_SOURCES / "miracl-bn-dev" / "queries.jsonl"
MRTYDI_TEST_QUERIES = DATA_SOURCES / "mrtydi-bn-test" / "queries.jsonl"
OUT_DIR = DATA_DIR / "annotation"
PACKET_PATH = OUT_DIR / "miracl-bn-retype-packet.tsv"
MANIFEST_PATH = OUT_DIR / "miracl-bn-retype-manifest.json"


def _load_queries(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing staged query file: {path}")
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as inp:
        for line in inp:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sources = [
        ("miracl-dev", MIRACL_DEV_QUERIES),
        ("mrtydi-test", MRTYDI_TEST_QUERIES),
    ]

    seen_ids: set[str] = set()
    rows_to_write: list[list[str]] = []
    split_counts: dict[str, int] = {}

    for split_name, q_path in sources:
        loaded = _load_queries(q_path)
        split_counts[split_name] = len(loaded)
        for item in loaded:
            qid = normalized(item["id"])
            text = normalized(item["text"])
            if not qid or not text:
                raise ValueError(f"Empty query in {q_path}: {item}")
            if qid in seen_ids:
                raise ValueError(f"Duplicate query_id across splits: {qid}")
            seen_ids.add(qid)
            rows_to_write.append([split_name, qid, text, "", "", "", ""])

    with PACKET_PATH.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ["split", "query_id", "bn_query", "banglish_query", "annotator_id", "region", "notes"]
        )
        writer.writerows(rows_to_write)

    manifest = {
        "description": (
            "Tier-1 human Banglish query retyping packet (MIRACL bn dev + Mr. TyDi bn test)."
        ),
        "guidelines": "docs/RETYPE_GUIDELINES.md",
        "multi_annotator_subset": "mrtydi-test",
        "counts": split_counts,
        "total_queries": len(rows_to_write),
        "inputs": {
            str(MIRACL_DEV_QUERIES.relative_to(REPO_ROOT)): sha256_file(MIRACL_DEV_QUERIES),
            str(MRTYDI_TEST_QUERIES.relative_to(REPO_ROOT)): sha256_file(MRTYDI_TEST_QUERIES),
        },
        "packet": {
            "path": str(PACKET_PATH.relative_to(REPO_ROOT)),
            "sha256": sha256_file(PACKET_PATH),
            "records": len(rows_to_write),
        },
    }
    write_manifest(MANIFEST_PATH, manifest)
    print(f"Exported {len(rows_to_write)} queries ({split_counts}) -> {PACKET_PATH}")


if __name__ == "__main__":
    main()
