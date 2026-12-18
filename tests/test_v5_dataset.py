"""Tests for appending leakage-filtered ESCI rows to the v4 training dataset."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_distill_corpus import verify_prepared
from scripts.build_v5_dataset import build_v5_dataset
from scripts.check_leakage import EvalDenyIndex
from scripts.common import sha256_file, write_jsonl, write_manifest
from scripts.sanitize_training_inputs import INPUTS


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_build_v5_drops_wands_matching_esci_rows_and_keeps_schema(tmp_path: Path) -> None:
    sources = tmp_path / "sources"
    wands_doc = (
        "Title: solid oak dining table | Category: Dining Tables | Attributes: walnut finish"
    )
    wands_dir = sources / "wands-en"
    wands_dir.mkdir(parents=True)
    write_jsonl(wands_dir / "documents.jsonl", [{"id": "w1", "text": wands_doc}])
    write_manifest(wands_dir / "manifest.json", {"license": "MIT"})

    esci = sources / "esci-en"
    lamp = "Title: brass floor lamp | Brand: Lumo | Details: 60 inch adjustable reading lamp"
    shade = "Title: linen lamp shade | Brand: Lumo | Details: drum shade for table lamps"
    mug = "Title: ceramic coffee mug | Brand: Brewly | Details: 12 oz dishwasher safe"
    write_jsonl(
        esci / "queries.jsonl",
        [
            {"id": "1", "text": "brass floor lamp", "split": "train"},
            {"id": "2", "text": "oak dining table", "split": "train"},
        ],
    )
    write_jsonl(
        esci / "documents.jsonl",
        [
            {"id": "p-lamp", "text": lamp},
            {"id": "p-shade", "text": shade},
            {"id": "p-mug", "text": mug},
            # Same canonical text as the WANDS doc (case and punctuation differ).
            {"id": "p-wands", "text": wands_doc.upper() + "!"},
        ],
    )
    write_jsonl(
        esci / "qrels.jsonl",
        [
            {"query_id": "1", "document_id": "p-lamp", "label": "E", "grade": 3},
            {"query_id": "1", "document_id": "p-shade", "label": "S", "grade": 2},
            {"query_id": "1", "document_id": "p-mug", "label": "I", "grade": 0},
            {"query_id": "2", "document_id": "p-wands", "label": "E", "grade": 3},
            {"query_id": "2", "document_id": "p-mug", "label": "I", "grade": 0},
        ],
    )
    write_manifest(
        esci / "manifest.json",
        {
            "license": "Apache-2.0",
            "license_url": "https://github.com/amazon-science/esci-data/blob/x/LICENSE",
            "inputs": [{"url": "https://example.test/examples.parquet", "sha256": "ab" * 32}],
        },
    )

    parent = tmp_path / "prepared" / "v4"
    parent_rows = {
        "distill": [{"id": "d1", "text": "Dhaka is the capital of Bangladesh.", "source": "s"}],
        "parallel": [
            {"id": "p1", "source_text": "amar desh", "target_text": "আমার দেশ", "source": "s"}
        ],
        "anchors": [{"id": "a1", "text": "Dhaka city", "source": "s", "role": "passage"}],
        "contrastive": [
            {
                "id": "c1",
                "query": "capital of bangladesh",
                "positive": "Dhaka is the capital of Bangladesh.",
                "negatives": ["Chattogram is a port city."],
                "lang": "en",
                "source": "s",
            }
        ],
    }
    files = {}
    for kind, (name, _) in INPUTS.items():
        meta = write_jsonl(parent / name, parent_rows[kind])
        files[name] = {**meta, "retained_sources": {"s": len(parent_rows[kind])}}
    wands_ref = {
        "license": "MIT",
        "manifest": str(wands_dir / "manifest.json"),
        "sha256": sha256_file(wands_dir / "manifest.json"),
    }
    write_manifest(
        parent / "manifest.json",
        {
            "allowed_licenses": ["Apache-2.0", "MIT"],
            "files": files,
            "source_licenses": {"s": wands_ref},
            "wands_eval_corpus_exclusion": {"wands_fully_held_out": True},
        },
    )

    output = tmp_path / "prepared" / "v5"
    manifest = build_v5_dataset(parent, output, EvalDenyIndex(), sources_dir=sources, root=parent)

    verify_prepared(output, root=parent)
    contrastive = _read(output / "contrastive_train.jsonl")
    assert contrastive[0] == parent_rows["contrastive"][0]
    esci_rows = [r for r in contrastive if r["source"] == "esci-en"]
    assert esci_rows == [
        {
            "id": "esci-en:1:p-lamp",
            "query": "brass floor lamp",
            "positive": lamp,
            "negatives": [mug],
            "lang": "en",
            "source": "esci-en",
        }
    ]
    all_texts = [
        r["text"]
        for name in ("distill_corpus.jsonl", "teacher_anchors.jsonl")
        for r in _read(output / name)
    ]
    assert all("SOLID OAK" not in text.upper() for text in all_texts)
    anchors = [r for r in _read(output / "teacher_anchors.jsonl") if r["source"] == "esci-en"]
    assert anchors and all(set(r) == {"id", "text", "source", "role"} for r in anchors)
    assert (output / "parallel_distill.jsonl").read_bytes() == (
        parent / "parallel_distill.jsonl"
    ).read_bytes()
    dropped = manifest["esci_en"]["dropped_rows_by_file"]
    assert dropped["contrastive_train.jsonl"]["wands_exact"] == 1
    assert dropped["distill_corpus.jsonl"]["wands_exact"] == 1
    assert manifest["wands_eval_corpus_exclusion"] == {"wands_fully_held_out": True}
