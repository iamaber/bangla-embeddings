from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pytest

from scripts.build_distill_corpus import build_distill_corpus, verify_prepared
from scripts.check_leakage import build_eval_index
from scripts.common import sha256_file, write_jsonl, write_manifest
from scripts.sanitize_training_inputs import INPUTS, sanitize

LICENSES = ["Apache-2.0", "CC0-1.0"]
JUDGED = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november"
QUERY = "which river flows past the old stone mill near the northern village square"
EXISTING = "an existing training passage about weaving baskets from river reeds"
CLEAN = {
    f"200#{i}": f"clean passage number {word} describes a distinct harbour town and its boats"
    for i, word in enumerate(("one", "two", "three", "four", "five", "six"))
}


class CorpusRow(NamedTuple):
    text: str
    excluded_reason: str | None


CORPUS: dict[str, CorpusRow] = {
    "100#0": CorpusRow(JUDGED, "miracl_dev_article"),
    "100#1": CorpusRow(
        "a sibling paragraph of the held out article with no shared wording",
        "miracl_dev_article",
    ),
    "300#0": CorpusRow("too short", "too_short"),
    "300#1": CorpusRow("long " * 400, "too_long"),
    "400#0": CorpusRow(
        "An existing training passage, about weaving\u200c baskets from river reeds!",
        "duplicate_text",
    ),
    "500#0": CorpusRow(QUERY.upper(), "eval_exact"),
    "600#0": CorpusRow(f"preface words here {JUDGED} oscar", "eval_shingle"),
    **{doc_id: CorpusRow(text, None) for doc_id, text in CLEAN.items()},
}


def _write_source(path: Path, rows: list[dict], name: str, license_name: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    meta = write_jsonl(path / name, rows)
    write_manifest(path / "manifest.json", {"license": license_name, "files": {name: meta}})


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    sources = tmp_path / "sources"
    corpus = sources / "miracl-bn-corpus"
    _write_source(
        corpus,
        [{"id": doc_id, "text": row.text} for doc_id, row in CORPUS.items()],
        "documents.jsonl",
        "Apache-2.0",
    )
    dev = sources / "miracl-bn-dev"
    _write_source(dev, [{"id": "q1", "text": QUERY}], "queries.jsonl", "Apache-2.0")
    write_jsonl(dev / "qrels.jsonl", [{"query_id": "q1", "document_id": "100#0", "grade": 1}])
    manifest = json.loads((dev / "manifest.json").read_text())
    write_manifest(dev / "manifest.json", {**manifest, "corpus_source": "../miracl-bn-corpus"})

    origin = sources / "seed-src"
    _write_source(origin, [], "rows.jsonl", "CC0-1.0")
    parent = tmp_path / "prepared" / "parent"
    rows = {
        "distill": [{"id": "d1", "text": EXISTING, "source": "seed"}],
        "parallel": [{"id": "p1", "source_text": "nodi", "target_text": "নদী", "source": "seed"}],
        "anchors": [{"id": "a1", "text": "salon chair", "source": "seed"}],
        "contrastive": [
            {
                "id": "c1",
                "query": "boat",
                "positive": "harbour",
                "negatives": ["mill"],
                "source": "seed",
            }
        ],
    }
    files = {}
    for kind, (name, _) in INPUTS.items():
        meta = write_jsonl(parent / name, rows[kind])
        files[name] = {**meta, "retained_sources": {"seed": 1}}
    write_manifest(
        parent / "manifest.json",
        {
            "allowed_licenses": LICENSES,
            "files": files,
            "source_licenses": {
                "seed": {
                    "license": "CC0-1.0",
                    "manifest": str(origin / "manifest.json"),
                    "sha256": sha256_file(origin / "manifest.json"),
                }
            },
        },
    )
    return sources, parent


def _build(sources: Path, parent: Path, output: Path, passages: int, seed: int = 0) -> dict:
    return build_distill_corpus(
        parent,
        output,
        build_eval_index(sources),
        corpus_dir=sources / "miracl-bn-corpus",
        passages=passages,
        seed=seed,
        root=parent,
    )


def test_expansion_excludes_leaks_and_records_receipts(tmp_path: Path) -> None:
    sources, parent = _fixture(tmp_path)
    output = tmp_path / "prepared" / "out"
    manifest = _build(sources, parent, output, passages=len(CLEAN))

    rows = [json.loads(line) for line in (output / "distill_corpus.jsonl").read_text().splitlines()]
    assert rows[0]["id"] == "d1"
    added = rows[1:]
    assert {row["id"] for row in added} == {f"miracl-bn-corpus:{doc_id}" for doc_id in CLEAN}
    assert all(row["article_id"] == "200" and row["source"] == "miracl-bn-corpus" for row in added)

    order = sorted(CORPUS, key=lambda doc_id: hashlib.sha256(f"0:{doc_id}".encode()).digest())
    expected: Counter[str] = Counter()
    clean_seen = 0
    for doc_id in order:
        if clean_seen == len(CLEAN):
            break
        reason = CORPUS[doc_id].excluded_reason
        if reason is None:
            clean_seen += 1
        else:
            expected[reason] += 1
    receipt = manifest["distill_expansion"]
    assert receipt["excluded"] == dict(expected)
    assert receipt["added"] + sum(expected.values()) == receipt["scanned"]

    entry = manifest["files"]["distill_corpus.jsonl"]
    assert entry["sha256"] == sha256_file(output / "distill_corpus.jsonl")
    assert entry["records"] == 1 + len(CLEAN)
    assert entry["retained_sources"] == {"miracl-bn-corpus": len(CLEAN), "seed": 1}
    assert manifest["source_licenses"]["miracl-bn-corpus"]["license"] == "Apache-2.0"
    assert json.loads((output / "manifest.json").read_text()) == manifest
    verify_prepared(output, root=parent)
    for name, _ in INPUTS.values():
        if name != "distill_corpus.jsonl":
            assert sha256_file(output / name) == sha256_file(parent / name)

    audit = sanitize(
        {kind: output / name for kind, (name, _) in INPUTS.items()},
        build_eval_index(sources),
        None,
    )
    assert all(not entry["removed_rows"] for entry in audit["inputs"].values())


def test_expansion_is_deterministic_and_refuses_shortfall(tmp_path: Path) -> None:
    sources, parent = _fixture(tmp_path)
    first = _build(sources, parent, tmp_path / "prepared" / "a", passages=3, seed=7)
    second = _build(sources, parent, tmp_path / "prepared" / "b", passages=3, seed=7)
    assert first == second
    assert (tmp_path / "prepared" / "a" / "distill_corpus.jsonl").read_bytes() == (
        tmp_path / "prepared" / "b" / "distill_corpus.jsonl"
    ).read_bytes()

    with pytest.raises(ValueError, match="only 6 clean passages"):
        _build(sources, parent, tmp_path / "prepared" / "c", passages=len(CLEAN) + 1)
    assert not (tmp_path / "prepared" / "c").exists()
