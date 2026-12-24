from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pytest

from scripts.build_distill_corpus import build_distill_corpus, verify_prepared, verify_zero_leakage
from scripts.check_leakage import build_eval_index
from scripts.common import iter_jsonl, sha256_file
from scripts.sanitize_training_inputs import INPUTS, sanitize
from tests.conftest import (
    c_row,
    make_prepared_parent,
    manifest_entry,
    read_json,
    read_jsonl,
    stage_retrieval,
    stage_source,
)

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
        "a sibling paragraph of the held out article with no shared wording", "miracl_dev_article"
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


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    sources = tmp_path / "sources"
    stage_retrieval(sources / "miracl-bn-corpus", docs=[(k, v.text) for k, v in CORPUS.items()])
    stage_retrieval(
        sources / "miracl-bn-dev",
        queries=[("q1", QUERY)],
        qrels=[("q1", "100#0", 1)],
        extra={"corpus_source": "../miracl-bn-corpus"},
    )
    origin_m = stage_source(sources / "seed-src", {"rows.jsonl": []}, license_name="CC0-1.0")
    parent = make_prepared_parent(
        tmp_path / "prepared" / "parent",
        {
            "distill": [{"id": "d1", "text": EXISTING, "source": "seed"}],
            "parallel": [
                {"id": "p1", "source_text": "nodi", "target_text": "নদী", "source": "seed"}
            ],
            "anchors": [{"id": "a1", "text": "salon chair", "source": "seed"}],
            "contrastive": [c_row("c1", "boat", "harbour", ["mill"], source="seed")],
        },
        {"seed": manifest_entry(origin_m, "CC0-1.0")},
        allowed_licenses=["Apache-2.0", "CC0-1.0"],
    )
    return sources, parent


def _leaky_parent(tmp_path: Path, sources: Path, *, anchor: str = "salon chair") -> Path:
    seed_manifest = sources / "seed-src" / "manifest.json"
    return make_prepared_parent(
        tmp_path / "prepared" / "leaky-parent",
        {
            "distill": [{"id": "d1", "text": QUERY, "source": "leaked-src"}],
            "parallel": [
                {"id": "p1", "source_text": "nodi", "target_text": "নদী", "source": "seed"}
            ],
            "anchors": [{"id": "a1", "text": anchor, "source": "seed"}],
            "contrastive": [c_row("c1", "boat", "harbour", ["mill", QUERY], source="seed")],
        },
        {
            "seed": manifest_entry(seed_manifest, "CC0-1.0"),
            "leaked-src": manifest_entry(seed_manifest, "CC0-1.0"),
        },
        allowed_licenses=["Apache-2.0", "CC0-1.0"],
        extra={"eval_items": -1, "held_out_miracl_articles": -1},
    )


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

    rows = read_jsonl(output / "distill_corpus.jsonl")
    assert rows[0]["id"] == "d1"
    added = rows[1:]
    assert {r["id"] for r in added} == {f"miracl-bn-corpus:{d}" for d in CLEAN}
    assert all(r["article_id"] == "200" and r["source"] == "miracl-bn-corpus" for r in added)

    expected: Counter[str] = Counter()
    clean_seen = 0
    for doc_id in sorted(CORPUS, key=lambda d: hashlib.sha256(f"0:{d}".encode()).digest()):
        if clean_seen == len(CLEAN):
            break
        if (reason := CORPUS[doc_id].excluded_reason) is None:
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
    assert read_json(output / "manifest.json") == manifest
    verify_prepared(output, root=parent)
    for name, _ in INPUTS.values():
        if name != "distill_corpus.jsonl":
            assert sha256_file(output / name) == sha256_file(parent / name)
    audit = sanitize(
        {k: output / n for k, (n, _) in INPUTS.items()}, build_eval_index(sources), None
    )
    assert all(not e["removed_rows"] for e in audit["inputs"].values())


def test_expansion_is_deterministic_and_refuses_shortfall(tmp_path: Path) -> None:
    sources, parent = _fixture(tmp_path)
    assert _build(sources, parent, tmp_path / "prepared" / "a", passages=3, seed=7) == _build(
        sources, parent, tmp_path / "prepared" / "b", passages=3, seed=7
    )
    assert (tmp_path / "prepared" / "a" / "distill_corpus.jsonl").read_bytes() == (
        tmp_path / "prepared" / "b" / "distill_corpus.jsonl"
    ).read_bytes()
    with pytest.raises(ValueError, match="only 6 clean passages"):
        _build(sources, parent, tmp_path / "prepared" / "c", passages=len(CLEAN) + 1)
    assert not (tmp_path / "prepared" / "c").exists()

    # Build cleans eval-leaked parent rows/negatives, records counts, and prunes licenses.
    leaky_parent = _leaky_parent(tmp_path, sources)
    with pytest.raises(ValueError, match="zero-leakage"):
        verify_zero_leakage(leaky_parent, build_eval_index(sources), "test")

    cleaned_out = tmp_path / "prepared" / "d"
    cleaned_manifest = _build(sources, leaky_parent, cleaned_out, passages=1)
    assert cleaned_manifest["distill_expansion"]["parent_rows_removed_by_current_eval_index"] == {
        "distill_corpus.jsonl": {"rows": 1, "negatives": 0},
        "parallel_distill.jsonl": {"rows": 0, "negatives": 0},
        "teacher_anchors.jsonl": {"rows": 0, "negatives": 0},
        "contrastive_train.jsonl": {"rows": 0, "negatives": 1},
    }
    index = build_eval_index(sources)
    for key, count in (
        ("eval_items", len(index.items)),
        ("held_out_miracl_articles", len(index.held_out_articles)),
    ):
        assert cleaned_manifest[key] == cleaned_manifest["distill_expansion"][key] == count
    assert set(cleaned_manifest["source_licenses"]) == {"miracl-bn-corpus", "seed"}
    assert [r["source"] for r in read_jsonl(cleaned_out / "distill_corpus.jsonl")] == [
        "miracl-bn-corpus"
    ]
    assert read_jsonl(cleaned_out / "contrastive_train.jsonl")[0]["negatives"] == ["mill"]
    verify_prepared(cleaned_out, root=leaky_parent)
    audit = sanitize(
        {k: cleaned_out / n for k, (n, _) in INPUTS.items()}, build_eval_index(sources), None
    )
    assert all(
        not e["removed_rows"] and not e["removed_negatives"] for e in audit["inputs"].values()
    )


def test_build_refuses_parent_file_emptied_by_cleaning(tmp_path: Path) -> None:
    sources, _ = _fixture(tmp_path)
    parent = _leaky_parent(tmp_path, sources, anchor=QUERY)
    output = tmp_path / "prepared" / "out"
    with pytest.raises(ValueError, match="refusing to publish an empty training input"):
        _build(sources, parent, output, passages=1)
    assert not output.exists()


def test_build_enforces_zero_leakage_before_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources, _ = _fixture(tmp_path)
    parent = _leaky_parent(tmp_path, sources)
    monkeypatch.setattr(
        "scripts.build_distill_corpus.clean_rows", lambda path, *_args, **_kwargs: iter_jsonl(path)
    )
    output = tmp_path / "prepared" / "out"
    with pytest.raises(ValueError, match="zero-leakage"):
        _build(sources, parent, output, passages=1)
    assert not output.exists()
