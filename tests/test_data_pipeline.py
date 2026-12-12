"""Unit tests for source manifest verification and anti-leakage checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_leakage import EvalDenyIndex, audit_records
from scripts.common import write_jsonl, write_manifest
from scripts.verify_sources import verify


def _base_manifest(**extra: object) -> dict[str, object]:
    data: dict[str, object] = {
        "source": "Synthetic unit test source",
        "source_url": "https://example.org/dataset",
        "license": "Apache-2.0",
        "use": "Unit test fixture",
        "inputs": [{"url": "https://example.org/data.jsonl", "sha256": "0" * 64}],
        "files": {},
    }
    data.update(extra)
    return data


def test_verify_grade_scale_and_corpus_source(tmp_path: Path) -> None:
    sources_root = tmp_path / "sources"
    corpus_dir = sources_root / "corpus"
    eval_dir = sources_root / "eval"

    doc_meta = write_jsonl(
        corpus_dir / "documents.jsonl",
        [{"id": "d1", "text": "বাংলা উইকিপিডিয়া অনুচ্ছেদ"}, {"id": "d2", "text": "দ্বিতীয় অনুচ্ছেদ"}],
    )
    write_manifest(
        corpus_dir / "manifest.json", _base_manifest(files={"documents.jsonl": doc_meta})
    )

    q_meta = write_jsonl(eval_dir / "queries.jsonl", [{"id": "q1", "text": "বাংলা প্রশ্ন?"}])
    ql_meta = write_jsonl(
        eval_dir / "queries_latn.jsonl", [{"id": "q1", "text": "bangla proshno?"}]
    )
    qrels_meta = write_jsonl(
        eval_dir / "qrels.jsonl",
        [
            {"query_id": "q1", "document_id": "d1", "grade": 1},
            {"query_id": "q1", "document_id": "d2", "grade": 0},
        ],
    )
    eval_manifest = eval_dir / "manifest.json"
    write_manifest(
        eval_manifest,
        _base_manifest(
            corpus_source="../corpus",
            grade_scale=[0, 1],
            files={
                "queries.jsonl": q_meta,
                "queries_latn.jsonl": ql_meta,
                "qrels.jsonl": qrels_meta,
            },
        ),
    )

    summary, counts = verify(eval_manifest, sources_root=sources_root)
    assert "Apache-2.0" in summary
    assert counts == {"queries.jsonl": 1, "queries_latn.jsonl": 1, "qrels.jsonl": 2}


def test_verify_rejects_dangling_corpus_doc_and_latn_mismatch(tmp_path: Path) -> None:
    sources_root = tmp_path / "sources"
    corpus_dir = sources_root / "corpus"
    eval_dir = sources_root / "eval"

    doc_meta = write_jsonl(corpus_dir / "documents.jsonl", [{"id": "d1", "text": "বাংলা টেক্সট"}])
    write_manifest(
        corpus_dir / "manifest.json", _base_manifest(files={"documents.jsonl": doc_meta})
    )

    q_meta = write_jsonl(eval_dir / "queries.jsonl", [{"id": "q1", "text": "বাংলা প্রশ্ন?"}])
    qrels_meta = write_jsonl(
        eval_dir / "qrels.jsonl", [{"query_id": "q1", "document_id": "missing", "grade": 1}]
    )
    eval_manifest = eval_dir / "manifest.json"
    write_manifest(
        eval_manifest,
        _base_manifest(
            corpus_source="../corpus",
            grade_scale=[1],
            files={"queries.jsonl": q_meta, "qrels.jsonl": qrels_meta},
        ),
    )

    with pytest.raises(ValueError, match="dangling judgment"):
        verify(eval_manifest, sources_root=sources_root)

    # Fix qrel, break queries_latn ID alignment.
    qrels_meta = write_jsonl(
        eval_dir / "qrels.jsonl", [{"query_id": "q1", "document_id": "d1", "grade": 1}]
    )
    ql_meta = write_jsonl(eval_dir / "queries_latn.jsonl", [{"id": "q2", "text": "bangla proshno"}])
    write_manifest(
        eval_manifest,
        _base_manifest(
            corpus_source="../corpus",
            grade_scale=[1],
            files={
                "queries.jsonl": q_meta,
                "queries_latn.jsonl": ql_meta,
                "qrels.jsonl": qrels_meta,
            },
        ),
    )
    with pytest.raises(ValueError, match="IDs do not match"):
        verify(eval_manifest, sources_root=sources_root)


def test_verify_pairs_supports_en_and_banglish(tmp_path: Path) -> None:
    sources_root = tmp_path / "sources"
    for name, payload in [
        ("en_pairs", {"id": "p1", "bn": "আমি ভালো আছি", "en": "I am fine"}),
        ("bl_pairs", {"id": "p1", "bn": "আমি ভালো আছি", "banglish": "ami valo achi"}),
    ]:
        pdir = sources_root / name
        meta = write_jsonl(pdir / "pairs.jsonl", [payload])
        mpath = pdir / "manifest.json"
        write_manifest(mpath, _base_manifest(files={"pairs.jsonl": meta}))
        _, counts = verify(mpath, sources_root=sources_root)
        assert counts == {"pairs.jsonl": 1}

    bad_dir = sources_root / "bad_pairs"
    bad_meta = write_jsonl(
        bad_dir / "pairs.jsonl", [{"id": "p1", "bn": "not bengali", "banglish": "ami valo"}]
    )
    bad_manifest = bad_dir / "manifest.json"
    bad_manifest.write_text(
        json.dumps(_base_manifest(files={"pairs.jsonl": bad_meta})), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="wrong scripts"):
        verify(bad_manifest, sources_root=sources_root)


def test_leakage_audit_exact_shingle_and_clean() -> None:
    idx = EvalDenyIndex()
    idx.add("eval-set", "query", "eq1", "Dhaka University kobe protisthito hoy?")
    idx.add(
        "eval-set",
        "judged_doc",
        "ed1",
        (
            "ঢাকা বিশ্ববিদ্যালয় ১৯২১ সালের ১ জুলাই পূর্ব বাংলার প্রথম বিশ্ববিদ্যালয় হিসেবে "
            "প্রতিষ্ঠিত হয় এবং শিক্ষাক্ষেত্রে গুরুত্বপূর্ণ ভূমিকা রাখে।"
        ),
    )

    report = audit_records(
        idx,
        [
            # Exact canonical match despite casing, punctuation, extra whitespace
            ("query", "t1", "  dhaka university   kobe protisthito hoy  "),
            # >=80% 8-word shingle containment with a minor trailing edit
            (
                "document",
                "t2",
                (
                    "ঢাকা বিশ্ববিদ্যালয় ১৯২১ সালের ১ জুলাই পূর্ব বাংলার প্রথম বিশ্ববিদ্যালয় হিসেবে "
                    "প্রতিষ্ঠিত হয় এবং শিক্ষাক্ষেত্রে গুরুত্বপূর্ণ ভূমিকা রাখে বলে জানা যায়।"
                ),
            ),
            # Completely unrelated clean record
            ("document", "t3", "চট্টগ্রাম বন্দর বাংলাদেশের প্রধান সমুদ্রবন্দর হিসেবে পরিচিত।"),
        ],
    )

    assert report["scanned"] == 3
    assert report["exact_hits"] == 1
    assert report["shingle_hits"] == 1
    assert report["total_hits"] == 2
    assert report["buckets"]["query"] == {"scanned": 1, "exact": 1}
    assert report["buckets"]["document"] == {"scanned": 2, "shingle": 1}


def test_canonicalize_preserves_bengali_marks_and_indexes_indicqa(tmp_path: Path) -> None:
    from scripts.check_leakage import build_eval_index, canonicalize

    assert canonicalize("আমি") != canonicalize("আম")
    sources = tmp_path / "sources"
    for name in ("indicqa-bn-eval",):
        d = sources / name
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"source": name}), encoding="utf-8")
        (d / "queries.jsonl").write_text(
            json.dumps({"id": "iq-1", "text": "মঙ্গল পাণ্ডে কে ছিলেন?"}) + "\n", encoding="utf-8"
        )
        (d / "documents.jsonl").write_text(
            json.dumps({"id": "id-1", "text": "মঙ্গল পাণ্ডে সিপাহী বিদ্রোহের সৈনিক ছিলেন।"}) + "\n",
            encoding="utf-8",
        )
        (d / "qrels.jsonl").write_text(
            json.dumps({"query_id": "iq-1", "document_id": "id-1", "grade": 1}) + "\n",
            encoding="utf-8",
        )
    bt = sources / "banglatlit-bn-test"
    bt.mkdir(parents=True)
    (bt / "pairs.jsonl").write_text(
        json.dumps({"id": "bt-1", "bn": "আমার সোনার বাংলা", "banglish": "amar sonar bangla"}) + "\n",
        encoding="utf-8",
    )
    idx = build_eval_index(sources)
    assert idx.match("মঙ্গল পাণ্ডে কে ছিলেন?")["eval_source"] == "indicqa-bn-eval"
    assert idx.match("amar sonar bangla")["eval_source"] == "banglatlit-bn-test"


@pytest.mark.parametrize("joiner", ["\u200c", "\u200d"])
def test_leakage_matches_joiner_variants(joiner: str) -> None:
    index = EvalDenyIndex()
    index.add("indicqa-bn-eval", "query", "held", f"ক্{joiner}ষ কে ছিলেন?")
    report = audit_records(
        index,
        [("query", "duplicate", "ক্ষ কে ছিলেন?"), ("query", "different", "ক্ষ কী ছিলেন?")],
    )
    assert report["total_hits"] == 1
    assert report["examples"][0]["record_id"] == "duplicate"
