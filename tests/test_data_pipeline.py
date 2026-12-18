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
            ("query", "exact", "  dhaka university   kobe protisthito hoy  "),
            (
                "document",
                "shingle",
                (
                    "ঢাকা বিশ্ববিদ্যালয় ১৯২১ সালের ১ জুলাই পূর্ব বাংলার প্রথম বিশ্ববিদ্যালয় হিসেবে "
                    "প্রতিষ্ঠিত হয় এবং শিক্ষাক্ষেত্রে গুরুত্বপূর্ণ ভূমিকা রাখে বলে জানা যায়।"
                ),
            ),
            ("document", "clean", "চট্টগ্রাম বন্দর বাংলাদেশের প্রধান সমুদ্রবন্দর হিসেবে পরিচিত।"),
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
    indicqa_hit = idx.match("মঙ্গল পাণ্ডে কে ছিলেন?")
    assert indicqa_hit is not None and indicqa_hit["eval_source"] == "indicqa-bn-eval"
    banglatlit_hit = idx.match("amar sonar bangla")
    assert banglatlit_hit is not None and banglatlit_hit["eval_source"] == "banglatlit-bn-test"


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


def test_fetch_esci_en_retains_full_bullets_description_and_cli_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts import fetch_esci_en

    assert fetch_esci_en.MAX_PRODUCT_CHARS == 2400
    bullets = "\n".join(
        [
            "Solid brushed brass base with weighted stability ring",
            "Includes warm LED bulb and linen drum shade for living rooms",
            "60 inch height with foot pedal switch and braided cord",
        ]
    )
    description = (
        "<p>Handcrafted <b>floor lamp</b> &amp; reading light designed for modern interiors. "
        + ("Extra durable hardware and UL listed socket. " * 6)
        + "</p>"
    )
    formatted = fetch_esci_en.product_text("Brass Floor Lamp", "Lumo", bullets, description)
    assert len(formatted) > 300
    assert len(formatted) <= 2400
    assert "Solid brushed brass base" in formatted
    assert "Includes warm LED bulb" in formatted
    assert "60 inch height" in formatted
    assert "Description: Handcrafted floor lamp & reading light" in formatted
    assert "<b>" not in formatted and "<p>" not in formatted

    capped = fetch_esci_en.product_text(
        "Brass Floor Lamp", "Lumo", bullets, description, max_chars=120
    )
    assert len(capped) <= 120
    assert capped.startswith("Title: Brass Floor Lamp")
    with pytest.raises(ValueError, match="positive"):
        fetch_esci_en.product_text("Brass Floor Lamp", "Lumo", bullets, description, max_chars=0)

    examples_pq = tmp_path / "shopping_queries_dataset_examples.parquet"
    products_pq = tmp_path / "shopping_queries_dataset_products.parquet"
    pq.write_table(
        pa.table(
            {
                "query_id": [1],
                "query": ["brass floor lamp"],
                "product_id": ["B001"],
                "esci_label": ["E"],
                "split": ["train"],
                "product_locale": ["us"],
                "large_version": [1],
            }
        ),
        examples_pq,
    )
    pq.write_table(
        pa.table(
            {
                "product_id": ["B001"],
                "product_title": ["Brass Floor Lamp"],
                "product_brand": ["Lumo"],
                "product_bullet_point": [bullets],
                "product_description": [description],
                "product_locale": ["us"],
            }
        ),
        products_pq,
    )
    out_dir = tmp_path / "sources" / "esci-en"
    monkeypatch.setattr(fetch_esci_en, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(
        fetch_esci_en,
        "download",
        lambda name, _sha: examples_pq if "examples" in name else products_pq,
    )
    fetch_esci_en.main(["--max-product-chars", "160"])
    docs = [json.loads(line) for line in (out_dir / "documents.jsonl").read_text().splitlines()]
    assert len(docs) == 1
    assert 100 < len(docs[0]["text"]) <= 160
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["max_product_chars"] == 160
    assert "capped at 160 chars" in manifest["product_text"]

    with pytest.raises(SystemExit) as exc:
        fetch_esci_en.main(["--max-product-chars", "0"])
    assert exc.value.code == 2


def test_build_eval_index_indexes_mrtydi_bn_test_sibling_passages(tmp_path: Path) -> None:
    from scripts.check_leakage import build_eval_index

    sources = tmp_path / "sources"
    mrtydi = sources / "mrtydi-bn-test"
    mrtydi.mkdir(parents=True)
    judged_text = "ঢাকা | ঢাকা বাংলাদেশের রাজধানী ও অন্যতম প্রাচীন শহর।"
    sibling_text = "ঢাকা | ঢাকার বুড়িগঙ্গা নদীর তীরে ঐতিহাসিক লালবাগ কেল্লা অবস্থিত।"
    unrelated_text = "খুলনা | খুলনা বাংলাদেশের দক্ষিণ-পশ্চিমাঞ্চলের একটি বিভাগীয় শহর।"
    write_manifest(mrtydi / "manifest.json", {"source": "mrtydi-bn-test"})
    write_jsonl(mrtydi / "queries.jsonl", [{"id": "mq1", "text": "ঢাকা কোথায়?"}])
    write_jsonl(
        mrtydi / "documents.jsonl",
        [
            {"id": "500#0", "text": judged_text},
            {"id": "500#1", "text": sibling_text},
            {"id": "600#0", "text": unrelated_text},
        ],
    )
    write_jsonl(
        mrtydi / "qrels.jsonl",
        [{"query_id": "mq1", "document_id": "500#0", "grade": 1}],
    )

    index = build_eval_index(sources)
    assert "500" in index.held_out_articles
    assert "600" not in index.held_out_articles

    judged_hit = index.match(judged_text)
    assert judged_hit is not None
    assert (judged_hit["eval_source"], judged_hit["eval_kind"], judged_hit["eval_id"]) == (
        "mrtydi-bn-test",
        "judged_doc",
        "500#0",
    )

    sibling_hit = index.match(sibling_text)
    assert sibling_hit is not None
    assert (sibling_hit["eval_source"], sibling_hit["eval_kind"], sibling_hit["eval_id"]) == (
        "mrtydi-bn-test",
        "article_passage",
        "500#1",
    )
    assert index.match(unrelated_text) is None


def test_check_leakage_audits_esci_swim_ir_and_tydiqa_sources(tmp_path: Path) -> None:
    from scripts.check_leakage import _iter_source_records, run_audit

    sources = tmp_path / "sources"
    corpus = sources / "miracl-bn-corpus"
    eval_doc_body = "ঢাকা বাংলাদেশের রাজধানী এবং সবচেয়ে বড় শহর।"
    eval_doc = f"ঢাকা | {eval_doc_body}"
    write_jsonl(corpus / "documents.jsonl", [{"id": "100#0", "text": eval_doc}])
    write_manifest(corpus / "manifest.json", {"source": "miracl-bn-corpus"})

    miracl_dev = sources / "miracl-bn-dev"
    write_jsonl(miracl_dev / "queries.jsonl", [{"id": "mq1", "text": "ঢাকা কোন দেশের রাজধানী?"}])
    write_jsonl(
        miracl_dev / "qrels.jsonl", [{"query_id": "mq1", "document_id": "100#0", "grade": 1}]
    )
    write_manifest(
        miracl_dev / "manifest.json",
        {"source": "miracl-bn-dev", "corpus_source": "../miracl-bn-corpus"},
    )

    belebele = sources / "belebele-bn"
    write_jsonl(belebele / "queries.jsonl", [{"id": "b1", "text": "পিতলের ল্যাম্প কোথায় পাওয়া যায়?"}])
    write_jsonl(belebele / "queries_latn.jsonl", [{"id": "b1", "text": "brass floor lamp"}])
    write_jsonl(belebele / "documents.jsonl", [{"id": "bd1", "text": "বেলেবেলে অনুচ্ছেদ"}])
    write_jsonl(belebele / "qrels.jsonl", [{"query_id": "b1", "document_id": "bd1", "grade": 1}])
    write_manifest(belebele / "manifest.json", {"source": "belebele-bn"})

    write_jsonl(
        sources / "esci-en" / "queries.jsonl",
        [
            {"id": "1", "text": "brass floor lamp", "split": "train"},
            {"id": "2", "text": "ceramic coffee mug", "split": "train"},
        ],
    )
    write_jsonl(
        sources / "esci-en" / "documents.jsonl",
        [{"id": "p1", "text": "Title: ceramic coffee mug | Brand: Brewly"}],
    )

    write_jsonl(
        sources / "swim-ir-bn" / "pairs.jsonl",
        [
            {
                "id": "bengali_100#0",
                "article_id": "100",
                "title": "ঢাকা",
                "query": "ঢাকা কোন দেশের রাজধানী?",
                "text": eval_doc_body,
            },
            {
                "id": "bengali_200#0",
                "article_id": "200",
                "title": "চট্টগ্রাম",
                "query": "চট্টগ্রাম বন্দর কোথায়?",
                "text": "চট্টগ্রাম বন্দর কর্ণফুলী নদীর তীরে অবস্থিত।",
            },
        ],
    )

    write_jsonl(
        sources / "tydiqa-bn" / "items.jsonl",
        [
            {
                "id": "t1",
                "query": "ঢাকা কোন দেশের রাজধানী?",
                "title": "ঢাকা",
                "passages": [eval_doc_body, "অন্য একটি পরিষ্কার অনুচ্ছেদ।"],
                "passage_annotations": [0],
            },
            {
                "id": "t2",
                "query": "সুন্দরবন কোথায় অবস্থিত?",
                "title": "সুন্দরবন",
                "passages": ["সুন্দরবন বিশ্বের বৃহত্তম ম্যানগ্রোভ বন।"],
                "passage_annotations": [0],
            },
        ],
    )

    report_path = tmp_path / "audit.json"
    report = run_audit(sources_dir=sources, report_path=report_path)
    assert {"esci-en", "swim-ir-bn", "tydiqa-bn"} <= set(report["sources"])

    assert report["sources"]["esci-en"]["exact_hits"] == 1
    assert report["sources"]["esci-en"]["buckets"]["query"]["exact"] == 1

    swim = report["sources"]["swim-ir-bn"]
    assert swim["buckets"]["pair_query"]["exact"] == 1
    assert swim["buckets"]["pair_titled_text"]["exact"] == 1

    tydi = report["sources"]["tydiqa-bn"]
    assert tydi["buckets"]["item_query"]["exact"] == 1
    assert tydi["buckets"]["item_titled_passage"]["exact"] == 1

    bad_pairs = sources / "bad-pairs"
    write_jsonl(bad_pairs / "pairs.jsonl", [{"id": "x", "foo": "bar"}])
    with pytest.raises(ValueError, match="expected bn\\+\\(en\\|banglish\\) or query\\+text"):
        list(_iter_source_records(sources, "bad-pairs"))
