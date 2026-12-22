from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_leakage import (
    EvalDenyIndex,
    _iter_source_records,
    audit_records,
    build_eval_index,
    canonicalize,
    run_audit,
)
from scripts.common import write_jsonl, write_manifest
from scripts.verify_sources import verify
from tests.conftest import read_json, read_jsonl, stage_retrieval, stage_source


def test_verify_grade_scale_corpus_and_pairs(tmp_path: Path) -> None:
    sources = tmp_path / "sources"
    stage_retrieval(sources / "corpus", docs=[("d1", "বাংলা উইকিপিডিয়া"), ("d2", "দ্বিতীয়")])
    eval_m = stage_retrieval(
        sources / "eval",
        queries=[("q1", "বাংলা প্রশ্ন?")],
        queries_latn=[("q1", "bangla proshno?")],
        qrels=[("q1", "d1", 1), ("q1", "d2", 0)],
        extra={"corpus_source": "../corpus", "grade_scale": [0, 1]},
    )
    summary, counts = verify(eval_m, sources_root=sources)
    assert "Apache-2.0" in summary and counts == {
        "queries.jsonl": 1,
        "queries_latn.jsonl": 1,
        "qrels.jsonl": 2,
    }

    bad1 = stage_retrieval(
        sources / "bad1",
        queries=[("q1", "বাংলা?")],
        qrels=[("q1", "missing", 1)],
        extra={"corpus_source": "../corpus", "grade_scale": [1]},
    )
    with pytest.raises(ValueError, match="dangling judgment"):
        verify(bad1, sources_root=sources)

    bad2 = stage_retrieval(
        sources / "bad2",
        queries=[("q1", "বাংলা?")],
        queries_latn=[("q2", "bangla")],
        qrels=[("q1", "d1", 1)],
        extra={"corpus_source": "../corpus", "grade_scale": [1]},
    )
    with pytest.raises(ValueError, match="IDs do not match"):
        verify(bad2, sources_root=sources)

    (sources / "bad2" / "LICENSE").write_text("mit", encoding="utf-8")
    write_manifest(bad2, read_json(bad2) | {"files": {"LICENSE": {}}})
    with pytest.raises(ValueError, match="invalid sha256"):
        verify(bad2, sources_root=sources)

    for name, row in (
        ("en", {"id": "p1", "bn": "আমি ভালো আছি", "en": "I am fine"}),
        ("bl", {"id": "p1", "bn": "আমি ভালো আছি", "banglish": "ami valo achi"}),
    ):
        assert verify(stage_source(sources / name, {"pairs.jsonl": [row]}), sources_root=sources)[
            1
        ] == {"pairs.jsonl": 1}
    with pytest.raises(ValueError, match="wrong scripts"):
        verify(
            stage_source(
                sources / "badp",
                {"pairs.jsonl": [{"id": "p1", "bn": "not bengali", "banglish": "ami valo"}]},
            ),
            sources_root=sources,
        )


def test_leakage_audit_joiners_siblings_path_escape_and_run_audit(tmp_path: Path) -> None:
    idx = EvalDenyIndex()
    du = (
        "ঢাকা বিশ্ববিদ্যালয় ১৯২১ সালের ১ জুলাই পূর্ব বাংলার প্রথম বিশ্ববিদ্যালয় হিসেবে "
        "প্রতিষ্ঠিত হয় এবং শিক্ষাক্ষেত্রে গুরুত্বপূর্ণ ভূমিকা রাখে।"
    )
    idx.add("eval-set", "query", "eq1", "Dhaka University kobe protisthito hoy?")
    idx.add("eval-set", "judged_doc", "ed1", du)
    rep = audit_records(
        idx,
        [
            ("query", "exact", "  dhaka university   kobe protisthito hoy  "),
            ("document", "shingle", du[:-1] + " বলে জানা যায়।"),
            ("document", "clean", "চট্টগ্রাম বন্দর প্রধান সমুদ্রবন্দর।"),
        ],
    )
    assert (rep["scanned"], rep["exact_hits"], rep["shingle_hits"], rep["total_hits"]) == (
        3,
        1,
        1,
        2,
    )
    assert canonicalize("আমি") != canonicalize("আম")
    for j in ("\u200c", "\u200d"):
        ji = EvalDenyIndex()
        ji.add("indicqa-bn-eval", "query", "held", f"ক্{j}ষ কে ছিলেন?")
        assert (
            audit_records(
                ji, [("query", "dup", "ক্ষ কে ছিলেন?"), ("query", "diff", "ক্ষ কী ছিলেন?")]
            )["total_hits"]
            == 1
        )

    sources = tmp_path / "sources"
    eval_body = "ঢাকা বাংলাদেশের রাজধানী এবং সবচেয়ে বড় শহর।"
    stage_retrieval(sources / "miracl-bn-corpus", docs=[("100#0", f"ঢাকা | {eval_body}")])
    stage_retrieval(
        sources / "miracl-bn-dev",
        queries=[("mq1", "ঢাকা কোন দেশের রাজধানী?")],
        qrels=[("mq1", "100#0", 1)],
        extra={"corpus_source": "../miracl-bn-corpus"},
    )
    stage_retrieval(
        sources / "mrtydi-bn-test",
        queries=[("m1", "ঢাকা কোথায়?")],
        docs=[("500#0", "ঢাকা | রাজধানী"), ("500#1", "ঢাকা | লালবাগ কেল্লা"), ("600#0", "খুলনা | বিভাগীয় শহর")],
        qrels=[("m1", "500#0", 1)],
    )
    stage_retrieval(
        sources / "belebele-bn",
        queries=[("b1", "পিতলের ল্যাম্প কোথায়?")],
        queries_latn=[("b1", "brass floor lamp")],
        docs=[("bd1", "বেলেবেলে অনুচ্ছেদ")],
        qrels=[("b1", "bd1", 1)],
    )
    stage_retrieval(
        sources / "indicqa-bn-eval",
        queries=[("iq-1", "মঙ্গল পাণ্ডে কে ছিলেন?")],
        docs=[("id-1", "সিপাহী বিদ্রোহের সৈনিক")],
        qrels=[("iq-1", "id-1", 1)],
    )
    stage_source(
        sources / "banglatlit-bn-test",
        {"pairs.jsonl": [{"id": "bt-1", "bn": "আমার সোনার বাংলা", "banglish": "amar sonar bangla"}]},
    )

    # Strict audit fails when a held-out eval source (dakshina-bn-test) is missing.
    with pytest.raises(ValueError, match="dakshina-bn-test"):
        run_audit(sources_dir=sources, report_path=tmp_path / "audit-fail.json")

    stage_source(
        sources / "dakshina-bn-test",
        {"pairs.jsonl": [{"id": "dk-1", "bn": "বাংলা ভাষা সুন্দর", "banglish": "bangla bhasha sundor"}]},
    )
    built = build_eval_index(sources)
    assert "500" in built.held_out_articles and "600" not in built.held_out_articles
    assert built.match("ঢাকা | লালবাগ কেল্লা")["eval_kind"] == "article_passage"
    assert built.match("মঙ্গল পাণ্ডে কে ছিলেন?")["eval_source"] == "indicqa-bn-eval"
    assert built.match("amar sonar bangla")["eval_source"] == "banglatlit-bn-test"

    write_jsonl(
        sources / "esci-en" / "queries.jsonl",
        [{"id": "1", "text": "brass floor lamp"}, {"id": "2", "text": "ceramic coffee mug"}],
    )
    write_jsonl(
        sources / "esci-en" / "documents.jsonl", [{"id": "p1", "text": "Title: ceramic coffee mug"}]
    )
    write_jsonl(
        sources / "swim-ir-bn" / "pairs.jsonl",
        [
            {
                "id": "bengali_100#0",
                "article_id": "100",
                "title": "ঢাকা",
                "query": "ঢাকা কোন দেশের রাজধানী?",
                "text": eval_body,
            }
        ],
    )
    write_jsonl(
        sources / "tydiqa-bn" / "items.jsonl",
        [
            {
                "id": "t1",
                "query": "ঢাকা কোন দেশের রাজধানী?",
                "title": "ঢাকা",
                "passages": [eval_body],
                "passage_annotations": [0],
            }
        ],
    )

    audit = run_audit(sources_dir=sources, report_path=tmp_path / "audit.json")
    assert audit["sources"]["esci-en"]["buckets"]["query"]["exact"] == 1
    assert audit["sources"]["swim-ir-bn"]["buckets"]["pair_titled_text"]["exact"] == 1
    assert audit["sources"]["tydiqa-bn"]["buckets"]["item_titled_passage"]["exact"] == 1
    assert "banglatlit-bn-train" in audit["skipped_sources"]

    # Verify download_url cleans up its .part file on mid-stream failure.
    from scripts import common as common_mod

    class _BoomResp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, _n=-1):
            raise OSError("network reset")

    dl_target = tmp_path / "dl.bin"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(common_mod.urllib.request, "urlopen", lambda *a, **k: _BoomResp())
        with pytest.raises(OSError, match="network reset"):
            common_mod.download_url("https://example.org/file", dl_target)
    assert not dl_target.exists() and not dl_target.with_suffix(".bin.part").exists()

    write_jsonl(sources / "bad-pairs" / "pairs.jsonl", [{"id": "x", "foo": "bar"}])
    with pytest.raises(ValueError, match="expected bn\\+\\(en\\|banglish\\) or query\\+text"):
        list(_iter_source_records(sources, "bad-pairs"))
    write_manifest(
        sources / "miracl-bn-dev" / "manifest.json",
        {"source": "miracl-bn-dev", "corpus_source": "../../outside"},
    )
    with pytest.raises(ValueError, match="escapes"):
        build_eval_index(sources)


def test_fetch_esci_en_product_text_and_cli_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts import fetch_esci_en

    assert fetch_esci_en.MAX_PRODUCT_CHARS == 2400
    bullets = (
        "Solid brushed brass base with weighted ring\n"
        "Includes warm LED bulb and linen drum shade\n"
        "60 inch height with foot pedal switch"
    )
    desc = (
        "<p>Handcrafted <b>floor lamp</b> &amp; reading light. "
        + ("Extra durable UL socket. " * 6)
        + "</p>"
    )
    formatted = fetch_esci_en.product_text("Brass Floor Lamp", "Lumo", bullets, desc)
    assert (
        300 < len(formatted) <= 2400
        and "Description: Handcrafted floor lamp & reading light" in formatted
        and "<b>" not in formatted
    )
    assert (
        len(fetch_esci_en.product_text("Brass Floor Lamp", "Lumo", bullets, desc, max_chars=120))
        <= 120
    )
    with pytest.raises(ValueError, match="positive"):
        fetch_esci_en.product_text("Brass Floor Lamp", "Lumo", bullets, desc, max_chars=0)

    ex_pq, prod_pq = tmp_path / "examples.parquet", tmp_path / "products.parquet"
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
        ex_pq,
    )
    pq.write_table(
        pa.table(
            {
                "product_id": ["B001"],
                "product_title": ["Brass Floor Lamp"],
                "product_brand": ["Lumo"],
                "product_bullet_point": [bullets],
                "product_description": [desc],
                "product_locale": ["us"],
            }
        ),
        prod_pq,
    )
    out_dir = tmp_path / "sources" / "esci-en"
    monkeypatch.setattr(fetch_esci_en, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(
        fetch_esci_en, "download", lambda n, _: ex_pq if "examples" in n else prod_pq
    )
    fetch_esci_en.main(["--max-product-chars", "160"])
    docs = read_jsonl(out_dir / "documents.jsonl")
    assert len(docs) == 1 and 100 < len(docs[0]["text"]) <= 160
    assert "capped at 160 chars" in read_json(out_dir / "manifest.json")["product_text"]
    with pytest.raises(SystemExit) as exc:
        fetch_esci_en.main(["--max-product-chars", "0"])
    assert exc.value.code == 2
