"""Network-free tests for the TyDi QA Bengali row builder and held-out title extraction."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import fetch_tydiqa_bn as tydi
from tests.conftest import stage_retrieval


def _passage(n: int) -> str:
    return f"বাংলা অনুচ্ছেদ নম্বর {n} " + "শব্দ " * 10


def test_extract_passages_uses_utf8_byte_offsets() -> None:
    first, second = "বাংলা ভাষা", "ঢাকা  শহর"
    text = f"{first}\n{second}"
    split = len(first.encode("utf-8"))
    assert tydi.extract_passages(text, [0, split + 1], [split, len(text.encode("utf-8"))]) == [
        first,
        "ঢাকা শহর",
    ]


def test_build_row_picks_majority_positive_and_nearest_clean_negatives() -> None:
    passages = [_passage(i) for i in range(12)]
    passages[3], passages[6], passages[7] = "ছোট", passages[4], "leak " + passages[7]
    item = {
        "id": "abc",
        "query": "ঢাকা কোথায়?",
        "title": "ঢাকা",
        "url": "https://bn.wikipedia.org/wiki/ঢাকা",
        "passage_annotations": [5, 5, 2, -1],
        "passages": passages,
    }
    row, stats = tydi.build_row(item, lambda t: "miracl-bn-dev:judged_doc" if "leak" in t else None)
    assert row is not None and row["positive"] == f"ঢাকা | {passages[5]}"
    assert row["negatives"] == [f"ঢাকা | {passages[j]}" for j in (4, 8, 1, 9, 0, 10, 11)]
    assert (row["lang"], row["source"], row["id"]) == (
        "bn",
        "tydiqa-bn-train",
        "tydiqa-bn-train:abc",
    )
    assert (
        stats["negative_length"],
        stats["negative_duplicate"],
        stats["deny_negative:miracl-bn-dev:judged_doc"],
    ) == (1, 1, 1)


def test_build_row_drops_unanswered_and_denied_positive() -> None:
    item = {
        "id": "x",
        "query": "q?",
        "title": "t",
        "url": "u",
        "passage_annotations": [-1, -1],
        "passages": [_passage(0), _passage(1)],
    }
    row, stats = tydi.build_row(item, lambda _: None)
    assert row is None and stats["no_passage_answer"] == 1
    item["passage_annotations"] = [1, 0]
    row, stats = tydi.build_row(item, lambda t: "src:kind" if _passage(0) in t else None)
    assert row is None and stats["deny_positive:src:kind"] == 1


def test_held_out_titles_handles_arbitrary_json_key_order(tmp_path: Path) -> None:
    sources = tmp_path / "sources"
    corpus = sources / "miracl-bn-corpus"
    stage_retrieval(corpus, docs=[])
    # Write JSON with "text" before "id" to prove JSON parsing works regardless of key order.
    (corpus / "documents.jsonl").write_text(
        json.dumps({"text": "পদ্মা সেতু | পদ্মা নদীর উপর সেতু", "id": "42#0"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    stage_retrieval(
        sources / "miracl-bn-dev",
        queries=[],
        qrels=[],
        extra={"corpus_source": "../miracl-bn-corpus"},
    )
    stage_retrieval(sources / "mrtydi-bn-test", docs=[], queries=[], qrels=[])
    titles, mapped = tydi.held_out_titles(sources, {"42"})
    assert mapped == 1 and "পদ্মা সেতু" in titles


def test_tydi_and_swim_build_rows_enforce_article_title_and_raw_body_guards(tmp_path: Path) -> None:
    from scripts import fetch_swim_ir_bn as swim
    from scripts.common import write_jsonl
    from tests.test_split_builder import _make_sources

    sources, _ = _make_sources(tmp_path)
    # Give held-out MIRACL doc a title so TyDi's held-out title guard is exercised.
    c_path = sources / "miracl-bn-dev" / "documents.jsonl"
    write_jsonl(
        c_path,
        [
            {"id": "hold-page#0", "text": "পদ্মা সেতু | evaluation passage text"},
            {"id": "hold-page#1", "text": "separate paragraph from the held article"},
        ],
    )
    existing = tmp_path / "existing.jsonl"
    write_jsonl(
        existing,
        [
            {
                "id": "e1",
                "query": "পুরনো প্রশ্ন কোথায়?",
                "positive": "x",
                "negatives": [],
                "lang": "bn",
                "source": "s",
            }
        ],
    )

    tydi_items = [
        {
            "id": "t-title",
            "query": "পদ্মা নিয়ে প্রশ্ন?",
            "title": "পদ্মা সেতু",
            "url": "u1",
            "passage_annotations": [0],
            "passages": [_passage(1)],
        },
        {
            "id": "t-raw",
            "query": "নতুন প্রশ্ন এক?",
            "title": "অন্য শিরোনাম",
            "url": "u2",
            "passage_annotations": [0],
            "passages": ["separate paragraph from the held article"],
        },
        {
            "id": "t-dup",
            "query": "পুরনো প্রশ্ন কোথায়?",
            "title": "পরিষ্কার",
            "url": "u2b",
            "passage_annotations": [0],
            "passages": [_passage(5)],
        },
        {
            "id": "t-ok",
            "query": "নতুন প্রশ্ন দুই?",
            "title": "পরিষ্কার",
            "url": "u3",
            "passage_annotations": [0],
            "passages": [_passage(2)],
        },
    ]
    t_rows, t_stats = tydi.build_rows(tydi_items, existing=[existing], sources_dir=sources)
    assert [r["id"] for r in t_rows] == ["tydiqa-bn-train:t-ok"]
    assert t_stats["existing_query_overlap_by_source"] == {"s": 1}

    swim_pairs = [
        {
            "id": "bengali_hold-page#9",
            "article_id": "hold-page",
            "title": "অন্য",
            "query": "নতুন বাংলা প্রশ্ন কয়টি?",
            "text": _passage(3),
        },
        {
            "id": "bengali_900#0",
            "article_id": "900",
            "title": "অন্য",
            "query": "আরেকটি বাংলা প্রশ্ন কী?",
            "text": "separate paragraph from the held article",
        },
        {
            "id": "bengali_902#0",
            "article_id": "902",
            "title": "সঠিক",
            "query": "পুরনো প্রশ্ন কোথায়?",
            "text": _passage(6),
        },
        {
            "id": "bengali_901#0",
            "article_id": "901",
            "title": "সঠিক",
            "query": "বাংলাদেশের প্রধান নদী কোনটি?",
            "text": _passage(4),
        },
    ]
    s_rows, s_stats, _ = swim.build_rows(
        swim_pairs, existing=existing, sources_dir=sources, seed=0, sample=10
    )
    assert [r["id"] for r in s_rows] == ["swim-ir-bn:bengali_901#0"]
    assert (
        s_stats["after_eval_deny_positive"] == 2 and s_stats["after_existing_train_query"] == 1
    )
