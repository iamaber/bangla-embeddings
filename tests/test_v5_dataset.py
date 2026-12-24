"""Tests for appending leakage-filtered ESCI rows to the v4 training dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scripts.build_distill_corpus import verify_prepared
from scripts.build_v5_dataset import build_v5_dataset
from scripts.check_leakage import EvalDenyIndex
from tests.conftest import (
    c_row,
    make_prepared_parent,
    manifest_entry,
    read_jsonl,
    stage_retrieval,
    stage_source,
)


def _setup_v5(
    tmp_path: Path,
    *,
    wands_docs: list[tuple[str, str]],
    wands_queries: list[tuple[str, str]] | None = None,
    esci_queries: list[dict[str, Any]],
    esci_docs: list[tuple[str, str]],
    esci_qrels: list[dict[str, Any]],
    extra_distill: list[dict[str, Any]] | None = None,
    extra_contrastive_negatives: list[str] | None = None,
    extra_licenses: dict[str, Any] | None = None,
    parent_wands_exclusion: dict[str, Any] | None = None,
) -> tuple[Path, Path, dict[str, list[dict[str, Any]]]]:
    sources = tmp_path / "sources"
    wands_m = stage_retrieval(
        sources / "wands-en", docs=wands_docs, queries=wands_queries, license_name="MIT"
    )
    stage_source(
        sources / "esci-en",
        {
            "queries.jsonl": esci_queries,
            "documents.jsonl": [{"id": i, "text": t} for i, t in esci_docs],
            "qrels.jsonl": esci_qrels,
        },
        extra={
            "license_url": "https://github.com/amazon-science/esci-data/blob/x/LICENSE",
            "inputs": [{"url": "https://example.test/examples.parquet", "sha256": "ab" * 32}],
        },
    )
    parent_rows = {
        "distill": [
            {"id": "d1", "text": "Dhaka is the capital of Bangladesh.", "source": "s"},
            *(extra_distill or ()),
        ],
        "parallel": [
            {"id": "p1", "source_text": "amar desh", "target_text": "আমার দেশ", "source": "s"}
        ],
        "anchors": [{"id": "a1", "text": "Dhaka city", "source": "s", "role": "passage"}],
        "contrastive": [
            c_row(
                "c1",
                "capital of bangladesh",
                "Dhaka is the capital of Bangladesh.",
                ["Chattogram is a port city.", *(extra_contrastive_negatives or ())],
                lang="en",
                **(
                    {"grades": [2, 0], "teacher_neg_scores": [1.5, -0.5]}
                    if extra_contrastive_negatives
                    else {}
                ),
            )
        ],
    }
    wands_ref = manifest_entry(wands_m, "MIT")
    parent = make_prepared_parent(
        tmp_path / "prepared" / "v4",
        parent_rows,
        {"s": wands_ref, **(extra_licenses or {})},
        allowed_licenses=["Apache-2.0", "MIT"],
        extra={
            **(
                {"wands_eval_corpus_exclusion": parent_wands_exclusion}
                if parent_wands_exclusion is not None
                else {}
            ),
            "excluded": {"stale_v4_counter": 9},
        },
    )
    return sources, parent, parent_rows


def test_build_v5_drops_wands_matching_esci_rows_and_keeps_schema(tmp_path: Path) -> None:
    wands_doc = (
        "Title: solid oak dining table | Category: Dining Tables | Attributes: walnut finish"
    )
    lamp = "Title: brass floor lamp | Brand: Lumo | Details: 60 inch adjustable reading lamp"
    shade = "Title: linen lamp shade | Brand: Lumo | Details: drum shade for table lamps"
    mug = "Title: ceramic coffee mug | Brand: Brewly | Details: 12 oz dishwasher safe"
    sources, parent, parent_rows = _setup_v5(
        tmp_path,
        wands_docs=[("w1", wands_doc)],
        esci_queries=[
            {"id": "1", "text": "brass floor lamp", "split": "train"},
            {"id": "2", "text": "oak dining table", "split": "train"},
        ],
        esci_docs=[
            ("p-lamp", lamp),
            ("p-shade", shade),
            ("p-mug", mug),
            ("p-wands", wands_doc.upper() + "!"),
        ],
        esci_qrels=[
            {"query_id": q, "document_id": d, "label": lbl, "grade": g}
            for q, d, lbl, g in (
                ("1", "p-lamp", "E", 3),
                ("1", "p-shade", "S", 2),
                ("1", "p-mug", "I", 0),
                ("2", "p-wands", "E", 3),
                ("2", "p-mug", "I", 0),
            )
        ],
        parent_wands_exclusion={"wands_fully_held_out": False, "audited_docs": 1},
    )
    output = tmp_path / "prepared" / "v5"
    manifest = build_v5_dataset(parent, output, EvalDenyIndex(), sources_dir=sources, root=parent)
    verify_prepared(output, root=parent)

    contrastive = read_jsonl(output / "contrastive_train.jsonl")
    assert contrastive[0] == parent_rows["contrastive"][0]
    assert [r for r in contrastive if r["source"] == "esci-en"] == [
        c_row("esci-en:1:p-lamp", "brass floor lamp", lamp, [mug], lang="en", source="esci-en")
    ]
    all_texts = [
        r["text"]
        for n in ("distill_corpus.jsonl", "teacher_anchors.jsonl")
        for r in read_jsonl(output / n)
    ]
    assert all("SOLID OAK" not in t.upper() for t in all_texts)
    anchors = [r for r in read_jsonl(output / "teacher_anchors.jsonl") if r["source"] == "esci-en"]
    assert anchors and all(set(r) == {"id", "text", "source", "role"} for r in anchors)
    assert (output / "parallel_distill.jsonl").read_bytes() == (
        parent / "parallel_distill.jsonl"
    ).read_bytes()
    dropped = manifest["esci_en"]["dropped_rows_by_file"]
    assert dropped["contrastive_train.jsonl"]["wands_exact"] == 1
    assert dropped["distill_corpus.jsonl"]["wands_exact"] == 1
    # A stale parent value is overridden; other parent keys survive.
    assert manifest["wands_eval_corpus_exclusion"] == {
        "wands_fully_held_out": True,
        "audited_docs": 1,
    }


def test_build_v5_filters_near_wands_queries_and_prunes_source_licenses(tmp_path: Path) -> None:
    leaked_text = "this parent row matches an eval item added after v4 was built"
    p_clean = "Title: brass floor lamp | Brand: Lumo | Details: adjustable reading lamp"
    p_stool = "Title: wooden bar stool | Brand: Craft | Details: solid pine counter stool"
    p_neg = "Title: ceramic coffee mug | Brand: Brewly | Details: 12 oz dishwasher safe"
    wands_ref = manifest_entry(
        stage_retrieval(tmp_path / "ref", docs=[("x", "x")], license_name="MIT"), "MIT"
    )
    sources, parent, _ = _setup_v5(
        tmp_path,
        wands_docs=[("w1", "Title: oak dining table | Category: Dining")],
        wands_queries=[("wq1", "Bar Stool with Backrest")],
        esci_queries=[
            {"id": str(i), "text": t, "split": "train"}
            for i, t in enumerate(
                (
                    "bar stool with backrest black",
                    "backrest bar stool with",
                    "wooden bar stool",
                    "brass floor lamp",
                ),
                1,
            )
        ],
        esci_docs=[("p-clean", p_clean), ("p-stool", p_stool), ("p-neg", p_neg)],
        esci_qrels=[
            {"query_id": q, "document_id": d, "label": lbl, "grade": g}
            for q, pos in (("1", "p-stool"), ("2", "p-stool"), ("3", "p-stool"), ("4", "p-clean"))
            for d, lbl, g in ((pos, "E", 3), ("p-neg", "I", 0))
        ],
        extra_distill=[
            {"id": "d-leaked", "text": leaked_text, "source": "leaked-parent"},
            {
                "id": "d-wands-doc",
                "text": "Title: oak dining table | Category: Dining",
                "source": "s",
            },
            {"id": "d-wands-src", "text": "unrelated parent row", "source": "wands_train"},
        ],
        extra_contrastive_negatives=["Title: oak dining table | Category: Dining"],
        extra_licenses={
            "leaked-parent": wands_ref,
            "wands_train": wands_ref,
            "legacy-nc": {
                "license": "CC-BY-NC-4.0",
                "manifest": "data/sources/legacy/manifest.json",
                "sha256": "0" * 64,
            },
        },
    )
    index = EvalDenyIndex()
    index.add("eval-new", "judged_doc", "e1", leaked_text)

    output = tmp_path / "prepared" / "v5"
    manifest = build_v5_dataset(parent, output, index, sources_dir=sources, root=parent)
    verify_prepared(output, root=parent)

    expected = {"wooden bar stool", "brass floor lamp"}
    assert {
        r["query"]
        for r in read_jsonl(output / "contrastive_train.jsonl")
        if r["source"] == "esci-en"
    } == expected
    assert {
        r["text"]
        for r in read_jsonl(output / "teacher_anchors.jsonl")
        if r["source"] == "esci-en" and r["role"] == "query"
    } == expected
    assert {
        r["text"]
        for r in read_jsonl(output / "distill_corpus.jsonl")
        if r["id"].startswith("esci-en-q:")
    } == expected
    dropped = manifest["esci_en"]["dropped_rows_by_file"]
    for fname in ("contrastive_train.jsonl", "teacher_anchors.jsonl", "distill_corpus.jsonl"):
        assert dropped[fname]["wands_query_jaccard"] == 2
    assert (
        manifest["esci_en"]["wands_query_jaccard_threshold"],
        manifest["esci_en"]["wands_query_jaccard_set_size"],
        set(manifest["source_licenses"]),
    ) == (0.6, 1, {"s", "esci-en"})
    assert "excluded" not in manifest
    # The parent manifest omits this key entirely.
    assert manifest["wands_eval_corpus_exclusion"]["wands_fully_held_out"] is True
    assert all(
        r["id"] not in {"d-leaked", "d-wands-doc", "d-wands-src"}
        for r in read_jsonl(output / "distill_corpus.jsonl")
    )
    assert manifest["parent_rows_removed_by_current_eval_index"]["distill_corpus.jsonl"] == {
        "rows": 1,
        "negatives": 0,
    }
    assert manifest["parent_rows_removed_by_wands_exclusion"]["distill_corpus.jsonl"] == {
        "rows": 2,
        "negatives": 0,
    }
    assert manifest["parent_rows_removed_by_current_eval_index"]["contrastive_train.jsonl"] == {
        "rows": 0,
        "negatives": 0,
    }
    assert manifest["parent_rows_removed_by_wands_exclusion"]["contrastive_train.jsonl"] == {
        "rows": 0,
        "negatives": 1,
    }
    c1 = next(r for r in read_jsonl(output / "contrastive_train.jsonl") if r["id"] == "c1")
    assert c1["negatives"] == ["Chattogram is a port city."]
    assert c1["grades"] == [2]
    assert c1["teacher_neg_scores"] == [1.5]
