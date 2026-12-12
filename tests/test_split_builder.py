"""Focused tests for Banglish views and split leakage checks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_training_splits import _hash_order, build_training_splits
from scripts.check_leakage import build_eval_index, index_wands_holdout
from scripts.common import sha256_file, write_jsonl, write_manifest
from scripts.generate_banglish_views import STYLES, generate_training_views, romanize
from scripts.sanitize_training_inputs import main as sanitize_main
from scripts.sanitize_training_inputs import sanitize

ROOT = Path(__file__).resolve().parents[1]


def _stage(path: Path, name: str, rows: list[dict], *, extra: dict | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    meta = write_jsonl(path / name, rows)
    write_manifest(
        path / "manifest.json",
        {
            "source": path.name,
            "license": "CC0-1.0",
            "split": "train",
            "files": {name: meta},
            **(extra or {}),
        },
    )


def _manifest(path: Path, **values: object) -> None:
    write_manifest(path / "manifest.json", {"source": path.name, "license": "CC0-1.0", **values})


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _make_sources(root: Path) -> tuple[Path, str]:
    src = root / "sources"
    src.mkdir()
    exact = "HOCKEY! JERSEY"
    shingle = "amber birch cedar dogwood elm fir gum hazel ivy juniper kapok larch"
    eval_qs = [{"id": "held-q", "text": "hockey jersey"}, {"id": "held-long", "text": shingle}]
    eval_docs = [
        {"id": "hold-page#0", "text": "evaluation passage text"},
        {"id": "hold-page#1", "text": "separate paragraph from the held article"},
    ]
    dev = src / "miracl-bn-dev"
    _stage(dev, "queries.jsonl", eval_qs)
    write_jsonl(
        dev / "qrels.jsonl",
        [
            {"query_id": "held-q", "document_id": "hold-page#0", "grade": 1},
            {"query_id": "held-long", "document_id": "hold-page#0", "grade": 1},
        ],
    )
    write_jsonl(dev / "documents.jsonl", eval_docs)
    _manifest(
        dev,
        corpus_source=".",
        files={
            "queries.jsonl": {"sha256": sha256_file(dev / "queries.jsonl"), "records": 2},
            "qrels.jsonl": {"sha256": sha256_file(dev / "qrels.jsonl"), "records": 2},
            "documents.jsonl": {"sha256": sha256_file(dev / "documents.jsonl"), "records": 2},
        },
    )
    for name in ("mrtydi-bn-test", "belebele-bn", "indicqa-bn-eval"):
        held = src / name
        _stage(held, "queries.jsonl", [{"id": f"{name}-q", "text": f"held query for {name}"}])
        write_jsonl(held / "documents.jsonl", [{"id": f"{name}-d", "text": f"context for {name}"}])
        write_jsonl(
            held / "qrels.jsonl",
            [{"query_id": f"{name}-q", "document_id": f"{name}-d", "grade": 1}],
        )
        if name == "belebele-bn":
            write_jsonl(
                held / "queries_latn.jsonl",
                [{"id": f"{name}-q", "text": "romanized reading test query"}],
            )
    for name in ("dakshina-bn-test", "banglatlit-bn-test"):
        _stage(
            src / name,
            "pairs.jsonl",
            [{"id": f"{name}-pair", "bn": f"পরীক্ষার বাক্য {name}", "banglish": f"test pair {name}"}],
            extra={"split": "test"},
        )

    corpus = src / "miracl-bn-corpus"
    train_docs = [
        {"id": "clean-page#0", "text": "একটি পরিষ্কার ইতিবাচক বাংলা নথি"},
        {"id": "clean-page#1", "text": "একটি পরিষ্কার নেতিবাচক বাংলা নথি"},
        {"id": "leak-page#0", "text": exact},
        {"id": "leak-page#1", "text": "পরিষ্কার মনে হলেও একই নিবন্ধের অন্য অংশ"},
        {
            "id": "near-page#0",
            "text": "zamber birch cedar dogwood elm fir gum hazel ivy juniper kapok larch",
        },
    ]
    _stage(corpus, "documents.jsonl", train_docs)
    train = src / "miracl-bn-train"
    _stage(
        train,
        "queries.jsonl",
        [
            {"id": "clean-q", "text": "বাংলা প্রশ্ন কোথায়"},
            {"id": "exact-q", "text": "hockey jersey"},
            {
                "id": "near-q",
                "text": "zamber birch cedar dogwood elm fir gum hazel ivy juniper kapok larch",
            },
            {"id": "held-q", "text": "পরিষ্কার অন্য প্রশ্ন"},
            {"id": "orphan-q", "text": "পরিষ্কার প্রশ্ন যার নথি নেই"},
        ],
        extra={"corpus_source": "../miracl-bn-corpus"},
    )
    write_jsonl(
        train / "qrels.jsonl",
        [
            {"query_id": "clean-q", "document_id": "clean-page#0", "grade": 1},
            {"query_id": "clean-q", "document_id": "clean-page#1", "grade": 0},
            {"query_id": "exact-q", "document_id": "clean-page#0", "grade": 1},
            {"query_id": "near-q", "document_id": "clean-page#0", "grade": 1},
            {"query_id": "held-q", "document_id": "clean-page#0", "grade": 1},
            {"query_id": "orphan-q", "document_id": "leak-page#1", "grade": 1},
            {"query_id": "orphan-q", "document_id": "leak-page#0", "grade": 0},
        ],
    )
    _manifest(
        train, corpus_source="../miracl-bn-corpus", files={"queries.jsonl": {}, "qrels.jsonl": {}}
    )

    wands = src / "wands-en"
    queries = [{"id": f"wq-{i}", "text": f"search item number {i}"} for i in range(10)]
    products = [{"id": f"wp-{i}", "text": f"product listing number {i}"} for i in range(10)]
    _stage(wands, "queries.jsonl", queries)
    write_jsonl(wands / "documents.jsonl", products)
    write_jsonl(
        wands / "qrels.jsonl",
        [{"query_id": f"wq-{i}", "document_id": f"wp-{i}", "grade": 2} for i in range(10)],
    )
    _manifest(
        wands, files={name: {} for name in ("queries.jsonl", "documents.jsonl", "qrels.jsonl")}
    )

    _stage(
        src / "openslr53-bn",
        "transcripts.jsonl",
        [
            {"id": "exact", "text": exact},
            {
                "id": "near",
                "text": "zamber birch cedar dogwood elm fir gum hazel ivy juniper kapok larch",
            },
            {
                "id": "control",
                "text": "zamber yirch cedar dogwood elm fir gum hazel ivy juniper kapok larch",
            },
            {"id": "clean", "text": "এটি একটি পরিষ্কার বাক্য"},
        ],
    )
    ecom = src / "ecomreviews-bd"
    groups = [f"reserve-{i}" for i in range(5)]
    reserve = _hash_order(groups)[0]
    leaky_group = "leaky"
    while _hash_order([*groups, leaky_group])[0] != reserve:
        leaky_group += "x"
    ecom_rows = [
        {"id": "leak", "text": exact, "product_group": leaky_group},
        {"id": "sibling", "text": "সেই পণ্যের পরিষ্কার রিভিউ", "product_group": leaky_group},
    ]
    ecom_rows += [
        {"id": f"r-{i}", "text": f"clean commerce review {i}", "product_group": groups[i]}
        for i in range(5)
    ]
    ecom_rows += [
        {"id": "reserve-sibling", "text": "another clean review", "product_group": reserve}
    ]
    _stage(ecom, "reviews.jsonl", ecom_rows)
    _stage(
        src / "banglatok-reuse" / "wikipedia-bn",
        "documents.jsonl",
        [
            {"id": "wiki", "text": "অন্যান্য পরিচ্ছন্ন বাংলা লেখা", "group": "wiki-bn:hold-page"},
            {"id": "wiki-clean", "text": "স্বাধীন পরিষ্কার বাংলা নিবন্ধ", "group": "wiki-bn:other-page"},
        ],
    )
    _stage(
        src / "banglatok-reuse" / "tatoeba-bn-en",
        "pairs.jsonl",
        [
            {"id": "leaky-pair", "bn": "পরিষ্কার বাংলা বাক্য", "en": "hockey jersey"},
            {"id": "clean-pair", "bn": "আমি বাড়ি যাই", "en": "I am going home"},
        ],
    )
    _stage(
        src / "dakshina-bn-dev",
        "pairs.jsonl",
        [{"id": "dak-clean", "bn": "তুমি কোথায় যাও", "banglish": "tumi kothay jao"}],
    )
    _stage(
        src / "bnsentmix-bn",
        "documents.jsonl",
        [{"id": "optional", "text": "optional mixed clean example"}],
    )
    return src, exact


def test_phonetic_views_denied_ids_and_tier1b_output(tmp_path: Path) -> None:
    text = "ভালো শিশু চাঁদ চীন ২০২৬।"
    views = {style: romanize(text, style, seed=7) for style in STYLES}
    assert len(set(views.values())) == 3
    assert all(value.isascii() for value in views.values())
    assert "bhalo" in views["standard"] and "valo" in views["colloquial_bd"]
    assert "shishu" in views["standard"] and "sisu" in views["colloquial_bd"]
    assert "chand" in views["standard"] and "cand" in views["colloquial_bd"]
    assert "cheen" in views["standard"] and "cin" in views["colloquial_bd"]
    assert views["standard"].endswith("2026.")
    assert romanize("কমলা", "standard") == "komola"
    assert romanize("কমলা", "short_vowel_drop") == "komla"
    assert any(romanize("কমলা", "colloquial_bd", seed) == "komala" for seed in range(16))
    assert romanize("কমলা", "colloquial_bd", 4) == romanize("কমলা", "colloquial_bd", 4)
    with pytest.raises(ValueError, match="held"):
        generate_training_views("বাংলা", query_id="held", eval_deny_ids={"held"})
    assert generate_training_views("বাংলা", query_id="clean") == generate_training_views("বাংলা")

    source = tmp_path / "queries.jsonl"
    write_jsonl(source, [{"id": "q1", "text": "ভালো শিশু"}, {"id": "q2", "text": "কমলা"}])
    target = tmp_path / "nested" / "synthetic.jsonl"
    generated = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/generate_banglish_views.py"),
            "--input",
            str(source),
            "--output",
            str(target),
        ],
        capture_output=True,
        text=True,
    )
    assert generated.returncode == 0 and generated.stderr == ""
    manifest = json.loads(
        target.with_name(f"{target.stem}.manifest.json").read_text(encoding="utf-8")
    )
    emitted = _jsonl(target)
    assert [row["id"] for row in emitted] == ["q1", "q2"]
    assert emitted[0]["text"] == romanize("ভালো শিশু")
    assert manifest["track"] == "tier-1b-synthetic-control"
    assert manifest["files"][target.name] == {"sha256": sha256_file(target), "records": 2}
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    rejected = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/generate_banglish_views.py"),
            "--input",
            str(empty),
            "--output",
            str(tmp_path / "empty-output.jsonl"),
        ],
        capture_output=True,
        text=True,
    )
    assert rejected.returncode != 0
    assert not (tmp_path / "empty-output.jsonl").exists()
    assert not (tmp_path / "empty-output.manifest.json").exists()


def test_leakage_clean_build_and_wands_partition(tmp_path: Path) -> None:
    sources, exact = _make_sources(tmp_path)
    wands = sources / "wands-en"
    qids = _hash_order(row["id"] for row in _jsonl(wands / "queries.jsonl"))
    held_doc = qids[0].replace("wq-", "wp-")
    write_jsonl(
        wands / "qrels.jsonl",
        [
            *_jsonl(wands / "qrels.jsonl"),
            {"query_id": qids[2], "document_id": held_doc, "grade": 0},
        ],
    )
    output = tmp_path / "prepared"
    manifest = build_training_splits(sources, output)
    train_qs = {row["id"] for row in _jsonl(output / "wands_split/wands_train/queries.jsonl")}
    eval_qs = {row["id"] for row in _jsonl(output / "wands_split/wands_eval/queries.jsonl")}
    assert len(train_qs) == 8 and len(eval_qs) == 2 and train_qs.isdisjoint(eval_qs)
    assert {
        row["query_id"] for row in _jsonl(output / "wands_split/wands_train/qrels.jsonl")
    } <= train_qs
    assert {
        row["query_id"] for row in _jsonl(output / "wands_split/wands_eval/qrels.jsonl")
    } <= eval_qs
    distill = _jsonl(output / "distill_corpus.jsonl")
    texts = {row["text"] for row in distill}
    assert exact not in texts
    assert "zamber birch cedar dogwood elm fir gum hazel ivy juniper kapok larch" not in texts
    assert "amber birch cedar dogwood elm fir gum hazel ivy juniper kapok larch" not in texts
    assert "zamber yirch cedar dogwood elm fir gum hazel ivy juniper kapok larch" in texts
    assert "সেই পণ্যের পরিষ্কার রিভিউ" not in texts
    assert "অন্যান্য পরিচ্ছন্ন বাংলা লেখা" not in texts
    assert "optional mixed clean example" in texts
    assert not any(row["id"].startswith("tatoeba-bn-en:leaky-pair") for row in distill)
    assert any(row["id"].startswith("tatoeba-bn-en:clean-pair") for row in distill)
    assert manifest["distillation"]["ecomreviews-bd"]["dropped_group_reserve"] == 2
    assert manifest["distillation"]["openslr53-bn"]["dropped_exact"] == 1
    contrast = _jsonl(output / "contrastive_train.jsonl")
    held_text = next(
        row["text"] for row in _jsonl(wands / "documents.jsonl") if row["id"] == held_doc
    )
    assert held_text not in texts
    assert all(held_text not in [row["positive"], *row["negatives"]] for row in contrast)
    mrows = [row for row in contrast if row["source"] == "miracl-bn-train"]
    assert any(row["lang"] == "banglish" for row in mrows)
    assert not any(row["query"] in {"hockey jersey", "held-q"} for row in contrast)
    assert all(exact not in [row["positive"], *row["negatives"]] for row in contrast)
    assert not any(row["id"].startswith("tatoeba-bn-en:leaky-pair") for row in contrast)
    meta = json.loads((output / "manifest.json").read_text())
    for path, value in meta["files"].items():
        assert value["sha256"] == sha256_file(output / path)
    another = tmp_path / "prepared-copy"
    build_training_splits(sources, another)
    assert sha256_file(output / "distill_corpus.jsonl") == sha256_file(
        another / "distill_corpus.jsonl"
    )
    assert sha256_file(output / "contrastive_train.jsonl") == sha256_file(
        another / "contrastive_train.jsonl"
    )


def test_banglatlit_parallel_distill_and_wands_cap(tmp_path: Path) -> None:
    sources, _ = _make_sources(tmp_path)
    held_latn = "ami aj sokale bazare giye onek taza sobji kinechi ebong bari firechi"
    _stage(
        sources / "banglatlit-bn-test",
        "pairs.jsonl",
        [
            {"id": "tl-held", "bn": "গোপন পরীক্ষার বাক্য", "banglish": "gopon porikkhar bakko"},
            {
                "id": "tl-held-long",
                "bn": "দীর্ঘ পরীক্ষার বাক্য",
                "banglish": held_latn,
            },
        ],
        extra={"split": "test"},
    )
    _stage(
        sources / "banglatlit-bn-train",
        "pairs.jsonl",
        [
            {"id": "tl-bn-leak", "bn": "গোপন পরীক্ষার বাক্য!", "banglish": "onno kichu likhlam"},
            {
                "id": "tl-latn-leak",
                "bn": "অন্য পরিষ্কার লেখা",
                "banglish": f"{held_latn.capitalize()} na",
            },
            {"id": "tl-held", "bn": "নতুন পরিষ্কার বাক্য", "banglish": "notun porishkar bakko"},
            {"id": "tl-clean", "bn": "আমি ভাত খাই", "banglish": "ami vat khai"},
        ],
    )
    wands = sources / "wands-en"
    query_ids = [f"wq-{i}" for i in range(10)]
    capped_q = sorted(set(query_ids) - set(_hash_order(query_ids)[:2]))[0]
    grades = {f"wp-{i}": 1 for i in range(10)} | {"wp-9": 3, "wp-4": 2}
    rels = [
        {"query_id": qid, "document_id": f"wp-{i}", "grade": 2}
        for i, qid in enumerate(query_ids)
        if qid != capped_q
    ]
    rels += [{"query_id": capped_q, "document_id": did, "grade": g} for did, g in grades.items()]
    write_jsonl(wands / "qrels.jsonl", rels)

    with pytest.raises(ValueError, match="positive"):
        build_training_splits(sources, tmp_path / "bad", wands_max_pos_per_query=0)
    output, again, capped = tmp_path / "out", tmp_path / "again", tmp_path / "capped"
    manifest = build_training_splits(sources, output)
    build_training_splits(sources, again)
    capped_manifest = build_training_splits(sources, capped, wands_max_pos_per_query=2)

    parallel = _jsonl(output / "parallel_distill.jsonl")
    assert all(set(row) == {"id", "source_text", "target_text", "source"} for row in parallel)
    by_id = {row["id"]: row for row in parallel}
    assert by_id["banglatlit-bn-train:tl-clean"] == {
        "id": "banglatlit-bn-train:tl-clean",
        "source_text": "ami vat khai",
        "target_text": "আমি ভাত খাই",
        "source": "banglatlit-bn-train",
    }
    assert by_id["dakshina-bn-dev:dak-clean"]["source_text"] == "tumi kothay jao"
    assert by_id["dakshina-bn-dev:dak-clean"]["target_text"] == "তুমি কোথায় যাও"
    assert by_id["tatoeba-bn-en:clean-pair"]["source_text"] == "I am going home"
    assert by_id["tatoeba-bn-en:clean-pair"]["target_text"] == "আমি বাড়ি যাই"
    assert "tatoeba-bn-en:leaky-pair" not in by_id
    assert not any(
        "tl-bn-leak" in rid or "tl-latn-leak" in rid or "tl-held" in rid for rid in by_id
    )
    tl_stats = manifest["contrastive"]["banglatlit-bn-train"]
    assert (tl_stats["dropped_exact"], tl_stats["dropped_shingle"], tl_stats["dropped_id"]) == (
        1,
        1,
        1,
    )

    contrast = _jsonl(output / "contrastive_train.jsonl")
    assert [row for row in contrast if row["source"] == "banglatlit-bn-train"] == [
        {
            "id": "banglatlit-bn-train:tl-clean:banglish",
            "query": "ami vat khai",
            "positive": "আমি ভাত খাই",
            "negatives": [],
            "lang": "banglish",
            "source": "banglatlit-bn-train",
        }
    ]
    for qid, query in (("clean-q", "বাংলা প্রশ্ন কোথায়"), ("orphan-q", "পরিষ্কার প্রশ্ন যার নথি নেই")):
        views = [row for row in parallel if row["id"].startswith(f"miracl-bn-train:{qid}:")]
        assert views and all(row["target_text"] == query for row in views)
        assert all(row["source_text"].isascii() for row in views)
        assert len({row["source_text"] for row in views}) == len(views)
    clean_banglish = {
        row["query"]
        for row in contrast
        if row["id"].startswith("miracl-bn-train:clean-q:") and row["lang"] == "banglish"
    }
    assert clean_banglish == {
        row["source_text"] for row in parallel if row["id"].startswith("miracl-bn-train:clean-q:")
    }
    assert not any(row["id"].startswith("miracl-bn-train:orphan-q:") for row in contrast)

    sources_seen = {row["source"] for row in parallel}
    assert sources_seen == {
        "banglatlit-bn-train",
        "dakshina-bn-dev",
        "tatoeba-bn-en",
        "miracl-bn-train",
    }
    assert manifest["parallel_distill"] == {
        name: sum(row["source"] == name for row in parallel) for name in sorted(sources_seen)
    }
    assert manifest["files"]["parallel_distill.jsonl"] == {
        "sha256": sha256_file(output / "parallel_distill.jsonl"),
        "records": len(parallel),
    }
    for name in ("parallel_distill.jsonl", "contrastive_train.jsonl"):
        assert sha256_file(output / name) == sha256_file(again / name)

    def wands_ids(path: Path) -> list[str]:
        return [
            row["id"].rsplit(":", 1)[1]
            for row in _jsonl(path / "contrastive_train.jsonl")
            if row["id"].startswith(f"wands_train:{capped_q}:")
        ]

    assert wands_ids(output) == ["wp-9", "wp-4", "wp-0", "wp-1", "wp-2", "wp-3", "wp-5", "wp-6"]
    assert wands_ids(capped) == ["wp-9", "wp-4"]
    assert manifest["contrastive"]["wands_train"]["capped_positives"] == 2
    assert capped_manifest["contrastive"]["wands_train"]["capped_positives"] == 8
    for split in ("wands_train", "wands_eval"):
        for name in ("queries.jsonl", "qrels.jsonl"):
            path = f"wands_split/{split}/{name}"
            assert sha256_file(output / path) == sha256_file(capped / path)
    train_rels = _jsonl(output / "wands_split/wands_train/qrels.jsonl")
    assert sum(row["query_id"] == capped_q for row in train_rels) == 10


def test_sanitize_prepared_training_rows_and_negatives(tmp_path: Path) -> None:
    sources, _ = _make_sources(tmp_path)
    indicqa = sources / "indicqa-bn-eval"
    held_query = "বাংলাদেশের জাতীয় খেলার নাম কি?"
    _stage(indicqa, "queries.jsonl", [{"id": "held", "text": held_query}])
    write_jsonl(indicqa / "documents.jsonl", [{"id": "held-doc", "text": "held indicqa context"}])
    write_jsonl(
        indicqa / "qrels.jsonl", [{"query_id": "held", "document_id": "held-doc", "grade": 1}]
    )
    index = build_eval_index(sources)
    index_wands_holdout(
        index,
        [{"id": "held-query", "text": "held WANDS lookup"}],
        [
            {"query_id": "held-query", "document_id": "held-product", "grade": 1},
            {"query_id": "train-query", "document_id": "held-product", "grade": 0},
            {"query_id": "held-query", "document_id": "shared-product", "grade": 1},
            {"query_id": "train-query", "document_id": "shared-product", "grade": 2},
        ],
        [
            {"id": "held-product", "text": "eval-only product"},
            {"id": "shared-product", "text": "shared catalog item"},
        ],
    )
    paths = {
        kind: tmp_path / f"{kind}.jsonl"
        for kind in ("distill", "parallel", "anchors", "contrastive")
    }
    write_jsonl(
        paths["distill"],
        [
            {"id": "leak", "text": "eval-only product"},
            {"id": "sibling", "text": "separate paragraph from the held article"},
            {"id": "rewrite", "text": "novel text", "article_id": "hold-page"},
            {"id": "passage-provenance", "text": "unmatched text", "article_id": "hold-page#3"},
            {"id": "clean", "text": "shared catalog item"},
        ],
    )
    write_jsonl(
        paths["parallel"],
        [
            {
                "id": "query",
                "source_text": "anything",
                "target_text": "বাংলাদেশের জাতীয় খেলার নাম কী?",
            },
            {
                "id": "variant",
                "source_text": romanize(held_query, "standard", 0),
                "target_text": "anything",
            },
            {
                "id": "article-rewrite",
                "source_text": "a separately generated rewrite",
                "target_text": "a new passage with no overlap",
                "article_id": "hold-page",
            },
            {"id": "clean", "source_text": "a clean pair", "target_text": "একটি বাক্য"},
        ],
    )
    anchor = {"id": "clean", "text": "anchor search phrase", "role": "query"}
    write_jsonl(paths["anchors"], [{"id": "leak", "text": "held indicqa context"}, anchor])
    contrast = {"id": "clean", "query": "training query", "positive": "training document"}
    write_jsonl(
        paths["contrastive"],
        [
            contrast
            | {
                "negatives": [
                    "eval-only product",
                    "separate paragraph from the held article",
                    "shared catalog item",
                ]
            }
        ],
    )

    output = tmp_path / "cleaned"
    manifest = sanitize(paths, index, output)
    assert _jsonl(output / "distill_corpus.jsonl") == [
        {"id": "clean", "text": "shared catalog item"}
    ]
    assert [row["id"] for row in _jsonl(output / "parallel_distill.jsonl")] == ["clean"]
    assert _jsonl(output / "teacher_anchors.jsonl") == [anchor]
    assert _jsonl(output / "contrastive_train.jsonl") == [
        contrast | {"negatives": ["shared catalog item"]}
    ]
    assert manifest["files"]["contrastive_train.jsonl"]["sha256"] == sha256_file(
        output / "contrastive_train.jsonl"
    )


@pytest.mark.parametrize(
    ("source", "file", "empty"),
    [
        ("indicqa-bn-eval", "queries.jsonl", False),
        ("mrtydi-bn-test", "queries.jsonl", True),
        ("dakshina-bn-test", "pairs.jsonl", False),
        ("banglatlit-bn-test", "pairs.jsonl", True),
        ("belebele-bn", "queries_latn.jsonl", False),
        ("miracl-bn-dev", "documents.jsonl", True),
        ("miracl-bn-dev", "qrels.jsonl", False),
        ("wands-en", "queries.jsonl", True),
    ],
)
def test_training_preparation_refuses_incomplete_holdouts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], source: str, file: str, empty: bool
) -> None:
    sources, _ = _make_sources(tmp_path)
    broken = sources / source / file
    if empty:
        broken.write_text("")
    else:
        broken.unlink()
    output = tmp_path / "prepared"
    with pytest.raises((FileNotFoundError, ValueError)):
        build_training_splits(sources, output)
    assert not output.exists()

    args = ["--sources-dir", str(sources), "--output-dir", str(output)]
    for kind in ("distill", "parallel", "anchors", "contrastive"):
        args.extend((f"--{kind}", str(tmp_path / f"{kind}.jsonl")))
    args.extend(("--wands-eval-queries", str(sources / "wands-en" / "queries.jsonl")))
    with pytest.raises(SystemExit) as exc:
        sanitize_main(args)
    assert exc.value.code == 1
    assert source.lower() in capsys.readouterr().err.lower()
    assert not output.exists()
