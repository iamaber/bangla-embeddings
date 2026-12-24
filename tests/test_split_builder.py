from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from scripts.build_training_splits import build_training_splits
from scripts.check_leakage import EvalDenyIndex, build_eval_index, index_wands_holdout
from scripts.common import hash_order as _hash_order
from scripts.common import sha256_file, write_jsonl
from scripts.generate_banglish_views import STYLES, generate_training_views, romanize
from scripts.generate_banglish_views import main as views_main
from scripts.sanitize_training_inputs import clean_rows, sanitize
from scripts.sanitize_training_inputs import main as sanitize_main
from tests.conftest import cli_args, read_json, read_jsonl, stage_retrieval, stage_source


def _make_sources(root: Path) -> tuple[Path, str]:
    src, exact = root / "sources", "HOCKEY! JERSEY"
    shingle = "amber birch cedar dogwood elm fir gum hazel ivy juniper kapok larch"
    near = "zamber birch cedar dogwood elm fir gum hazel ivy juniper kapok larch"
    cc0 = "CC0-1.0"
    stage_retrieval(
        src / "miracl-bn-dev",
        queries=[("held-q", "hockey jersey"), ("held-long", shingle)],
        docs=[
            ("hold-page#0", "evaluation passage text"),
            ("hold-page#1", "separate paragraph from the held article"),
        ],
        qrels=[("held-q", "hold-page#0", 1), ("held-long", "hold-page#0", 1)],
        license_name=cc0,
        extra={"corpus_source": "."},
    )
    for name in ("mrtydi-bn-test", "belebele-bn", "indicqa-bn-eval"):
        stage_retrieval(
            src / name,
            queries=[(f"{name}-q", f"held query for {name}")],
            docs=[(f"{name}-d", f"context for {name}")],
            qrels=[(f"{name}-q", f"{name}-d", 1)],
            queries_latn=[(f"{name}-q", "romanized reading test query")]
            if name == "belebele-bn"
            else None,
            license_name=cc0,
        )
    for name in ("dakshina-bn-test", "banglatlit-bn-test"):
        stage_source(
            src / name,
            {
                "pairs.jsonl": [
                    {
                        "id": f"{name}-pair",
                        "bn": f"পরীক্ষার বাক্য {name}",
                        "banglish": f"test pair {name}",
                    }
                ]
            },
            license_name=cc0,
            extra={"split": "test"},
        )
    stage_retrieval(
        src / "miracl-bn-corpus",
        docs=[
            ("clean-page#0", "একটি পরিষ্কার ইতিবাচক বাংলা নথি"),
            ("clean-page#1", "একটি পরিষ্কার নেতিবাচক বাংলা নথি"),
            ("leak-page#0", exact),
            ("leak-page#1", "পরিষ্কার মনে হলেও একই নিবন্ধের অন্য অংশ"),
            ("near-page#0", near),
        ],
        license_name=cc0,
    )
    stage_retrieval(
        src / "miracl-bn-train",
        queries=[
            ("clean-q", "বাংলা প্রশ্ন কোথায়"),
            ("exact-q", "hockey jersey"),
            ("near-q", near),
            ("held-q", "পরিষ্কার অন্য প্রশ্ন"),
            ("orphan-q", "পরিষ্কার প্রশ্ন যার নথি নেই"),
        ],
        qrels=[
            ("clean-q", "clean-page#0", 1),
            ("clean-q", "clean-page#1", 0),
            ("exact-q", "clean-page#0", 1),
            ("near-q", "clean-page#0", 1),
            ("held-q", "clean-page#0", 1),
            ("orphan-q", "leak-page#1", 1),
            ("orphan-q", "leak-page#0", 0),
        ],
        license_name=cc0,
        extra={"corpus_source": "../miracl-bn-corpus"},
    )
    stage_retrieval(
        src / "wands-en",
        queries=[(f"wq-{i}", f"search item number {i}") for i in range(10)],
        docs=[(f"wp-{i}", f"product listing number {i}") for i in range(10)],
        qrels=[(f"wq-{i}", f"wp-{i}", 2) for i in range(10)],
        license_name=cc0,
    )
    groups = [f"reserve-{i}" for i in range(5)]
    reserve, leaky_group = _hash_order(groups)[0], "leaky"
    while _hash_order([*groups, leaky_group])[0] != reserve:
        leaky_group += "x"
    for rel, fname, rows in (
        (
            "openslr53-bn",
            "transcripts.jsonl",
            [
                {"id": "exact", "text": exact},
                {"id": "near", "text": near},
                {
                    "id": "control",
                    "text": "zamber yirch cedar dogwood elm fir gum hazel ivy juniper kapok larch",
                },
                {"id": "clean", "text": "এটি একটি পরিষ্কার বাক্য"},
            ],
        ),
        (
            "ecomreviews-bd",
            "reviews.jsonl",
            [
                {"id": "leak", "text": exact, "product_group": leaky_group},
                {"id": "sibling", "text": "সেই পণ্যের পরিষ্কার রিভিউ", "product_group": leaky_group},
                *(
                    {
                        "id": f"r-{i}",
                        "text": f"clean commerce review {i}",
                        "product_group": groups[i],
                    }
                    for i in range(5)
                ),
                {"id": "reserve-sibling", "text": "another clean review", "product_group": reserve},
            ],
        ),
        (
            "banglatok-reuse/wikipedia-bn",
            "documents.jsonl",
            [
                {"id": "wiki", "text": "অন্যান্য পরিচ্ছন্ন বাংলা লেখা", "group": "wiki-bn:hold-page"},
                {
                    "id": "wiki-clean",
                    "text": "স্বাধীন পরিষ্কার বাংলা নিবন্ধ",
                    "group": "wiki-bn:other-page",
                },
            ],
        ),
        (
            "banglatok-reuse/tatoeba-bn-en",
            "pairs.jsonl",
            [
                {"id": "leaky-pair", "bn": "পরিষ্কার বাংলা বাক্য", "en": "hockey jersey"},
                {"id": "clean-pair", "bn": "আমি বাড়ি যাই", "en": "I am going home"},
            ],
        ),
        (
            "dakshina-bn-dev",
            "pairs.jsonl",
            [{"id": "dak-clean", "bn": "তুমি কোথায় যাও", "banglish": "tumi kothay jao"}],
        ),
        (
            "bnsentmix-bn",
            "documents.jsonl",
            [{"id": "optional", "text": "optional mixed clean example"}],
        ),
    ):
        stage_source(src / rel, {fname: rows}, license_name=cc0)
    return src, exact


def test_phonetic_views_clusters_denied_ids_and_tier1b_output(tmp_path: Path) -> None:
    views = {s: romanize("ভালো শিশু চাঁদ চীন ২০২৬।", s, seed=7) for s in STYLES}
    assert len(set(views.values())) == 3 and all(v.isascii() for v in views.values())
    assert (
        "bhalo" in views["standard"]
        and "valo" in views["colloquial_bd"]
        and views["standard"].endswith("2026.")
    )
    assert (
        romanize("কমলা", "standard") == "komola" and romanize("কমলা", "short_vowel_drop") == "komla"
    )
    assert any(romanize("কমলা", "colloquial_bd", s) == "komala" for s in range(16))
    assert romanize("স্কুল ক্লাস স্টেশন", "standard") == "skul klas steshon"
    for bn, expected in (
        ("বই", "boi"),
        ("ভাই", "bhai"),
        ("বাড়ি", "bari"),
        ("ঘোড়ার", "ghorar"),
        ("শিক্ষা", "shikkha"),
        ("বিজ্ঞান", "biggan"),
    ):
        assert romanize(bn, "standard") == expected
    with pytest.raises(ValueError, match="held"):
        generate_training_views("বাংলা", query_id="held", eval_deny_ids={"held"})

    src, tgt = tmp_path / "queries.jsonl", tmp_path / "nested" / "synthetic.jsonl"
    write_jsonl(src, [{"id": "q1", "text": "ভালো শিশু"}, {"id": "q2", "text": "কমলা"}])
    assert views_main(cli_args(input=src, output=tgt)) == 0
    assert [r["id"] for r in read_jsonl(tgt)] == ["q1", "q2"]
    syn_m = read_json(tgt.with_name(f"{tgt.stem}.manifest.json"))
    assert syn_m["romanizer_version"] == "v2" and syn_m["files"][tgt.name] == {
        "sha256": sha256_file(tgt),
        "records": 2,
    }
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        views_main(cli_args(input=empty, output=tmp_path / "empty-out.jsonl"))
    assert exc.value.code == 1 and not (tmp_path / "empty-out.jsonl").exists()


def test_leakage_clean_build_and_wands_partition(tmp_path: Path) -> None:
    sources, exact = _make_sources(tmp_path)
    wands = sources / "wands-en"
    qids = _hash_order(r["id"] for r in read_jsonl(wands / "queries.jsonl"))
    held_doc = qids[0].replace("wq-", "wp-")
    # Verify MIRACL held-out article filtering and WANDS negative deduplication.
    corpus_rows = read_jsonl(sources / "miracl-bn-corpus" / "documents.jsonl")
    write_jsonl(
        sources / "miracl-bn-corpus" / "documents.jsonl",
        [*corpus_rows, {"id": "hold-page#9", "text": "সম্পূর্ণ আলাদা পরিষ্কার অনুচ্ছেদ"}],
    )
    write_jsonl(
        sources / "miracl-bn-train" / "qrels.jsonl",
        [
            *read_jsonl(sources / "miracl-bn-train" / "qrels.jsonl"),
            {"query_id": "clean-q", "document_id": "hold-page#9", "grade": 1},
        ],
    )
    wands_docs = read_jsonl(wands / "documents.jsonl")
    train_q = next(q for q in qids[2:] if q != qids[0])
    pos_d = train_q.replace("wq-", "wp-")
    pos_txt = next(r["text"] for r in wands_docs if r["id"] == pos_d)
    write_jsonl(
        wands / "documents.jsonl",
        [
            *wands_docs,
            {"id": "wp-posdup", "text": pos_txt.upper()},
            {"id": "wp-neg1", "text": "distinct wooden desk"},
            {"id": "wp-neg2", "text": "DISTINCT WOODEN DESK!"},
        ],
    )
    write_jsonl(
        wands / "qrels.jsonl",
        [
            *read_jsonl(wands / "qrels.jsonl"),
            {"query_id": qids[2], "document_id": held_doc, "grade": 0},
            {"query_id": train_q, "document_id": "wp-posdup", "grade": 0},
            {"query_id": train_q, "document_id": "wp-neg1", "grade": 0},
            {"query_id": train_q, "document_id": "wp-neg2", "grade": 0},
        ],
    )
    out = tmp_path / "prepared"
    manifest = build_training_splits(sources, out)
    t_qs = {r["id"] for r in read_jsonl(out / "wands_split/wands_train/queries.jsonl")}
    e_qs = {r["id"] for r in read_jsonl(out / "wands_split/wands_eval/queries.jsonl")}
    assert len(t_qs) == 8 and len(e_qs) == 2 and t_qs.isdisjoint(e_qs)

    texts = {r["text"] for r in read_jsonl(out / "distill_corpus.jsonl")}
    assert exact not in texts and "optional mixed clean example" in texts
    assert "zamber yirch cedar dogwood elm fir gum hazel ivy juniper kapok larch" in texts
    assert "সেই পণ্যের পরিষ্কার রিভিউ" not in texts and "অন্যান্য পরিচ্ছন্ন বাংলা লেখা" not in texts
    assert manifest["distillation"]["ecomreviews-bd"]["dropped_group_reserve"] == 2
    assert manifest["distillation"]["openslr53-bn"]["dropped_exact"] == 1
    contrast = read_jsonl(out / "contrastive_train.jsonl")
    assert all(r.get("article_id") != "hold-page" for r in contrast)
    w_row = next(r for r in contrast if r["id"] == f"wands_train:{train_q}:native:{pos_d}")
    assert w_row["negatives"] == ["distinct wooden desk"]
    held_txt = next(r["text"] for r in read_jsonl(wands / "documents.jsonl") if r["id"] == held_doc)
    assert held_txt not in texts and all(
        held_txt not in [r["positive"], *r["negatives"]] for r in contrast
    )
    assert any(r["lang"] == "banglish" for r in contrast if r["source"] == "miracl-bn-train")
    another = tmp_path / "prepared-copy"
    build_training_splits(sources, another)
    assert sha256_file(out / "distill_corpus.jsonl") == sha256_file(
        another / "distill_corpus.jsonl"
    )


def test_banglatlit_parallel_distill_and_wands_cap(tmp_path: Path) -> None:
    sources, _ = _make_sources(tmp_path)
    held_latn = "ami aj sokale bazare giye onek taza sobji kinechi ebong bari firechi"

    def _st(name: str, rows: list[tuple[str, str, str]], extra: dict | None = None) -> None:
        stage_source(
            sources / name,
            {"pairs.jsonl": [{"id": i, "bn": b, "banglish": bl} for i, b, bl in rows]},
            license_name="CC0-1.0",
            extra=extra,
        )

    _st(
        "banglatlit-bn-test",
        [
            ("tl-held", "গোপন পরীক্ষার বাক্য", "gopon porikkhar bakko"),
            ("tl-held-long", "দীর্ঘ পরীক্ষার বাক্য", held_latn),
        ],
        {"split": "test"},
    )
    _st(
        "banglatlit-bn-train",
        [
            ("tl-bn-leak", "গোপন পরীক্ষার বাক্য!", "onno kichu likhlam"),
            ("tl-latn-leak", "অন্য পরিষ্কার লেখা", f"{held_latn.capitalize()} na"),
            ("tl-held", "নতুন পরিষ্কার বাক্য", "notun porishkar bakko"),
            ("tl-clean", "আমি ভাত খাই", "ami vat khai"),
        ],
    )
    qids = [f"wq-{i}" for i in range(10)]
    capped_q = sorted(set(qids) - set(_hash_order(qids)[:2]))[0]
    grades = {f"wp-{i}": 1 for i in range(10)} | {"wp-9": 3, "wp-4": 2}
    rels = [
        {"query_id": q, "document_id": f"wp-{i}", "grade": 2}
        for i, q in enumerate(qids)
        if q != capped_q
    ] + [{"query_id": capped_q, "document_id": d, "grade": g} for d, g in grades.items()]
    write_jsonl(sources / "wands-en" / "qrels.jsonl", rels)

    with pytest.raises(ValueError, match="positive"):
        build_training_splits(sources, tmp_path / "bad", wands_max_pos_per_query=0)
    out, capped = tmp_path / "out", tmp_path / "capped"
    manifest = build_training_splits(sources, out)
    capped_m = build_training_splits(sources, capped, wands_max_pos_per_query=2)

    parallel = read_jsonl(out / "parallel_distill.jsonl")
    by_id = {r["id"]: r for r in parallel}
    assert by_id["banglatlit-bn-train:tl-clean"]["source_text"] == "ami vat khai"
    assert not any(
        k in by_id
        for k in (
            "tatoeba-bn-en:leaky-pair",
            "banglatlit-bn-train:tl-bn-leak",
            "banglatlit-bn-train:tl-latn-leak",
            "banglatlit-bn-train:tl-held",
        )
    )
    tl = manifest["contrastive"]["banglatlit-bn-train"]
    assert (tl["dropped_exact"], tl["dropped_shingle"], tl["dropped_id"]) == (1, 1, 1)
    for qid, q in (("clean-q", "বাংলা প্রশ্ন কোথায়"), ("orphan-q", "পরিষ্কার প্রশ্ন যার নথি নেই")):
        assert any(
            r["id"].startswith(f"miracl-bn-train:{qid}:") and r["target_text"] == q
            for r in parallel
        )

    def w_ids(p: Path) -> list[str]:
        return [
            r["id"].rsplit(":", 1)[1]
            for r in read_jsonl(p / "contrastive_train.jsonl")
            if r["id"].startswith(f"wands_train:{capped_q}:")
        ]

    assert w_ids(out) == ["wp-9", "wp-4", "wp-0", "wp-1", "wp-2", "wp-3", "wp-5", "wp-6"] and w_ids(
        capped
    ) == ["wp-9", "wp-4"]
    assert (
        manifest["contrastive"]["wands_train"]["capped_positives"],
        capped_m["contrastive"]["wands_train"]["capped_positives"],
    ) == (2, 8)


def test_sanitize_prepared_training_rows_and_negatives(tmp_path: Path) -> None:
    sources, _ = _make_sources(tmp_path)
    held_q = "বাংলাদেশের জাতীয় খেলার নাম কি?"
    stage_retrieval(
        sources / "indicqa-bn-eval",
        queries=[("held", held_q)],
        docs=[("held-doc", "held indicqa context")],
        qrels=[("held", "held-doc", 1)],
        license_name="CC0-1.0",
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

    def _add(p: Path, rows: list[dict]) -> None:
        write_jsonl(p, rows)

    paths = {k: tmp_path / f"{k}.jsonl" for k in ("distill", "parallel", "anchors", "contrastive")}
    _add(
        paths["distill"],
        [
            {"id": "leak", "text": "eval-only product"},
            {"id": "sibling", "text": "separate paragraph from the held article"},
            {"id": "rewrite", "text": "novel text", "article_id": "hold-page"},
            {"id": "passage-prov", "text": "unmatched text", "article_id": "hold-page#3"},
            {"id": "clean", "text": "shared catalog item"},
        ],
    )
    _add(
        paths["parallel"],
        [
            {"id": "query", "source_text": "anything", "target_text": "বাংলাদেশের জাতীয় খেলার নাম কী?"},
            {
                "id": "variant",
                "source_text": romanize(held_q, "standard", 0),
                "target_text": "anything",
            },
            {
                "id": "art",
                "source_text": "rewrite",
                "target_text": "new passage",
                "article_id": "hold-page",
            },
            {"id": "clean", "source_text": "a clean pair", "target_text": "একটি বাক্য"},
        ],
    )
    anchor = {"id": "clean", "text": "anchor search phrase", "role": "query"}
    _add(paths["anchors"], [{"id": "leak", "text": "held indicqa context"}, anchor])
    contrast = {"id": "clean", "query": "training query", "positive": "training document"}
    _add(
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

    out = tmp_path / "cleaned"
    manifest = sanitize(paths, index, out)
    assert read_jsonl(out / "distill_corpus.jsonl") == [
        {"id": "clean", "text": "shared catalog item"}
    ]
    assert [r["id"] for r in read_jsonl(out / "parallel_distill.jsonl")] == ["clean"]
    assert read_jsonl(out / "teacher_anchors.jsonl") == [anchor]
    assert read_jsonl(out / "contrastive_train.jsonl") == [
        contrast | {"negatives": ["shared catalog item"]}
    ]
    assert manifest["files"]["contrastive_train.jsonl"]["sha256"] == sha256_file(
        out / "contrastive_train.jsonl"
    )
    assert (out.stat().st_mode & 0o777) == 0o755

    # Verify CLI --check (dirty vs clean) and full-catalog WANDS exclusion.
    wands_eval_q = tmp_path / "wands_eval_q.jsonl"
    write_jsonl(wands_eval_q, [{"id": "wq-0", "text": "search item number 0"}])
    # product listing number 5 belongs to wands-en train catalog (not eval-only).
    dirty_cli = {
        k: tmp_path / f"cli_{k}.jsonl" for k in ("distill", "parallel", "anchors", "contrastive")
    }
    write_jsonl(
        dirty_cli["distill"],
        [
            {"id": "w-cat", "text": "product listing number 5"},
            {"id": "ok", "text": "clean training passage"},
        ],
    )
    write_jsonl(
        dirty_cli["parallel"], [{"id": "ok", "source_text": "clean", "target_text": "পরিষ্কার"}]
    )
    write_jsonl(dirty_cli["anchors"], [anchor])
    write_jsonl(
        dirty_cli["contrastive"],
        [contrast | {"negatives": ["product listing number 5", "clean negative"]}],
    )
    cli_base = cli_args(
        sources_dir=sources,
        wands_eval_queries=wands_eval_q,
        distill=dirty_cli["distill"],
        parallel=dirty_cli["parallel"],
        anchors=dirty_cli["anchors"],
        contrastive=dirty_cli["contrastive"],
    )
    assert sanitize_main([*cli_base, "--check"]) == 1
    cli_out = tmp_path / "cleaned_cli"
    assert sanitize_main([*cli_base, "--output-dir", str(cli_out)]) == 0
    assert (cli_out.stat().st_mode & 0o777) == 0o755
    assert [r["id"] for r in read_jsonl(cli_out / "distill_corpus.jsonl")] == ["ok"]
    assert read_jsonl(cli_out / "contrastive_train.jsonl")[0]["negatives"] == ["clean negative"]
    assert (
        sanitize_main(
            cli_args(
                sources_dir=sources,
                wands_eval_queries=wands_eval_q,
                distill=cli_out / "distill_corpus.jsonl",
                parallel=cli_out / "parallel_distill.jsonl",
                anchors=cli_out / "teacher_anchors.jsonl",
                contrastive=cli_out / "contrastive_train.jsonl",
                check=True,
            )
        )
        == 0
    )

    # Verify standalone --wands-eval-only works when only wands-en is staged.
    from scripts.build_training_splits import main as splits_main

    only_wands = tmp_path / "only-wands-sources"
    stage_retrieval(
        only_wands / "wands-en",
        queries=[(f"wq-{i}", f"search item number {i}") for i in range(10)],
        docs=[(f"wp-{i}", f"product listing number {i}") for i in range(10)],
        qrels=[(f"wq-{i}", f"wp-{i}", 2) for i in range(10)],
        license_name="CC0-1.0",
    )
    wands_only_out = tmp_path / "wands-only-prepared"
    assert (
        splits_main(
            cli_args(sources_dir=only_wands, output_dir=wands_only_out, wands_eval_only=True)
        )
        == 0
    )
    assert len(read_jsonl(wands_only_out / "wands_split/wands_eval/queries.jsonl")) == 2
    assert not (wands_only_out / "distill_corpus.jsonl").exists()


def test_clean_rows_derives_article_id_from_miracl_corpus_row_ids(tmp_path: Path) -> None:
    index = EvalDenyIndex()
    index.held_out_articles.add("348487")
    rows = [
        {"id": row_id, "text": f"unmatched passage {i}"}
        for i, row_id in enumerate(
            (
                "miracl-long:miracl-bn-corpus:348487#13",
                "anc-bn:miracl-bn-corpus:348487#1",
                "mrtydi-en:348487#0",
                "miracl-long:miracl-bn-corpus:3484870#13",
                "miracl-bn-corpus:#1",
                348487,
            )
        )
    ]
    rows.append({"text": "row without any id"})
    path = tmp_path / "distill.jsonl"
    write_jsonl(path, rows)
    removed: Counter[str] = Counter()
    assert list(clean_rows(path, "distill", index, removed)) == rows[2:]
    assert removed == {"rows": 2}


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
    broken.write_text("", encoding="utf-8") if empty else broken.unlink()
    out = tmp_path / "prepared"
    with pytest.raises((FileNotFoundError, ValueError)):
        build_training_splits(sources, out)
    assert not out.exists()
    args = cli_args(
        sources_dir=sources,
        output_dir=out,
        distill=tmp_path / "d.jsonl",
        parallel=tmp_path / "p.jsonl",
        anchors=tmp_path / "a.jsonl",
        contrastive=tmp_path / "c.jsonl",
        wands_eval_queries=sources / "wands-en" / "queries.jsonl",
    )
    with pytest.raises(SystemExit) as exc:
        sanitize_main(args)
    assert (
        exc.value.code == 1
        and source.lower() in capsys.readouterr().err.lower()
        and not out.exists()
    )
