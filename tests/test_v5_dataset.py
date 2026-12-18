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


def test_build_v5_filters_near_wands_queries_and_prunes_source_licenses(tmp_path: Path) -> None:
    sources = tmp_path / "sources"
    wands_dir = sources / "wands-en"
    wands_dir.mkdir(parents=True)
    write_jsonl(
        wands_dir / "documents.jsonl",
        [{"id": "w1", "text": "Title: oak dining table | Category: Dining"}],
    )
    write_jsonl(
        wands_dir / "queries.jsonl",
        [{"id": "wq1", "text": "Bar Stool with Backrest"}],
    )
    write_manifest(wands_dir / "manifest.json", {"license": "MIT"})

    esci = sources / "esci-en"
    p_clean = "Title: brass floor lamp | Brand: Lumo | Details: adjustable reading lamp"
    p_stool = "Title: wooden bar stool | Brand: Craft | Details: solid pine counter stool"
    p_neg = "Title: ceramic coffee mug | Brand: Brewly | Details: 12 oz dishwasher safe"
    write_jsonl(
        esci / "queries.jsonl",
        [
            {"id": "1", "text": "bar stool with backrest black", "split": "train"},
            {"id": "2", "text": "backrest bar stool with", "split": "train"},
            {"id": "3", "text": "wooden bar stool", "split": "train"},
            {"id": "4", "text": "brass floor lamp", "split": "train"},
        ],
    )
    write_jsonl(
        esci / "documents.jsonl",
        [
            {"id": "p-clean", "text": p_clean},
            {"id": "p-stool", "text": p_stool},
            {"id": "p-neg", "text": p_neg},
        ],
    )
    write_jsonl(
        esci / "qrels.jsonl",
        [
            {"query_id": "1", "document_id": "p-stool", "label": "E", "grade": 3},
            {"query_id": "1", "document_id": "p-neg", "label": "I", "grade": 0},
            {"query_id": "2", "document_id": "p-stool", "label": "E", "grade": 3},
            {"query_id": "2", "document_id": "p-neg", "label": "I", "grade": 0},
            {"query_id": "3", "document_id": "p-stool", "label": "E", "grade": 3},
            {"query_id": "3", "document_id": "p-neg", "label": "I", "grade": 0},
            {"query_id": "4", "document_id": "p-clean", "label": "E", "grade": 3},
            {"query_id": "4", "document_id": "p-neg", "label": "I", "grade": 0},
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

    leaked_text = "this parent row matches an eval item added after v4 was built"
    parent = tmp_path / "prepared" / "v4"
    parent_rows = {
        "distill": [
            {"id": "d1", "text": "Dhaka is the capital of Bangladesh.", "source": "s"},
            {"id": "d-leaked", "text": leaked_text, "source": "leaked-parent"},
        ],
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
        counts: dict[str, int] = {}
        for row in parent_rows[kind]:
            counts[row["source"]] = counts.get(row["source"], 0) + 1
        files[name] = {**meta, "retained_sources": counts}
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
            "source_licenses": {
                "s": wands_ref,
                "leaked-parent": wands_ref,
                "wands_train": wands_ref,
                "legacy-nc": {
                    "license": "CC-BY-NC-4.0",
                    "manifest": "data/sources/legacy/manifest.json",
                    "sha256": "0" * 64,
                },
            },
            "wands_eval_corpus_exclusion": {"wands_fully_held_out": True},
        },
    )

    index = EvalDenyIndex()
    index.add("eval-new", "judged_doc", "e1", leaked_text)

    output = tmp_path / "prepared" / "v5"
    manifest = build_v5_dataset(parent, output, index, sources_dir=sources, root=parent)
    verify_prepared(output, root=parent)

    esci_contrastive = [
        r["query"] for r in _read(output / "contrastive_train.jsonl") if r["source"] == "esci-en"
    ]
    assert set(esci_contrastive) == {"wooden bar stool", "brass floor lamp"}

    anchor_queries = [
        r["text"]
        for r in _read(output / "teacher_anchors.jsonl")
        if r["source"] == "esci-en" and r["role"] == "query"
    ]
    assert set(anchor_queries) == {"wooden bar stool", "brass floor lamp"}

    distill_queries = [
        r["text"]
        for r in _read(output / "distill_corpus.jsonl")
        if r["id"].startswith("esci-en-q:")
    ]
    assert set(distill_queries) == {"wooden bar stool", "brass floor lamp"}

    dropped = manifest["esci_en"]["dropped_rows_by_file"]
    assert dropped["contrastive_train.jsonl"]["wands_query_jaccard"] == 2
    assert dropped["teacher_anchors.jsonl"]["wands_query_jaccard"] == 2
    assert dropped["distill_corpus.jsonl"]["wands_query_jaccard"] == 2
    assert manifest["esci_en"]["wands_query_jaccard_threshold"] == 0.6
    assert manifest["esci_en"]["wands_query_jaccard_set_size"] == 1
    assert set(manifest["source_licenses"]) == {"s", "esci-en"}


def test_build_v4_prunes_unretained_and_disallowed_source_licenses(tmp_path: Path) -> None:
    import gzip

    from scripts.build_v4_dataset import build_v4_dataset
    from scripts.check_leakage import build_eval_index

    sources = tmp_path / "sources"
    corpus_dir = sources / "miracl-bn-corpus"
    corpus_dir.mkdir(parents=True)
    doc_meta = write_jsonl(
        corpus_dir / "documents.jsonl",
        [{"id": "100#0", "text": "alpha bravo charlie delta echo foxtrot golf hotel"}],
    )
    write_manifest(
        corpus_dir / "manifest.json",
        {"license": "Apache-2.0", "files": {"documents.jsonl": doc_meta}},
    )
    dev_dir = sources / "miracl-bn-dev"
    dev_dir.mkdir(parents=True)
    write_jsonl(dev_dir / "queries.jsonl", [{"id": "q1", "text": "held out query text"}])
    write_jsonl(
        dev_dir / "qrels.jsonl", [{"query_id": "q1", "document_id": "100#0", "grade": 1}]
    )
    write_manifest(
        dev_dir / "manifest.json",
        {"license": "Apache-2.0", "corpus_source": "../miracl-bn-corpus"},
    )
    wands_dir = sources / "wands-en"
    wands_dir.mkdir(parents=True)
    write_jsonl(
        wands_dir / "documents.jsonl",
        [{"id": "w1", "text": "Solid oak dining table with walnut finish."}],
    )
    write_manifest(wands_dir / "manifest.json", {"license": "MIT"})

    parent = tmp_path / "prepared" / "parent"
    parent_rows = {
        "distill": [
            {
                "id": "d1",
                "text": "বাংলাদেশের নদীমাতৃক প্রকৃতি ও সবুজ শস্যক্ষেতের দৃশ্য ভ্রমণকারীদের মন জয় করে।",
                "source": "miracl-bn-corpus",
            },
            {
                "id": "d-wands",
                "text": "Solid oak dining table with walnut finish.",
                "source": "wands-en-train",
            },
        ],
        "parallel": [
            {
                "id": "p1",
                "source_text": "amar desh",
                "target_text": "আমার দেশ",
                "source": "miracl-bn-corpus",
            }
        ],
        "anchors": [
            {
                "id": "a1",
                "text": "Solid oak dining table with walnut finish.",
                "source": "wands-en-train",
                "role": "passage",
            }
        ],
        "contrastive": [
            {
                "id": "c-wands",
                "query": "table",
                "positive": "Solid oak dining table with walnut finish.",
                "negatives": ["brass lamp"],
                "lang": "en",
                "source": "wands_train",
            }
        ],
    }
    files = {}
    for kind, (name, _) in INPUTS.items():
        meta = write_jsonl(parent / name, parent_rows[kind])
        counts: dict[str, int] = {}
        for row in parent_rows[kind]:
            counts[row["source"]] = counts.get(row["source"], 0) + 1
        files[name] = {**meta, "retained_sources": counts}
    miracl_ref = {
        "license": "Apache-2.0",
        "manifest": str(corpus_dir / "manifest.json"),
        "sha256": sha256_file(corpus_dir / "manifest.json"),
    }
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
            "source_licenses": {
                "miracl-bn-corpus": miracl_ref,
                "wands-en-train": wands_ref,
                "wands_train": wands_ref,
                "legacy-nc": {
                    "license": "CC-BY-NC-4.0",
                    "manifest": "data/sources/legacy/manifest.json",
                    "sha256": "0" * 64,
                },
            },
        },
    )

    bn_train = tmp_path / "bn.jsonl.gz"
    en_train = tmp_path / "en.jsonl.gz"
    with gzip.open(bn_train, "wt", encoding="utf-8") as out:
        out.write(
            json.dumps(
                {
                    "query_id": "bn-1",
                    "query": "পদ্মা সেতু কোন নদীর উপর অবস্থিত?",
                    "positive_passages": [
                        {
                            "docid": "300#0",
                            "title": "পদ্মা সেতু",
                            "text": "পদ্মা সেতু বাংলাদেশের পদ্মা নদীর উপর নির্মিত একটি বহুমুখী সেতু।",
                        }
                    ],
                    "negative_passages": [],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    with gzip.open(en_train, "wt", encoding="utf-8") as out:
        out.write(
            json.dumps(
                {
                    "query_id": "en-1",
                    "query": "What is the capital city of Bangladesh?",
                    "positive_passages": [
                        {
                            "docid": "e1#0",
                            "title": "Dhaka",
                            "text": (
                                "Dhaka is the capital and largest city of Bangladesh "
                                "located beside the Buriganga River."
                            ),
                        }
                    ],
                    "negative_passages": [],
                }
            )
            + "\n"
        )

    output = tmp_path / "prepared" / "v4"
    index = build_eval_index(sources)
    manifest = build_v4_dataset(
        parent,
        output,
        index,
        sources_dir=sources,
        mrtydi_bn_path=bn_train,
        mrtydi_en_path=en_train,
        max_ecom_bn_docs=0,
        max_ecom_parallel=0,
        max_openslr_parallel=0,
        max_miracl_parallel=0,
        root=parent,
    )
    verify_prepared(output, root=parent)
    retained = {
        label
        for file_meta in manifest["files"].values()
        for label, count in file_meta["retained_sources"].items()
        if count > 0
    }
    assert set(manifest["source_licenses"]) == retained
    for dead in ("wands-en-train", "wands_train", "legacy-nc", "miracl-bn-long-synth"):
        assert dead not in manifest["source_licenses"]
