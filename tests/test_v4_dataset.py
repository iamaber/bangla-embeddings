from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from scripts.build_distill_corpus import verify_prepared
from scripts.build_v4_dataset import (
    MRTYDI_BN_TRAIN,
    MRTYDI_EN_TRAIN,
    MRTYDI_REPO,
    MRTYDI_REV,
    build_v4_dataset,
)
from scripts.check_leakage import EvalDenyIndex, build_eval_index
from scripts.common import sha256_file, write_jsonl, write_manifest
from scripts.sanitize_training_inputs import INPUTS, sanitize

HELD_DOC = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima"
HELD_Q = "which ancient city stands beside the wide eastern river delta"
WANDS_DOC_TEXT = (
    "Solid oak dining table with six upholstered chairs and walnut finish for family rooms."
)
PADMA_QUERY = "পদ্মা সেতু কোন নদীর উপর নির্মিত হয়েছে?"
PADMA_TEXT = "পদ্মা সেতু বাংলাদেশের পদ্মা নদীর উপর নির্মিত একটি বহুমুখী সড়ক ও রেল সেতু।"
MRTYDI_TEST_SIBLING = "এই অনুচ্ছেদটি মিস্টার টাইডি পরীক্ষার বিচারকৃত নিবন্ধের অংশ তাই প্রশিক্ষণে আসবে না।"
MIRACL_CLEAN_TEXT = (
    "বাংলাদেশের নদীমাতৃক প্রকৃতি ও সবুজ শস্যক্ষেতের দৃশ্য ভ্রমণকারীদের মন জয় করে এবং "
    "প্রতি বছর অসংখ্য মানুষ এখানে ঘুরতে আসে।"
)


@dataclass(frozen=True)
class V4Build:
    manifest: dict[str, Any]
    output: Path
    parent: Path
    index: EvalDenyIndex
    bn_train: Path
    en_train: Path
    distill: list[dict[str, Any]]
    parallel: list[dict[str, Any]]
    contrastive: list[dict[str, Any]]
    anchors: list[dict[str, Any]]


def _write_source(path: Path, rows: list[dict], name: str, license_name: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    meta = write_jsonl(path / name, rows)
    write_manifest(path / "manifest.json", {"license": license_name, "files": {name: meta}})


def _write_sources(sources: Path) -> None:
    _write_source(
        sources / "miracl-bn-corpus",
        [{"id": "100#0", "text": HELD_DOC}],
        "documents.jsonl",
        "Apache-2.0",
    )
    _write_source(
        sources / "miracl-bn-dev", [{"id": "q1", "text": HELD_Q}], "queries.jsonl", "Apache-2.0"
    )
    write_jsonl(
        sources / "miracl-bn-dev" / "qrels.jsonl",
        [{"query_id": "q1", "document_id": "100#0", "grade": 1}],
    )
    dev_manifest = json.loads((sources / "miracl-bn-dev" / "manifest.json").read_text())
    write_manifest(
        sources / "miracl-bn-dev" / "manifest.json",
        {**dev_manifest, "corpus_source": "../miracl-bn-corpus"},
    )
    _write_source(
        sources / "mrtydi-bn-test",
        [{"id": "500#0", "text": "held out mrtydi doc text"}],
        "documents.jsonl",
        "Apache-2.0",
    )
    write_jsonl(sources / "mrtydi-bn-test" / "queries.jsonl", [{"id": "mq1", "text": "held q"}])
    write_jsonl(
        sources / "mrtydi-bn-test" / "qrels.jsonl",
        [{"query_id": "mq1", "document_id": "500#0", "grade": 1}],
    )
    _write_source(
        sources / "wands-en",
        [{"id": "w1", "text": WANDS_DOC_TEXT}],
        "documents.jsonl",
        "MIT",
    )
    _write_source(
        sources / "ecomreviews-bd",
        [
            {
                "id": "e-latin",
                "text": "delivery khub bhalo chilo product onek sundor lagse amar kache",
                "script": "latin",
            },
            {
                "id": "e-bn",
                "text": "এই পণ্যের মান খুবই ভালো এবং দ্রুত ডেলিভারি পেয়েছি বলে আমি সন্তুষ্ট।",
                "script": "bengali",
            },
        ],
        "reviews.jsonl",
        "CC-BY-4.0",
    )
    _write_source(
        sources / "openslr53-bn",
        [{"id": "s1", "text": "আজকের আবহাওয়া খুব সুন্দর এবং আকাশ একদম পরিষ্কার আছে।"}],
        "transcripts.jsonl",
        "CC-BY-SA-4.0",
    )


def _write_parent(parent: Path, sources: Path) -> None:
    rows: dict[str, list[dict[str, Any]]] = {
        "distill": [
            {
                "id": "miracl-bn-corpus:200#0",
                "text": MIRACL_CLEAN_TEXT,
                "source": "miracl-bn-corpus",
                "article_id": "200",
            },
            {
                "id": "wands-parent-doc",
                "text": WANDS_DOC_TEXT,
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
                "text": WANDS_DOC_TEXT,
                "source": "wands-en-train",
                "role": "passage",
            }
        ],
        "contrastive": [
            {
                "id": "c1",
                "query": "chair",
                "positive": WANDS_DOC_TEXT,
                "negatives": ["metal lamp"],
                "lang": "en",
                "source": "wands_train",
            },
            {
                "id": "c-miracl",
                "query": PADMA_QUERY,
                "positive": f"পদ্মা সেতু | {PADMA_TEXT}",
                "negatives": [WANDS_DOC_TEXT, "a brass floor lamp"],
                "lang": "bn",
                "source": "miracl-bn-train",
            },
        ],
    }
    files = {}
    for kind, (name, _) in INPUTS.items():
        meta = write_jsonl(parent / name, rows[kind])
        counts: dict[str, int] = {}
        for r in rows[kind]:
            counts[r["source"]] = counts.get(r["source"], 0) + 1
        files[name] = {**meta, "retained_sources": counts}
    write_manifest(
        parent / "manifest.json",
        {
            "allowed_licenses": ["Apache-2.0", "MIT", "CC-BY-4.0", "CC-BY-SA-4.0"],
            "files": files,
            "source_licenses": {
                "miracl-bn-corpus": {
                    "license": "Apache-2.0",
                    "manifest": str(sources / "miracl-bn-corpus" / "manifest.json"),
                    "sha256": sha256_file(sources / "miracl-bn-corpus" / "manifest.json"),
                },
                "miracl-bn-train": {
                    "license": "Apache-2.0",
                    "manifest": str(sources / "miracl-bn-corpus" / "manifest.json"),
                    "sha256": sha256_file(sources / "miracl-bn-corpus" / "manifest.json"),
                },
                "wands-en-train": {
                    "license": "MIT",
                    "manifest": str(sources / "wands-en" / "manifest.json"),
                    "sha256": sha256_file(sources / "wands-en" / "manifest.json"),
                },
                "wands_train": {
                    "license": "MIT",
                    "manifest": str(sources / "wands-en" / "manifest.json"),
                    "sha256": sha256_file(sources / "wands-en" / "manifest.json"),
                },
            },
        },
    )


def _write_mrtydi_train(bn_train: Path, en_train: Path) -> None:
    with gzip.open(bn_train, "wt", encoding="utf-8") as out:
        out.write(
            json.dumps(
                {
                    "query_id": "bn-1",
                    "query": PADMA_QUERY,
                    "positive_passages": [
                        {"docid": "300#0", "title": "পদ্মা সেতু", "text": PADMA_TEXT},
                        {
                            "docid": "100#9",
                            "title": "Held out sibling",
                            "text": "এই অনুচ্ছেদটি হেল্ড আউট মিরাকল আর্টিকেলের অন্তর্ভুক্ত এবং বাদ দিতে হবে।",
                        },
                        {
                            "docid": "500#3",
                            "title": "Mr. TyDi test sibling",
                            "text": MRTYDI_TEST_SIBLING,
                        },
                    ],
                    "negative_passages": [
                        {
                            "docid": "301#0",
                            "title": "যমুনা নদী",
                            "text": "যমুনা বাংলাদেশের অন্যতম প্রধান নদী যা উত্তরাঞ্চল দিয়ে প্রবাহিত হয়েছে।",
                        }
                    ],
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
                    "negative_passages": [
                        {
                            "docid": "e2#0",
                            "title": "Chattogram",
                            "text": (
                                "Chattogram is a major coastal port city in southeastern "
                                "Bangladesh on the Karnaphuli River."
                            ),
                        },
                        {
                            "docid": "e-wands#0",
                            "title": "",
                            "text": WANDS_DOC_TEXT.upper(),
                        },
                    ],
                }
            )
            + "\n"
        )


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def v4(tmp_path_factory: pytest.TempPathFactory) -> V4Build:
    tmp_path = tmp_path_factory.mktemp("v4")
    sources = tmp_path / "sources"
    _write_sources(sources)
    parent = tmp_path / "prepared" / "parent"
    _write_parent(parent, sources)
    bn_train = tmp_path / "bn_train.jsonl.gz"
    en_train = tmp_path / "en_train.jsonl.gz"
    _write_mrtydi_train(bn_train, en_train)

    output = tmp_path / "prepared" / "v4"
    index = build_eval_index(sources)
    manifest = build_v4_dataset(
        parent,
        output,
        index,
        sources_dir=sources,
        mrtydi_bn_path=bn_train,
        mrtydi_en_path=en_train,
        root=parent,
    )
    return V4Build(
        manifest=manifest,
        output=output,
        parent=parent,
        index=index,
        bn_train=bn_train,
        en_train=en_train,
        distill=_read_rows(output / "distill_corpus.jsonl"),
        parallel=_read_rows(output / "parallel_distill.jsonl"),
        contrastive=_read_rows(output / "contrastive_train.jsonl"),
        anchors=_read_rows(output / "teacher_anchors.jsonl"),
    )


def test_v4_output_verifies_with_zero_eval_leakage(v4: V4Build) -> None:
    verify_prepared(v4.output, root=v4.parent)
    audit = sanitize({k: v4.output / INPUTS[k][0] for k in INPUTS}, v4.index, None)
    assert all(
        not entry["removed_rows"] and not entry["removed_negatives"]
        for entry in audit["inputs"].values()
    )


def test_v4_adds_clean_distill_sources(v4: V4Build) -> None:
    expected_distill = {
        "mrtydi-en-train",
        "mrtydi-bn-train-docs",
        "ecomreviews-bd-bn",
    }
    assert expected_distill <= {r["source"] for r in v4.distill}
    assert all("delivery khub bhalo" not in r["text"] for r in v4.distill)


def test_v4_excludes_wands_rows_and_negatives(v4: V4Build) -> None:
    distill_sources = {r["source"] for r in v4.distill}
    assert not ({"wands-en-catalog", "wands-en-train", "wands_train"} & distill_sources)
    assert all("solid oak dining table" not in r["text"].lower() for r in v4.distill)
    assert all(r["source"] != "wands_train" for r in v4.contrastive)
    assert all(
        "solid oak dining table" not in neg.lower()
        for r in v4.contrastive
        for neg in r.get("negatives", ())
    )
    by_id = {r["id"]: r for r in v4.contrastive}
    assert by_id["mrtydi-en-train:en-1:p0"]["negatives"] == [
        "Chattogram | Chattogram is a major coastal port city in southeastern "
        "Bangladesh on the Karnaphuli River."
    ]
    assert by_id["c-miracl"]["negatives"] == ["a brass floor lamp"]
    assert all(r["source"] not in {"wands-en-train", "wands_train"} for r in v4.anchors)


def test_v4_manifest_records_wands_exclusion(v4: V4Build) -> None:
    excl = v4.manifest["wands_eval_corpus_exclusion"]
    assert excl["wands_fully_held_out"] is True
    assert excl["wands_catalog_sampled"] is False
    assert excl["removed_parent_rows_by_file"]["distill_corpus.jsonl"] == 1
    assert excl["removed_parent_rows_by_file"]["contrastive_train.jsonl"] == 1
    assert excl["removed_parent_rows_by_file"]["teacher_anchors.jsonl"] == 1
    assert excl["removed_new_rows_by_file"]["distill_corpus.jsonl"] == 1
    assert excl["removed_new_rows_by_file"]["contrastive_train.jsonl"] == 0
    assert excl["removed_parent_negatives_by_file"]["contrastive_train.jsonl"] == 1
    assert excl["removed_new_negatives_by_file"]["contrastive_train.jsonl"] == 1


def test_v4_skips_duplicate_contrastive_pairs(v4: V4Build) -> None:
    by_id = {r["id"]: r for r in v4.contrastive}
    assert "mrtydi-bn-train:bn-1:native:0" not in by_id
    assert v4.manifest["excluded"]["contrastive_dup_mrtydi-bn-train"] == 1
    assert any(r["source"] == "mrtydi-bn-train" for r in v4.contrastive)


def test_v4_blocks_mrtydi_test_articles(v4: V4Build) -> None:
    assert all(r.get("article_id") != "500" for r in v4.distill + v4.contrastive)
    assert all(MRTYDI_TEST_SIBLING not in r["text"] for r in v4.distill)
    assert all(MRTYDI_TEST_SIBLING not in r["positive"] for r in v4.contrastive)


def test_v4_excludes_miracl_dev_siblings(v4: V4Build) -> None:
    assert all(r.get("article_id") != "100" for r in v4.distill)


def test_v4_manifest_labels_mrtydi_provenance(v4: V4Build) -> None:
    licenses = v4.manifest["source_licenses"]
    for label, repo_file, path in (
        ("mrtydi-en-train", MRTYDI_EN_TRAIN, v4.en_train),
        ("mrtydi-bn-train", MRTYDI_BN_TRAIN, v4.bn_train),
        ("mrtydi-bn-train-docs", MRTYDI_BN_TRAIN, v4.bn_train),
        ("mrtydi-bn-query-synth", MRTYDI_BN_TRAIN, v4.bn_train),
    ):
        assert licenses[label]["license"] == "Apache-2.0"
        assert licenses[label]["repo"] == MRTYDI_REPO
        assert licenses[label]["revision"] == MRTYDI_REV
        assert licenses[label]["file"] == repo_file
        assert licenses[label]["file_sha256"] == sha256_file(path)
    assert v4.manifest["files"]["contrastive_train.jsonl"]["records"] >= 3


def test_v4_adds_parallel_sources(v4: V4Build) -> None:
    assert {
        "miracl-bn-long-synth",
        "openslr53-bn-synth",
        "ecomreviews-bd-synth",
    } <= {r["source"] for r in v4.parallel}
    query_pairs = [r for r in v4.parallel if r["id"].startswith("mrtydi-bn-q:")]
    assert query_pairs
    assert all(r["source"] == "mrtydi-bn-query-synth" for r in query_pairs)
    assert all(set(r) == {"id", "source_text", "target_text", "source"} for r in v4.parallel)


def test_v4_adds_query_and_passage_anchors(v4: V4Build) -> None:
    assert {"query", "passage"} == {r["role"] for r in v4.anchors}
