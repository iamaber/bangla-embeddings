from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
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
from scripts.check_leakage import build_eval_index
from scripts.common import sha256_file
from scripts.sanitize_training_inputs import INPUTS, sanitize
from tests.conftest import (
    c_row,
    make_prepared_parent,
    manifest_entry,
    read_jsonl,
    stage_retrieval,
    stage_source,
)

HELD_DOC = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima"
HELD_Q = "which ancient city stands beside the wide eastern river delta"
WANDS_DOC = "Solid oak dining table with six upholstered chairs and walnut finish for family rooms."
PADMA_Q = "পদ্মা সেতু কোন নদীর উপর নির্মিত হয়েছে?"
PADMA_TXT = "পদ্মা সেতু বাংলাদেশের পদ্মা নদীর উপর নির্মিত একটি বহুমুখী সড়ক ও রেল সেতু।"
MRTYDI_SIBLING = "এই অনুচ্ছেদটি মিস্টার টাইডি পরীক্ষার বিচারকৃত নিবন্ধের অংশ তাই প্রশিক্ষণে আসবে না।"
MIRACL_CLEAN = (
    "বাংলাদেশের নদীমাতৃক প্রকৃতি ও সবুজ শস্যক্ষেতের দৃশ্য ভ্রমণকারীদের মন জয় করে "
    "এবং প্রতি বছর অসংখ্য মানুষ এখানে ঘুরতে আসে।"
)


def _write_gz(path: Path, row: dict[str, Any]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_fixture(
    tmp_path: Path, *, extra_licenses: dict[str, Any] | None = None, **build_kw: Any
) -> SimpleNamespace:
    sources = tmp_path / "sources"
    corpus_m = stage_retrieval(sources / "miracl-bn-corpus", docs=[("100#0", HELD_DOC)])
    stage_retrieval(
        sources / "miracl-bn-dev",
        queries=[("q1", HELD_Q)],
        qrels=[("q1", "100#0", 1)],
        extra={"corpus_source": "../miracl-bn-corpus"},
    )
    stage_retrieval(
        sources / "mrtydi-bn-test",
        docs=[("500#0", "held out mrtydi doc text")],
        queries=[("mq1", "held q")],
        qrels=[("mq1", "500#0", 1)],
    )
    wands_m = stage_retrieval(
        sources / "wands-en",
        docs=[("w1", WANDS_DOC)],
        queries=[("wq1", "walnut dining chair set")],
        license_name="MIT",
    )
    for name, fn, lic, rows in (
        (
            "ecomreviews-bd",
            "reviews.jsonl",
            "CC-BY-4.0",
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
        ),
        (
            "openslr53-bn",
            "transcripts.jsonl",
            "CC-BY-SA-4.0",
            [{"id": "s1", "text": "আজকের আবহাওয়া খুব সুন্দর এবং আকাশ একদম পরিষ্কার আছে।"}],
        ),
    ):
        stage_source(sources / name, {fn: rows}, license_name=lic)

    miracl_ref, wands_ref = manifest_entry(corpus_m, "Apache-2.0"), manifest_entry(wands_m, "MIT")
    parent = make_prepared_parent(
        tmp_path / "prepared" / "parent",
        {
            "distill": [
                {
                    "id": "miracl-bn-corpus:200#0",
                    "text": MIRACL_CLEAN,
                    "source": "miracl-bn-corpus",
                    "article_id": "200",
                },
                {"id": "wands-parent-doc", "text": WANDS_DOC, "source": "wands-en-train"},
                {"id": "parent-leaked-eval", "text": HELD_DOC, "source": "miracl-bn-corpus"},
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
                {"id": "a1", "text": WANDS_DOC, "source": "wands-en-train", "role": "passage"}
            ],
            "contrastive": [
                c_row("c1", "chair", WANDS_DOC, ["metal lamp"], lang="en", source="wands_train"),
                c_row(
                    "c-miracl",
                    PADMA_Q,
                    f"পদ্মা সেতু | {PADMA_TXT}",
                    [WANDS_DOC, "a brass floor lamp"],
                    source="miracl-bn-train",
                    grades=[0, 2],
                    teacher_neg_scores=[-1.0, 2.5],
                ),
            ],
        },
        {
            "miracl-bn-corpus": miracl_ref,
            "miracl-bn-train": miracl_ref,
            "wands-en-train": wands_ref,
            "wands_train": wands_ref,
            **(extra_licenses or {}),
        },
        allowed_licenses=["Apache-2.0", "MIT", "CC-BY-4.0", "CC-BY-SA-4.0"],
    )

    bn_train, en_train = tmp_path / "bn_train.jsonl.gz", tmp_path / "en_train.jsonl.gz"
    with gzip.open(bn_train, "wt", encoding="utf-8") as out:
        for row in (
            {
                "query_id": "bn-1",
                "query": PADMA_Q,
                "positive_passages": [
                    {"docid": "300#0", "title": "পদ্মা সেতু", "text": PADMA_TXT},
                    {
                        "docid": "100#9",
                        "title": "Held",
                        "text": "এই অনুচ্ছেদটি হেল্ড আউট মিরাকল আর্টিকেলের অন্তর্ভুক্ত এবং বাদ দিতে হবে।",
                    },
                    {"docid": "500#3", "title": "Mr. TyDi", "text": MRTYDI_SIBLING},
                ],
                "negative_passages": [
                    {
                        "docid": "301#0",
                        "title": "যমুনা নদী",
                        "text": "যমুনা বাংলাদেশের অন্যতম প্রধান নদী যা উত্তরাঞ্চল দিয়ে প্রবাহিত হয়েছে।",
                    },
                    {"docid": "302#0", "title": "আলাদা শিরোনাম", "text": HELD_DOC},
                ],
            },
            {
                "query_id": "bn-orphan",
                "query": "অনাথ প্রশ্ন যার কোনো পরিষ্কার নথি নেই?",
                "positive_passages": [{"docid": "500#4", "title": "Held", "text": MRTYDI_SIBLING}],
                "negative_passages": [],
            },
        ):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    with gzip.open(en_train, "wt", encoding="utf-8") as out:
        for row in (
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
                            "Chattogram is a major coastal port city in southeastern Bangladesh "
                            "on the Karnaphuli River."
                        ),
                    },
                    {"docid": "e-wands#0", "title": "", "text": WANDS_DOC.upper()},
                ],
            },
            {
                "query_id": "en-wands-q",
                "query": "Walnut Dining Chair Set!",
                "positive_passages": [
                    {
                        "docid": "e3#0",
                        "title": "Chair",
                        "text": "Unrelated clean passage that is long enough for distillation.",
                    }
                ],
                "negative_passages": [],
            },
        ):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    output, index = tmp_path / "prepared" / "v4", build_eval_index(sources)
    manifest = build_v4_dataset(
        parent,
        output,
        index,
        sources_dir=sources,
        mrtydi_bn_path=bn_train,
        mrtydi_en_path=en_train,
        root=parent,
        **build_kw,
    )
    return SimpleNamespace(
        manifest=manifest,
        output=output,
        parent=parent,
        index=index,
        bn_train=bn_train,
        en_train=en_train,
        **{k: read_jsonl(output / INPUTS[k][0]) for k in INPUTS},
    )


@pytest.fixture(scope="module")
def v4(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    return _build_fixture(tmp_path_factory.mktemp("v4"))


def test_v4_output_verifies_and_adds_clean_sources(v4: SimpleNamespace) -> None:
    verify_prepared(v4.output, root=v4.parent)
    audit = sanitize({k: v4.output / INPUTS[k][0] for k in INPUTS}, v4.index, None)
    assert all(
        not e["removed_rows"] and not e["removed_negatives"] for e in audit["inputs"].values()
    )
    assert {"mrtydi-en-train", "mrtydi-bn-train-docs", "ecomreviews-bd-bn"} <= {
        r["source"] for r in v4.distill
    }
    assert all("delivery khub bhalo" not in r["text"] for r in v4.distill)
    assert {"miracl-bn-long-synth", "openslr53-bn-synth", "ecomreviews-bd-synth"} <= {
        r["source"] for r in v4.parallel
    }
    q_pairs = [r for r in v4.parallel if r["id"].startswith("mrtydi-bn-q:")]
    assert q_pairs and all(r["source"] == "mrtydi-bn-query-synth" for r in q_pairs)
    assert {"query", "passage"} == {r["role"] for r in v4.anchors}


def test_v4_excludes_wands_held_articles_and_duplicates(v4: SimpleNamespace) -> None:
    assert not (
        {"wands-en-catalog", "wands-en-train", "wands_train"} & {r["source"] for r in v4.distill}
    )
    assert all("solid oak dining table" not in r["text"].lower() for r in v4.distill)
    assert all(r["source"] != "wands_train" for r in v4.contrastive)
    assert all(
        "solid oak dining table" not in n.lower()
        for r in v4.contrastive
        for n in r.get("negatives", ())
    )
    by_id = {r["id"]: r for r in v4.contrastive}
    assert (
        by_id["c-miracl"]["negatives"] == ["a brass floor lamp"]
        and by_id["c-miracl"]["grades"] == [2]
        and by_id["c-miracl"]["teacher_neg_scores"] == [2.5]
        and "mrtydi-bn-train:bn-1:native:0" not in by_id
    )
    assert v4.manifest["excluded"]["contrastive_dup_mrtydi-bn-train"] == 1
    assert all(r.get("article_id") not in {"100", "500"} for r in v4.distill + v4.contrastive)
    assert all(
        MRTYDI_SIBLING not in r.get("text", r.get("positive", ""))
        for r in v4.distill + v4.contrastive
    )
    excl = v4.manifest["wands_eval_corpus_exclusion"]
    assert excl["wands_fully_held_out"] and not excl["wands_catalog_sampled"]
    assert excl["removed_parent_rows_by_file"] == {
        "distill_corpus.jsonl": 1,
        "parallel_distill.jsonl": 0,
        "teacher_anchors.jsonl": 1,
        "contrastive_train.jsonl": 1,
    }
    assert (
        excl["removed_new_rows_by_file"]["distill_corpus.jsonl"],
        excl["removed_parent_negatives_by_file"]["contrastive_train.jsonl"],
        excl["removed_new_negatives_by_file"]["contrastive_train.jsonl"],
    ) == (1, 1, 1)
    # Verify parent re-filtering, raw-body, orphan mrtydi-bn, and WANDS query exclusion.
    assert (
        v4.manifest["parent_rows_removed_by_current_eval_index"]["distill_corpus.jsonl"]["rows"]
        == 1
    )
    assert all(HELD_DOC not in r.get("text", "") for r in v4.distill)
    assert all("bn-orphan" not in r["id"] for r in v4.parallel + v4.anchors)
    assert all("en-wands-q" not in r["id"] for r in v4.contrastive + v4.anchors)


def test_v4_provenance_and_license_pruning(tmp_path: Path, v4: SimpleNamespace) -> None:
    licenses = v4.manifest["source_licenses"]
    for label, rfile, path in (
        ("mrtydi-en-train", MRTYDI_EN_TRAIN, v4.en_train),
        ("mrtydi-bn-train", MRTYDI_BN_TRAIN, v4.bn_train),
        ("mrtydi-bn-train-docs", MRTYDI_BN_TRAIN, v4.bn_train),
        ("mrtydi-bn-query-synth", MRTYDI_BN_TRAIN, v4.bn_train),
    ):
        assert (
            licenses[label]["license"],
            licenses[label]["repo"],
            licenses[label]["revision"],
            licenses[label]["file"],
            licenses[label]["file_sha256"],
        ) == ("Apache-2.0", MRTYDI_REPO, MRTYDI_REV, rfile, sha256_file(path))
    pruned = _build_fixture(
        tmp_path,
        extra_licenses={
            "legacy-nc": {
                "license": "CC-BY-NC-4.0",
                "manifest": "data/sources/legacy/manifest.json",
                "sha256": "0" * 64,
            }
        },
        max_ecom_bn_docs=0,
        max_ecom_parallel=0,
        max_openslr_parallel=0,
        max_miracl_parallel=0,
    )
    verify_prepared(pruned.output, root=pruned.parent)
    retained = {
        lbl
        for m in pruned.manifest["files"].values()
        for lbl, n in m["retained_sources"].items()
        if n > 0
    }
    assert set(pruned.manifest["source_licenses"]) == retained and not (
        {"wands-en-train", "wands_train", "legacy-nc", "miracl-bn-long-synth"}
        & set(pruned.manifest["source_licenses"])
    )
