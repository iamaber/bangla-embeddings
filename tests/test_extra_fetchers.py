"""Network-free parser and staging tests for the extra permissive fetchers."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts import fetch_banglatlit_bn as banglatlit
from scripts import fetch_distill_banglish as distill
from scripts import fetch_indicqa_bn as indicqa
from scripts.common import sha256_file
from scripts.verify_sources import verify
from tests.conftest import read_json, read_jsonl


def _write_csv(path: Path, header: list[str], rows: list[tuple[str, ...]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)


def test_banglatlit_stage_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hdr = ["id", "text_transliterated", "text_bengali"]
    test, val, train, pt, lic = (
        tmp_path / n for n in ("test.csv", "val.csv", "train.csv", "pt.txt", "LICENSE")
    )
    _write_csv(test, hdr, [("test-id", "test,\nbanglish", " বাংলা  পরীক্ষা ")])
    _write_csv(val, hdr, [("val-id", "val banglish", "ভ্যাল লেখা")])
    _write_csv(
        train,
        hdr,
        [
            ("train-held-test", " test,\nbanglish  ", "অন্য বাংলা"),
            ("train-held-val", "অন্য Roman", "ভ্যাল  লেখা"),
            ("train-1", "  novel   phrase ", "নতুন বাক্য"),
            ("train-duplicate", "novel phrase", "নতুন বাক্য"),
            ("train-2", "another phrase", "আরেক বাংলা"),
            ("wrong-script", "ইংরেজি নেই", "বাংলা ঠিক"),
            ("incomplete", "omitted from output", " "),
        ],
    )
    pt.write_text(
        "বাংলা পরীক্ষা\nval banglish\nভ্যাল লেখা\ntest, banglish\nanother phrase\n"
        "omitted from output\nnew  standalone\nnew standalone\n   \n",
        encoding="utf-8",
    )
    lic.write_text("synthetic MIT", encoding="utf-8")
    monkeypatch.setattr(banglatlit, "LICENSE_SHA256", sha256_file(lic))
    sources = tmp_path / "sources"
    banglatlit.stage(train, val, test, pt, lic, sources)

    assert read_jsonl(sources / "banglatlit-bn-test" / "pairs.jsonl") == [
        {"id": "test-id", "bn": "বাংলা পরীক্ষা", "banglish": "test, banglish"}
    ]
    assert read_jsonl(sources / "banglatlit-bn-train" / "pairs.jsonl") == [
        {"id": "train-1", "bn": "নতুন বাক্য", "banglish": "novel phrase"},
        {"id": "train-2", "bn": "আরেক বাংলা", "banglish": "another phrase"},
    ]
    assert read_jsonl(sources / "banglatlit-pt" / "documents.jsonl") == [
        {"id": "banglatlit-pt-doc-000001", "text": "omitted from output"},
        {"id": "banglatlit-pt-doc-000002", "text": "new standalone"},
    ]
    for name in ("banglatlit-bn-test", "banglatlit-bn-train", "banglatlit-pt"):
        summary, _ = verify(sources / name / "manifest.json", sources_root=sources)
        assert "MIT" in summary

    bad = tmp_path / "bad.csv"
    bad.write_text("id,text\n1,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected CSV columns"):
        list(banglatlit.read_pairs(bad, set()))
    conflict = tmp_path / "conflict.csv"
    _write_csv(conflict, hdr, [("same", "roman one", "বাংলা এক"), ("same", "roman two", "বাংলা দুই")])
    with pytest.raises(ValueError, match="conflicting duplicate id"):
        list(banglatlit.read_pairs(conflict, set()))


def test_indicqa_staging_and_conflict_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write_raw(path: Path, *, conflict: bool = False) -> None:
        qas = [
            {
                "id": "q1",
                "question": "প্রশ্ন  এক?",
                "answers": [{"text": "উত্তর"}, {"text": "আর উত্তর"}],
            },
            {"id": "q1", "question": "প্রশ্ন এক?", "answers": [{"text": "উত্তর"}]},
            {"id": "q2", "question": "প্রশ্ন এক?", "answers": [{"text": "উত্তর"}]},
            {"id": "q3", "question": "উত্তরহীন?", "answers": [{"text": ""}]},
            *(
                [{"id": "q1", "question": "ভিন্ন প্রশ্ন?", "answers": [{"text": "উত্তর"}]}]
                if conflict
                else []
            ),
        ]
        payload = {
            "data": [
                {"paragraphs": [{"context": " এক\n  অনুচ্ছেদ ", "qas": qas[:2]}]},
                {"paragraphs": [{"context": "এক অনুচ্ছেদ", "qas": qas[2:]}]},
            ]
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    raw, card, sources = tmp_path / "indicqa.json", tmp_path / "README.md", tmp_path / "sources"
    write_raw(raw)
    card.write_text("synthetic CC-BY", encoding="utf-8")
    monkeypatch.setattr(indicqa, "CARD_SHA256", sha256_file(card))
    indicqa.stage(raw, card, sources)

    d = sources / "indicqa-bn-eval"
    assert read_jsonl(d / "documents.jsonl") == [
        {"id": "indicqa-bn-doc-000001", "text": "এক অনুচ্ছেদ"}
    ]
    assert read_jsonl(d / "queries.jsonl") == [
        {"id": "indicqa-bn-q-q1", "text": "প্রশ্ন এক?"},
        {"id": "indicqa-bn-q-q2", "text": "প্রশ্ন এক?"},
    ]
    assert read_json(d / "manifest.json")["grade_scale"] == [1]
    verify(d / "manifest.json", sources_root=sources)

    bad_raw, bad_src = tmp_path / "bad.json", tmp_path / "bad_src"
    write_raw(bad_raw, conflict=True)
    with pytest.raises(ValueError, match="conflicting question text"):
        indicqa.stage(bad_raw, card, bad_src)
    assert not bad_src.exists()


def test_bnsentmix_parser_normalizes_deduplicates_and_stages(tmp_path: Path) -> None:
    csv_path = tmp_path / "bnsentmix.csv"
    _write_csv(
        csv_path,
        ["sentence1", "label"],
        [
            ("  Cafe\u0301   bhalo ", "pos"),
            ("Café bhalo", "neg"),
            ("   ", "neu"),
            ("not বাংলা?", "mix"),
        ],
    )
    docs = list(distill.iter_documents(distill.read_bnsentmix_text(csv_path), "bnsentmix-bn"))
    assert docs == [
        {"id": "bnsentmix-bn-doc-000001", "text": "Café bhalo"},
        {"id": "bnsentmix-bn-doc-000002", "text": "not বাংলা?"},
    ]
    sources = tmp_path / "sources"
    distill.stage(docs, [("dataset.csv", csv_path)], sources)
    verify(sources / "bnsentmix-bn" / "manifest.json", sources_root=sources)
