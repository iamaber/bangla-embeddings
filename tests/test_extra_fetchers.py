"""Network-free parser and staging tests for the extra permissive fetchers."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

from scripts import fetch_banglatlit_bn as banglatlit
from scripts import fetch_distill_banglish as distill
from scripts import fetch_indicqa_bn as indicqa
from scripts import fetch_nli_bn as nli
from scripts.common import sha256_file
from scripts.verify_sources import verify


def _write_pairs(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "text_transliterated", "text_bengali"])
        writer.writerows(rows)


def test_banglatlit_filters_heldout_text_and_deduplicates_pt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test = tmp_path / "test.csv"
    val = tmp_path / "val.csv"
    train = tmp_path / "train.csv"
    pt = tmp_path / "pt.txt"
    license_path = tmp_path / "LICENSE"
    _write_pairs(test, [("test-id", "test,\nbanglish", " বাংলা  পরীক্ষা ")])
    _write_pairs(val, [("val-id", "val banglish", "ভ্যাল লেখা")])
    _write_pairs(
        train,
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
    license_path.write_text("synthetic MIT", encoding="utf-8")
    monkeypatch.setattr(banglatlit, "LICENSE_SHA256", sha256_file(license_path))
    sources = tmp_path / "sources"

    banglatlit.stage(train, val, test, pt, license_path, sources)

    test_dir = sources / "banglatlit-bn-test"
    train_dir = sources / "banglatlit-bn-train"
    pt_dir = sources / "banglatlit-pt"
    test_rows = [json.loads(line) for line in (test_dir / "pairs.jsonl").read_text().splitlines()]
    train_rows = [json.loads(line) for line in (train_dir / "pairs.jsonl").read_text().splitlines()]
    pt_rows = [json.loads(line) for line in (pt_dir / "documents.jsonl").read_text().splitlines()]
    assert test_rows == [{"id": "test-id", "bn": "বাংলা পরীক্ষা", "banglish": "test, banglish"}]
    assert train_rows == [
        {"id": "train-1", "bn": "নতুন বাক্য", "banglish": "novel phrase"},
        {"id": "train-2", "bn": "আরেক বাংলা", "banglish": "another phrase"},
    ]
    assert pt_rows == [
        {"id": "banglatlit-pt-doc-000001", "text": "omitted from output"},
        {"id": "banglatlit-pt-doc-000002", "text": "new standalone"},
    ]
    for directory in (test_dir, train_dir, pt_dir):
        summary, _ = verify(directory / "manifest.json", sources_root=sources)
        assert "MIT" in summary
    assert (test_dir / "LICENSE").read_text() == "synthetic MIT"


def test_banglatlit_rejects_bad_csv_and_conflicting_ids(tmp_path: Path) -> None:
    bad_header = tmp_path / "bad-header.csv"
    bad_header.write_text("id,text\n1,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected CSV columns"):
        list(banglatlit.read_pairs(bad_header, set()))
    conflicting = tmp_path / "conflicting.csv"
    _write_pairs(
        conflicting,
        [("same", "roman one", "বাংলা এক"), ("same", "roman two", "বাংলা দুই")],
    )
    with pytest.raises(ValueError, match="conflicting duplicate id"):
        list(banglatlit.read_pairs(conflicting, set()))


def _indicqa_fixture(path: Path, conflict: bool = False) -> None:
    same_context = " এক\n  অনুচ্ছেদ "
    rows = [
        {
            "id": "q1",
            "question": "প্রশ্ন  এক?",
            "answers": [{"text": "উত্তর"}, {"text": "আর উত্তর"}],
        },
        {"id": "q1", "question": "প্রশ্ন এক?", "answers": [{"text": "উত্তর"}]},
        {"id": "q2", "question": "প্রশ্ন এক?", "answers": [{"text": "উত্তর"}]},
        {"id": "q3", "question": "উত্তরহীন?", "category": "NO", "answers": [{"text": ""}]},
    ]
    if conflict:
        rows.append({"id": "q1", "question": "ভিন্ন প্রশ্ন?", "answers": [{"text": "উত্তর"}]})
    path.write_text(
        json.dumps(
            {
                "data": [
                    {"paragraphs": [{"context": same_context, "qas": rows[:2]}]},
                    {"paragraphs": [{"context": "এক অনুচ্ছেদ", "qas": rows[2:]}]},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_indicqa_positive_qrels_and_deduplication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "indicqa.json"
    card = tmp_path / "README.md"
    _indicqa_fixture(raw)
    card.write_text("synthetic CC-BY", encoding="utf-8")
    monkeypatch.setattr(indicqa, "CARD_SHA256", sha256_file(card))
    sources = tmp_path / "sources"

    indicqa.stage(raw, card, sources)

    directory = sources / "indicqa-bn-eval"
    docs = [json.loads(line) for line in (directory / "documents.jsonl").read_text().splitlines()]
    queries = [json.loads(line) for line in (directory / "queries.jsonl").read_text().splitlines()]
    qrels = [json.loads(line) for line in (directory / "qrels.jsonl").read_text().splitlines()]
    assert docs == [{"id": "indicqa-bn-doc-000001", "text": "এক অনুচ্ছেদ"}]
    assert queries == [
        {"id": "indicqa-bn-q-q1", "text": "প্রশ্ন এক?"},
        {"id": "indicqa-bn-q-q2", "text": "প্রশ্ন এক?"},
    ]
    assert qrels == [
        {"query_id": "indicqa-bn-q-q1", "document_id": "indicqa-bn-doc-000001", "grade": 1},
        {"query_id": "indicqa-bn-q-q2", "document_id": "indicqa-bn-doc-000001", "grade": 1},
    ]
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["grade_scale"] == [1]
    assert manifest["limitations"] == ["QA rows without a nonblank answer were excluded."]
    verify(directory / "manifest.json", sources_root=sources)


def test_indicqa_conflicting_id_fails_before_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "indicqa.json"
    card = tmp_path / "README.md"
    _indicqa_fixture(raw, conflict=True)
    card.write_text("synthetic CC-BY", encoding="utf-8")
    monkeypatch.setattr(indicqa, "CARD_SHA256", sha256_file(card))
    sources = tmp_path / "sources"
    with pytest.raises(ValueError, match="conflicting question text"):
        indicqa.stage(raw, card, sources)
    assert not sources.exists()


def _write_xlsx(path: Path) -> None:
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ET = ElementTree
    strings = [
        "sentence",
        "output",
        "lebel",
        "বাবা  বাড়ি",
        "বাবা বাড়ি",
        "পরিবার বাইরে",
        "entailment",
        "পরিবার ভিতরে",
        "contradiction",
        "unknown",
        "plain English",
    ]
    shared = ET.Element(
        f"{{{namespace}}}sst", count=str(len(strings)), uniqueCount=str(len(strings))
    )
    for text in strings:
        item = ET.SubElement(shared, f"{{{namespace}}}si")
        ET.SubElement(item, f"{{{namespace}}}t").text = text
    rows = [
        [0, 1, 2],
        [3, 5, 6],
        [4, 7, 8],
        [3, 5, 9],
        [10, 5, 6],
        [3, 5, None],
    ]
    sheet = ET.Element(f"{{{namespace}}}worksheet")
    sheet_data = ET.SubElement(sheet, f"{{{namespace}}}sheetData")
    for row_number, row_values in enumerate(rows, 1):
        row = ET.SubElement(sheet_data, f"{{{namespace}}}row", r=str(row_number))
        for column, index in zip("ABCD", row_values, strict=False):
            if index is None:
                continue
            cell = ET.SubElement(row, f"{{{namespace}}}c", r=f"{column}{row_number}", t="s")
            ET.SubElement(cell, f"{{{namespace}}}v").text = str(index)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/sharedStrings.xml", ET.tostring(shared, encoding="utf-8"))
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet, encoding="utf-8"))


def test_bnli_excel_parser_and_auxiliary_verifier_checksum(tmp_path: Path) -> None:
    workbook = tmp_path / "bnli.xlsx"
    license_path = tmp_path / "LICENSE"
    _write_xlsx(workbook)
    license_path.write_text("synthetic reviewed release", encoding="utf-8")
    sources = tmp_path / "sources"

    nli.stage(workbook, license_path, sources)

    directory = sources / "bnli-bn"
    docs = [json.loads(line) for line in (directory / "documents.jsonl").read_text().splitlines()]
    rows = [json.loads(line) for line in (directory / "nli.jsonl").read_text().splitlines()]
    assert docs == [{"id": "bnli-bn-doc-000001", "text": "বাবা বাড়ি"}]
    assert rows == [
        {
            "id": "bnli-bn-nli-000001",
            "premise": "বাবা বাড়ি",
            "hypothesis": "পরিবার বাইরে",
            "label": "entailment",
        },
        {
            "id": "bnli-bn-nli-000002",
            "premise": "বাবা বাড়ি",
            "hypothesis": "পরিবার ভিতরে",
            "label": "contradiction",
        },
    ]
    verify(directory / "manifest.json", sources_root=sources)
    with (directory / "nli.jsonl").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify(directory / "manifest.json", sources_root=sources)


def test_distillation_parsers_normalize_and_deduplicate(tmp_path: Path) -> None:
    csv_path = tmp_path / "bnsentmix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sentence1", "label"])
        writer.writerows(
            [
                ("  Cafe\u0301   bhalo ", "positive"),
                ("Café bhalo", "negative"),
                ("   ", "neutral"),
                ("not বাংলা?", "mixed"),
            ]
        )
    train = tmp_path / "train.json"
    test = tmp_path / "test.json"
    train.write_text(
        json.dumps([{"text": " cafe\u0301 bhalo "}, {"text": "বাংলা   text"}], ensure_ascii=False),
        encoding="utf-8",
    )
    test.write_text(
        json.dumps([{"text": "বাংলা text"}, {"text": "new sentence"}], ensure_ascii=False),
        encoding="utf-8",
    )
    csv_documents = list(
        distill.iter_documents(distill.read_bnsentmix_text(csv_path), "bnsentmix-bn")
    )
    json_documents = list(
        distill.iter_documents(
            (text for path in (train, test) for text in distill.read_tbolid_text(path)), "tbolid-bn"
        )
    )
    assert csv_documents == [
        {"id": "bnsentmix-bn-doc-000001", "text": "Café bhalo"},
        {"id": "bnsentmix-bn-doc-000002", "text": "not বাংলা?"},
    ]
    assert json_documents == [
        {"id": "tbolid-bn-doc-000001", "text": "café bhalo"},
        {"id": "tbolid-bn-doc-000002", "text": "বাংলা text"},
        {"id": "tbolid-bn-doc-000003", "text": "new sentence"},
    ]
    spec = distill.SourceSpec(
        name="bnsentmix-bn",
        repo="Nishita2000/BnSentMix",
        revision="deadbeef",
        data_files=("dataset.csv",),
        data_license="CC-BY-4.0",
        license_sha256="ignored-in-parser-test",
        attribution="synthetic attribution",
        parser=distill.read_bnsentmix_text,
        license_url="https://example.test/CC-BY-4.0",
    )
    sources = tmp_path / "sources"
    distill.stage_source(spec, csv_documents, [("dataset.csv", csv_path)], sources)
    verify(sources / "bnsentmix-bn" / "manifest.json", sources_root=sources)
