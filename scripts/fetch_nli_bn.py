#!/usr/bin/env python3
"""Fetch eligible Bengali NLI workbooks and stage their premise/label data."""

from __future__ import annotations

import re
import sys
import tempfile
import urllib.error
import zipfile
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import (  # noqa: E402
    DATA_SOURCES,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)
from scripts.fetch_banglatlit_bn import download_github, github_url  # noqa: E402

REPO_ID = "FarahHaque/BNLI-Dataset"
REVISION = "5da58bf6cc70963ab9375bd91bb50e20d00d5b9a"
WORKBOOK = "BNLI_Dataset.xlsx"
LICENSE_FILE = "LICENSE"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
APPROVED_RELEASE: tuple[str, str] | None = None
SOURCE_URL = f"https://github.com/{REPO_ID}"
ATTRIBUTION = (
    "Haque et al., BNLI: A Linguistically-Refined Bengali Dataset for Natural Language "
    "Inference (CHiPSAL 2026)."
)
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
BENGALI = re.compile(r"[\u0985-\u09b9\u09ce\u09dc-\u09e1\u09f0-\u09f1]")
LABELS = {"entailment", "contradiction", "neutral"}


def read_rows(path: Path) -> Iterator[tuple[str, str, str]]:
    """Yield normalized, labeled Bengali premise/hypothesis rows from the XLSX sheet."""
    with zipfile.ZipFile(path) as workbook:
        shared_root = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
        strings = [
            "".join(node.text or "" for node in item.iter(f"{NS}t"))
            for item in shared_root.findall(f"{NS}si")
        ]
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    sheet_data = sheet.find(f"{NS}sheetData")
    if sheet_data is None:
        raise ValueError(f"{path}: missing worksheet sheetData")
    valid_rows: list[dict[str, str]] = []
    for row in sheet_data.findall(f"{NS}row"):
        values: dict[str, str] = {}
        for cell in row.findall(f"{NS}c"):
            ref = cell.get("r", "")
            column = "".join(char for char in ref if char.isalpha())
            value = cell.findtext(f"{NS}v", default="")
            if cell.get("t") == "s":
                try:
                    value = strings[int(value)]
                except (IndexError, ValueError) as exc:
                    raise ValueError(f"{path}: invalid shared string index in {ref}") from exc
            values[column] = value
        valid_rows.append(values)
    if not valid_rows:
        raise ValueError(f"{path}: empty worksheet")
    header = [valid_rows[0].get(column, "") for column in ("A", "B", "C")]
    if header != ["sentence", "output", "lebel"]:
        raise ValueError(f"{path}: unexpected BNLI header {header}")
    for row in valid_rows[1:]:
        premise = normalized(row.get("A"))
        hypothesis = normalized(row.get("B"))
        label = normalized(row.get("C")).casefold()
        if not premise or not hypothesis or label not in LABELS:
            continue
        if BENGALI.search(premise) and BENGALI.search(hypothesis):
            yield premise, hypothesis, label


def stage(workbook: Path, license_path: Path, sources: Path) -> None:
    """Stage workbook rows under the reviewed CC-BY-4.0 release contract."""
    premises: list[str] = []
    seen_premises: set[str] = set()
    nli: list[dict[str, str]] = []
    for premise, hypothesis, label in read_rows(workbook):
        if premise not in seen_premises:
            seen_premises.add(premise)
            premises.append(premise)
        nli.append(
            {
                "id": f"bnli-bn-nli-{len(nli) + 1:06d}",
                "premise": premise,
                "hypothesis": hypothesis,
                "label": label,
            }
        )
    if not nli:
        raise ValueError("BNLI workbook contains no valid Bengali NLI rows")
    docs = [{"id": f"bnli-bn-doc-{i:06d}", "text": text} for i, text in enumerate(premises, 1)]
    directory = sources / "bnli-bn"
    files = {
        "documents.jsonl": write_jsonl(directory / "documents.jsonl", docs),
        "nli.jsonl": write_jsonl(directory / "nli.jsonl", nli),
    }
    manifest = {
        "source": "BNLI-Dataset",
        "source_url": SOURCE_URL,
        "license": "CC-BY-4.0",
        "attribution": ATTRIBUTION,
        "use": "Bengali NLI training; entailment positives and contradiction hard negatives.",
        "inputs": [
            {
                "url": github_url(REPO_ID, REVISION, WORKBOOK),
                "revision": REVISION,
                "sha256": sha256_file(workbook),
            },
            {
                "url": github_url(REPO_ID, REVISION, LICENSE_FILE),
                "revision": REVISION,
                "sha256": sha256_file(license_path),
            },
        ],
        "files": files,
    }
    write_manifest(directory / "manifest.json", manifest)
    print(f"Staged bnli-bn: {len(docs)} premises, {len(nli)} NLI rows")


def main() -> None:
    try:
        with tempfile.TemporaryDirectory(prefix="bnli-") as temporary:
            license_path = Path(temporary) / LICENSE_FILE
            download_github(REPO_ID, REVISION, LICENSE_FILE, license_path)
            license_sha256 = sha256_file(license_path)
            if APPROVED_RELEASE != (REVISION, license_sha256):
                if license_sha256 == LICENSE_SHA256:
                    print(
                        "Skipped bnli-bn: repository LICENSE is Apache-2.0; terms for the "
                        "workbook with translated CC-BY-SA-4.0 SNLI premises are unclear."
                    )
                else:
                    print(
                        f"Skipped bnli-bn: unreviewed repository LICENSE SHA-256 {license_sha256}."
                    )
                return
            workbook = Path(temporary) / WORKBOOK
            download_github(REPO_ID, REVISION, WORKBOOK, workbook)
            stage(workbook, license_path, DATA_SOURCES)
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"Skipped bnli-bn: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
