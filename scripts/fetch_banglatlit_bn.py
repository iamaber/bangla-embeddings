#!/usr/bin/env python3
"""Fetch and stage permissive BanglaTLit pairs and its unlabeled Banglish corpus."""

from __future__ import annotations

import csv
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path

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

REPO_ID = "farhanishmam/BanglaTLit"
REVISION = "f780fcdd5176ddfe6364ffe7948acb6a1c2ea58e"
LICENSE_SHA256 = "ba15fda9d76721237b0d28e38b222d9e457c12fb048cd3c513685b263d69fe9d"
FILES = {
    "train": "data/BanglaTLit_train.csv",
    "val": "data/BanglaTLiT_val.csv",
    "test": "data/BanglaTLiT_test.csv",
    "pt": "data/BanglaTLit-PT.txt",
    "license": "LICENSE",
}
BENGALI = re.compile(r"[\u0985-\u09b9\u09ce\u09dc-\u09e1\u09f0-\u09f1]")
LATIN = re.compile(r"[A-Za-z]")
ATTRIBUTION = (
    "Ishmam et al., BanglaTLit: A Benchmark Dataset for Back-Transliteration of Romanized "
    "Bangla (Findings of EMNLP 2024)."
)
SOURCE_URL = "https://github.com/farhanishmam/BanglaTLit"


def github_url(repo: str, revision: str, filename: str) -> str:
    """Return a raw GitHub URL for a pinned file."""
    encoded = urllib.parse.quote(filename, safe="/")
    return f"https://raw.githubusercontent.com/{repo}/{revision}/{encoded}"


def download_github(repo: str, revision: str, filename: str, destination: Path) -> None:
    """Stream one pinned GitHub file to a local path."""
    request = urllib.request.Request(
        github_url(repo, revision, filename), headers={"User-Agent": "bangla-embeddings/0.1"}
    )
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def read_pairs(
    path: Path, pair_texts: set[str], *, record_unpaired: bool = False
) -> Iterator[dict[str, str]]:
    """Read clean Bengali/Banglish pairs and collect raw text for overlap removal."""
    required = ["id", "text_transliterated", "text_bengali"]
    seen_pairs: set[tuple[str, str]] = set()
    seen_ids: dict[str, tuple[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != required:
            raise ValueError(f"{path}: expected CSV columns {required}, got {reader.fieldnames}")
        for line_number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{line_number}: malformed CSV row width")
            record_id = normalized(row["id"])
            banglish = normalized(row["text_transliterated"])
            bn = normalized(row["text_bengali"])
            if record_unpaired:
                pair_texts.update(text for text in (banglish, bn) if text)
            if not record_id or not banglish or not bn:
                continue
            if not BENGALI.search(bn) or not LATIN.search(banglish):
                continue
            pair = (bn, banglish)
            previous = seen_ids.get(record_id)
            if previous is not None and previous != pair:
                raise ValueError(f"{path}:{line_number}: conflicting duplicate id {record_id!r}")
            seen_ids[record_id] = pair
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            pair_texts.add(banglish)
            pair_texts.add(bn)
            yield {"id": record_id, "bn": bn, "banglish": banglish}


def iter_pt_documents(path: Path, pair_texts: set[str]) -> Iterator[dict[str, str]]:
    """Normalize PT lines, removing exact pair-text overlap and duplicates."""
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            text = normalized(line)
            if not text or text in pair_texts or text in seen:
                continue
            seen.add(text)
            yield {"id": f"banglatlit-pt-doc-{len(seen):06d}", "text": text}


def _input(filename: str, path: Path) -> dict[str, str]:
    return {
        "url": github_url(REPO_ID, REVISION, filename),
        "revision": REVISION,
        "sha256": sha256_file(path),
    }


def stage(train: Path, val: Path, test: Path, pt: Path, license_path: Path, sources: Path) -> None:
    """Stage all three BanglaTLit splits after checking pair and text overlap."""
    license_digest = sha256_file(license_path)
    if license_digest != LICENSE_SHA256:
        raise ValueError(f"Unexpected BanglaTLit LICENSE SHA-256: {license_digest}")

    held_texts: set[str] = set()
    list(read_pairs(val, held_texts, record_unpaired=True))
    test_pairs = list(read_pairs(test, held_texts, record_unpaired=True))
    all_pair_texts = set(held_texts)
    train_pairs = [
        row
        for row in read_pairs(train, all_pair_texts)
        if row["bn"] not in held_texts and row["banglish"] not in held_texts
    ]
    pt_documents = list(iter_pt_documents(pt, all_pair_texts))
    if not test_pairs or not train_pairs or not pt_documents:
        raise ValueError("BanglaTLit parsing produced an empty required output")

    outputs = (
        (
            "banglatlit-bn-test",
            "pairs.jsonl",
            test_pairs,
            "test",
            "Held-out evaluation only (Tier 2). Never train or distill.",
            [FILES["test"], FILES["license"]],
        ),
        (
            "banglatlit-bn-train",
            "pairs.jsonl",
            train_pairs,
            "train",
            "Cross-script training only after teacher-scoring and noise filtering.",
            [FILES["train"], FILES["val"], FILES["test"], FILES["license"]],
        ),
        (
            "banglatlit-pt",
            "documents.jsonl",
            pt_documents,
            "pretraining",
            "Unlabeled distillation only; exact overlaps with all BanglaTLit pair splits removed.",
            [FILES["pt"], FILES["train"], FILES["val"], FILES["test"], FILES["license"]],
        ),
    )
    input_paths = {"train": train, "val": val, "test": test, "pt": pt, "license": license_path}
    for name, output_name, rows, split, use, input_names in outputs:
        directory = sources / name
        directory.mkdir(parents=True, exist_ok=True)
        license_target = directory / "LICENSE"
        shutil.copyfile(license_path, license_target)
        metadata = {
            "source": "BanglaTLit",
            "source_url": SOURCE_URL,
            "license": "MIT",
            "attribution": ATTRIBUTION,
            "use": use,
            "split": split,
            "inputs": [
                _input(filename, input_paths[key])
                for key, filename in FILES.items()
                if filename in input_names
            ],
            "files": {
                output_name: write_jsonl(directory / output_name, rows),
                "LICENSE": {"sha256": sha256_file(license_target)},
            },
        }
        write_manifest(directory / "manifest.json", metadata)
        print(f"Staged {name}: {len(rows)} records")


def main() -> None:
    try:
        with tempfile.TemporaryDirectory(prefix="banglatlit-") as temp:
            paths = {key: Path(temp) / key for key in FILES}
            for key, filename in FILES.items():
                download_github(REPO_ID, REVISION, filename, paths[key])
            stage(
                paths["train"],
                paths["val"],
                paths["test"],
                paths["pt"],
                paths["license"],
                DATA_SOURCES,
            )
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"Skipped banglatlit: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
