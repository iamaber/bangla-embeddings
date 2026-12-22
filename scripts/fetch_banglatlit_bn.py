#!/usr/bin/env python3
"""Fetch and stage permissive BanglaTLit pairs and its unlabeled Banglish corpus."""

from __future__ import annotations

import csv
import shutil
import sys
import tempfile
import urllib.error
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (  # noqa: E402
    BENGALI_LETTER_RE,
    DATA_SOURCES,
    LATIN_RE,
    download_github,
    github_url,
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
BENGALI = BENGALI_LETTER_RE
ATTRIBUTION = (
    "Ishmam et al., BanglaTLit: A Benchmark Dataset for Back-Transliteration of Romanized "
    "Bangla (Findings of EMNLP 2024)."
)
SOURCE_URL = f"https://github.com/{REPO_ID}"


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
        for line_no, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path}:{line_no}: malformed CSV row width")
            rid, banglish, bn = (
                normalized(row["id"]),
                normalized(row["text_transliterated"]),
                normalized(row["text_bengali"]),
            )
            if record_unpaired:
                pair_texts.update(t for t in (banglish, bn) if t)
            if not (rid and banglish and bn and BENGALI.search(bn) and LATIN_RE.search(banglish)):
                continue
            pair = (bn, banglish)
            if seen_ids.get(rid, pair) != pair:
                raise ValueError(f"{path}:{line_no}: conflicting duplicate id {rid!r}")
            seen_ids[rid] = pair
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            pair_texts.update(pair)
            yield {"id": rid, "bn": bn, "banglish": banglish}


def iter_pt_documents(path: Path, pair_texts: set[str]) -> Iterator[dict[str, str]]:
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            text = normalized(line)
            if text and text not in pair_texts and text not in seen:
                seen.add(text)
                yield {"id": f"banglatlit-pt-doc-{len(seen):06d}", "text": text}


def stage(train: Path, val: Path, test: Path, pt: Path, license_path: Path, sources: Path) -> None:
    """Stage all three BanglaTLit splits after checking pair and text overlap."""
    if (digest := sha256_file(license_path)) != LICENSE_SHA256:
        raise ValueError(f"Unexpected BanglaTLit LICENSE SHA-256: {digest}")

    held_texts: set[str] = set()
    list(read_pairs(val, held_texts, record_unpaired=True))
    test_pairs = list(read_pairs(test, held_texts, record_unpaired=True))
    all_texts = set(held_texts)
    train_pairs = [
        r
        for r in read_pairs(train, all_texts)
        if r["bn"] not in held_texts and r["banglish"] not in held_texts
    ]
    pt_docs = list(iter_pt_documents(pt, all_texts))
    if not (test_pairs and train_pairs and pt_docs):
        raise ValueError("BanglaTLit parsing produced an empty required output")

    input_paths = {"train": train, "val": val, "test": test, "pt": pt, "license": license_path}
    outputs = (
        (
            "banglatlit-bn-test",
            "pairs.jsonl",
            test_pairs,
            "test",
            "Held-out evaluation only. Never train.",
            ("test", "license"),
        ),
        (
            "banglatlit-bn-train",
            "pairs.jsonl",
            train_pairs,
            "train",
            "Cross-script training pairs.",
            ("train", "val", "test", "license"),
        ),
        (
            "banglatlit-pt",
            "documents.jsonl",
            pt_docs,
            "pretraining",
            "Unlabeled distillation corpus.",
            ("pt", "train", "val", "test", "license"),
        ),
    )
    for name, out_name, rows, split, use, keys in outputs:
        directory = sources / name
        directory.mkdir(parents=True, exist_ok=True)
        lic_target = directory / "LICENSE"
        shutil.copyfile(license_path, lic_target)
        write_manifest(
            directory / "manifest.json",
            {
                "source": "BanglaTLit",
                "source_url": SOURCE_URL,
                "license": "MIT",
                "attribution": ATTRIBUTION,
                "use": use,
                "split": split,
                "inputs": [
                    {
                        "url": github_url(REPO_ID, REVISION, FILES[k]),
                        "revision": REVISION,
                        "sha256": sha256_file(input_paths[k]),
                    }
                    for k in keys
                ],
                "files": {
                    out_name: write_jsonl(directory / out_name, rows),
                    "LICENSE": {"sha256": sha256_file(lic_target)},
                },
            },
        )
        print(f"Staged {name}: {len(rows)} records")


def main() -> int:
    try:
        with tempfile.TemporaryDirectory(prefix="banglatlit-") as temp:
            paths = {
                k: download_github(REPO_ID, REVISION, fn, Path(temp) / k) for k, fn in FILES.items()
            }
            stage(
                paths["train"],
                paths["val"],
                paths["test"],
                paths["pt"],
                paths["license"],
                DATA_SOURCES,
            )
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"Failed banglatlit: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
