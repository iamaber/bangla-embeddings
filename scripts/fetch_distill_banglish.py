#!/usr/bin/env python3
"""Fetch permissive BnSentMix Bengali-English code-mixed corpus for unlabeled distillation."""

from __future__ import annotations

import csv
import sys
import tempfile
import urllib.error
from collections.abc import Iterable, Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (  # noqa: E402
    DATA_SOURCES,
    download_github,
    github_url,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

NAME = "bnsentmix-bn"
REPO = "Nishita2000/BnSentMix"
REVISION = "70097367d262f0c1e90afa13509a221fa504c592"
DATA_FILE = "data/Bengali English Code-Mixed Dataset.csv"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
DATA_SHA256 = "f91347325b32ffca5b42d41b81673b7e112c943166ef30cc4b30c0ec55ef9383"
LICENSE_URL = "https://aclanthology.org/2025.loreslm-1.4.pdf"


def read_bnsentmix_text(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or "sentence1" not in reader.fieldnames:
            raise ValueError(f"{path}: missing BnSentMix sentence1 column")
        for line_no, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path}:{line_no}: malformed CSV row width")
            yield row["sentence1"]


def iter_documents(texts: Iterable[str], source: str = NAME) -> Iterator[dict[str, str]]:
    seen: set[str] = set()
    for raw in texts:
        text = normalized(raw)
        if text and text not in seen:
            seen.add(text)
            yield {"id": f"{source}-doc-{len(seen):06d}", "text": text}


def stage(
    documents: list[dict[str, str]], input_paths: list[tuple[str, Path]], sources: Path
) -> None:
    if not documents:
        raise ValueError(f"{NAME}: no documents to stage")
    directory = sources / NAME
    write_manifest(
        directory / "manifest.json",
        {
            "source": REPO,
            "source_url": f"https://github.com/{REPO}",
            "license": "CC-BY-4.0",
            "license_url": LICENSE_URL,
            "attribution": "Alam et al., BnSentMix (LoResLM 2025).",
            "use": "Unlabeled Banglish/code-mixed distillation only.",
            "inputs": [
                {
                    "url": github_url(REPO, REVISION, fn),
                    "revision": REVISION,
                    "sha256": sha256_file(p),
                }
                for fn, p in input_paths
            ],
            "files": {"documents.jsonl": write_jsonl(directory / "documents.jsonl", documents)},
        },
    )
    print(f"Staged {NAME}: {len(documents)} documents")


def main() -> int:
    try:
        with tempfile.TemporaryDirectory(prefix=f"{NAME}-") as tmp:
            root = Path(tmp)
            lic = download_github(REPO, REVISION, "LICENSE", root / "LICENSE")
            if sha256_file(lic) != LICENSE_SHA256:
                raise ValueError(f"{NAME}: unexpected LICENSE SHA-256")
            csv_path = download_github(REPO, REVISION, DATA_FILE, root / Path(DATA_FILE).name)
            if sha256_file(csv_path) != DATA_SHA256:
                raise ValueError(f"{NAME}: pinned data file SHA-256 mismatch")
            docs = list(iter_documents(read_bnsentmix_text(csv_path), NAME))
            stage(docs, [("LICENSE", lic), (DATA_FILE, csv_path)], DATA_SOURCES)
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        print(f"Failed {NAME}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
