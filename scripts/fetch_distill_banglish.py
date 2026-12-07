#!/usr/bin/env python3
"""Fetch permissive Bengali code-mixed corpora for unlabeled distillation."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import urllib.error
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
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
from scripts.fetch_banglatlit_bn import download_github, github_url  # noqa: E402

BN_SENTMIX_REVISION = "70097367d262f0c1e90afa13509a221fa504c592"
TB_OLID_REVISION = "11dda0dba5fe66699529d0e4b92f11771cf17e1c"
APACHE_LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
TB_OLID_LICENSE_SHA256 = "8486a10c4393cee1c25392769ddd3b2d6c242d6ec7928e1414efff7dfb2f07ef"
BNSENTMIX_DATA_SHA256 = "f91347325b32ffca5b42d41b81673b7e112c943166ef30cc4b30c0ec55ef9383"
CC_BY_GRANT = "https://aclanthology.org/2025.loreslm-1.4.pdf"


@dataclass(frozen=True)
class SourceSpec:
    name: str
    repo: str
    revision: str
    data_files: tuple[str, ...]
    data_license: str | None
    license_sha256: str
    attribution: str
    parser: Callable[[Path], Iterable[str]]
    license_url: str | None = None
    data_sha256: str | None = None


def read_bnsentmix_text(path: Path) -> Iterator[str]:
    """Read BnSentMix's sentence1 column, rejecting malformed CSV rows."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or "sentence1" not in reader.fieldnames:
            raise ValueError(f"{path}: missing BnSentMix sentence1 column")
        for line_number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{line_number}: malformed CSV row width")
            yield row["sentence1"]


def read_tbolid_text(path: Path) -> Iterator[str]:
    """Read the text field from one TB-OLID JSON array."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{path}[{index}]: expected object")
        text = row.get("text")
        if not isinstance(text, str):
            raise ValueError(f"{path}[{index}]: expected string text field")
        yield text


def iter_documents(texts: Iterable[str], source: str) -> Iterator[dict[str, str]]:
    """Normalize and deduplicate unlabeled text in deterministic input order."""
    seen: set[str] = set()
    for raw_text in texts:
        text = normalized(raw_text)
        if not text or text in seen:
            continue
        seen.add(text)
        yield {"id": f"{source}-doc-{len(seen):06d}", "text": text}


def stage_source(
    spec: SourceSpec,
    documents: list[dict[str, str]],
    input_paths: list[tuple[str, Path]],
    sources: Path,
) -> None:
    """Stage validated documents and provenance for an already-approved source."""
    if not documents:
        raise ValueError(f"{spec.name}: no documents to stage")
    directory = sources / spec.name
    files = {"documents.jsonl": write_jsonl(directory / "documents.jsonl", documents)}
    inputs = [
        {
            "url": github_url(spec.repo, spec.revision, filename),
            "revision": spec.revision,
            "sha256": sha256_file(path),
        }
        for filename, path in input_paths
    ]
    manifest = {
        "source": spec.repo,
        "source_url": f"https://github.com/{spec.repo}",
        "license": spec.data_license,
        "license_url": spec.license_url or github_url(spec.repo, spec.revision, "LICENSE"),
        "attribution": spec.attribution,
        "use": "Unlabeled Banglish/code-mixed distillation only.",
        "inputs": inputs,
        "files": files,
    }
    write_manifest(directory / "manifest.json", manifest)
    print(f"Staged {spec.name}: {len(documents)} documents")


def _bnsentmix_spec() -> SourceSpec:
    return SourceSpec(
        name="bnsentmix-bn",
        repo="Nishita2000/BnSentMix",
        revision=BN_SENTMIX_REVISION,
        data_files=("data/Bengali English Code-Mixed Dataset.csv",),
        data_license="CC-BY-4.0",
        license_sha256=APACHE_LICENSE_SHA256,
        attribution=(
            "Alam et al., BnSentMix: A Diverse Bengali-English Code-Mixed Dataset for "
            "Sentiment Analysis (LoResLM 2025)."
        ),
        parser=read_bnsentmix_text,
        license_url=CC_BY_GRANT,
        data_sha256=BNSENTMIX_DATA_SHA256,
    )


def _tbolid_spec() -> SourceSpec:
    return SourceSpec(
        name="tbolid-bn",
        repo="LanguageTechnologyLab/TB-OLID",
        revision=TB_OLID_REVISION,
        data_files=("train.json", "test.json"),
        data_license=None,
        license_sha256=TB_OLID_LICENSE_SHA256,
        attribution=(
            "Raihan et al., Offensive Language Identification in Transliterated and "
            "Code-Mixed Bangla (BLP 2023)."
        ),
        parser=read_tbolid_text,
    )


def fetch_source(spec: SourceSpec, sources: Path = DATA_SOURCES) -> None:
    """Check the license and pinned file before staging one approved dataset."""
    try:
        with tempfile.TemporaryDirectory(prefix=f"{spec.name}-") as temporary:
            root = Path(temporary)
            license_path = root / "LICENSE"
            download_github(spec.repo, spec.revision, "LICENSE", license_path)
            license_digest = sha256_file(license_path)
            if license_digest != spec.license_sha256:
                print(f"Skipped {spec.name}: unreviewed LICENSE SHA-256 {license_digest}.")
                return
            if spec.data_license is None:
                print(
                    "Skipped tbolid-bn: pinned repository is AGPL-3.0; no verified "
                    "CC-BY-4.0 dataset grant."
                )
                return
            if spec.data_license not in {"MIT", "CC-BY-4.0"}:
                print(f"Skipped {spec.name}: data license {spec.data_license} is not allowlisted.")
                return
            paths: list[tuple[str, Path]] = []
            for filename in spec.data_files:
                path = root / Path(filename).name
                download_github(spec.repo, spec.revision, filename, path)
                if spec.data_sha256 and sha256_file(path) != spec.data_sha256:
                    print(f"Skipped {spec.name}: pinned data file SHA-256 mismatch for {filename}.")
                    return
                paths.append((filename, path))
            documents = list(
                iter_documents((text for _, path in paths for text in spec.parser(path)), spec.name)
            )
            stage_source(spec, documents, [("LICENSE", license_path), *paths], sources)
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"Skipped {spec.name}: {exc}", file=sys.stderr)


def main() -> None:
    fetch_source(_bnsentmix_spec())
    fetch_source(_tbolid_spec())


if __name__ == "__main__":
    main()
