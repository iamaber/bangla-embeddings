"""Shared normalization, JSONL, hashing, and manifest helpers."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATA_SOURCES = DATA_DIR / "sources"


def normalized(value: str | None) -> str:
    """Apply NFC normalization and collapse whitespace runs to single spaces."""
    if not value:
        return ""
    return " ".join(unicodedata.normalize("NFC", value).split())


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Write compact UTF-8 JSONL and return {'sha256': ..., 'records': count}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    with path.open("wb") as out:
        for record in records:
            line = (
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            out.write(line)
            digest.update(line)
            count += 1
    return {"sha256": digest.hexdigest(), "records": count}


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Write a formatted manifest JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
