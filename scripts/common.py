"""Shared normalization, JSONL, hashing, download, and manifest helpers."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import sys
import unicodedata
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from banglatok_embed.hybrid import DEFAULT_BM25_B, DEFAULT_BM25_K1  # noqa: E402
from banglatok_embed.student import (  # noqa: E402
    sha256_file as sha256_file,
)
from banglatok_embed.student import (  # noqa: E402
    write_manifest as write_manifest,
)

DATA_DIR = REPO_ROOT / "data"
DATA_SOURCES = DATA_DIR / "sources"
BENGALI_RE = re.compile(r"[\u0980-\u09ff]")
BENGALI_LETTER_RE = re.compile(r"[\u0985-\u09b9\u09ce\u09dc-\u09e1\u09f0-\u09f1]")
LATIN_RE = re.compile(r"[A-Za-z]")
USER_AGENT = "banglatok-embed/1.0"


def normalized(value: str | None) -> str:
    """Apply NFC normalization and collapse whitespace runs to single spaces."""
    return " ".join(unicodedata.normalize("NFC", value).split()) if value else ""


def format_doc_text(title: str | None, body: str | None) -> str:
    """Combine optional title and body with ' | ' after NFC normalization."""
    t, b = normalized(title), normalized(body)
    return f"{t} | {b}" if t and b else (t or b)


def hash_key(seed: int, key: str) -> bytes:
    """Deterministic seeded SHA-256 sort key."""
    return hashlib.sha256(f"{seed}:{key}".encode()).digest()


def hash_order(values: Iterable[str]) -> list[str]:
    """Sort identifiers deterministically by SHA-256 digest."""
    return sorted(values, key=lambda v: (hashlib.sha256(v.encode()).digest(), v))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from plain UTF-8 JSONL with malformed-line context."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def iter_jsonl_or_gz(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from plain or gzipped UTF-8 JSONL."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as inp:
        for line in inp:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Write compact UTF-8 JSONL and return {'sha256': ..., 'records': count}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    with path.open("wb") as out:
        for record in records:
            line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
            out.write(line)
            digest.update(line)
            count += 1
    return {"sha256": digest.hexdigest(), "records": count}


def manifest_ref(path: Path, root: Path = REPO_ROOT) -> dict[str, str]:
    """Return license, relative manifest path, and SHA-256 reference for a manifest."""
    data = json.loads(path.read_bytes())
    try:
        ref = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        ref = str(path.resolve())
    return {"license": data["license"], "manifest": ref, "sha256": sha256_file(path)}


def download_url(url: str, dest: Path, *, timeout: int = 120) -> Path:
    """Download URL to dest atomically with timeout and User-Agent."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def github_url(repo: str, revision: str, filename: str) -> str:
    """Return a raw GitHub URL for a pinned file."""
    encoded = urllib.parse.quote(filename, safe="/")
    return f"https://raw.githubusercontent.com/{repo}/{revision}/{encoded}"


def download_github(repo: str, revision: str, filename: str, dest: Path) -> Path:
    """Stream one pinned GitHub file to a local path."""
    return download_url(github_url(repo, revision, filename), dest)


def hf_input_entry(repo: str, revision: str, filename: str, sha256: str) -> dict[str, str]:
    """Standard pinned Hugging Face dataset input provenance entry."""
    return {
        "url": f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}",
        "revision": revision,
        "sha256": sha256,
    }


def format_output_stem(
    parts: Sequence[str],
    explicit: str | None,
    parser: argparse.ArgumentParser,
    flag: str,
    *,
    bm25_weight: float = 0.0,
    bm25_k1: float = DEFAULT_BM25_K1,
    bm25_b: float = DEFAULT_BM25_B,
    bm25_script_gate: bool = True,
) -> str:
    """Build and validate a safe filename stem for eval/benchmark reports."""
    if explicit is None:
        all_parts = list(parts)
        if bm25_weight > 0.0:
            suffix = f"bm25w{bm25_weight:g}"
            if bm25_k1 != DEFAULT_BM25_K1:
                suffix += f"_k1{bm25_k1:g}"
            if bm25_b != DEFAULT_BM25_B:
                suffix += f"_b{bm25_b:g}"
            if not bm25_script_gate:
                suffix += "_nogate"
            all_parts.append(suffix)
        stem = re.sub(r"[^\w.-]+", "-", "__".join(all_parts))
    else:
        stem = explicit
    if not re.fullmatch(r"[\w.-]+", stem) or stem in {".", ".."}:
        parser.error(f"{flag} must be a filename stem (letters, numbers, _, -, .)")
    return stem
