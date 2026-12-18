from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "data"
SOURCES = DATA / "sources"

BENGALI = re.compile(r"[\u0985-\u09b9\u09ce\u09dc-\u09e1\u09f0-\u09f1]")
LATIN = re.compile(r"[A-Za-z]")

JSONL_FILES = {
    "queries.jsonl",
    "queries_latn.jsonl",
    "documents.jsonl",
    "qrels.jsonl",
    "pairs.jsonl",
    "items.jsonl",
    "transcripts.jsonl",
    "reviews.jsonl",
}


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def iter_rows(path: Path, metadata: dict[str, Any]):
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as inp:
        for count, line in enumerate(inp, 1):
            digest.update(line)
            row = json.loads(line.decode("utf-8"))
            require(isinstance(row, dict), f"{path}:{count}: expected object")
            yield row, f"{path}:{count}"
    require(count > 0 and count == metadata["records"], f"{path}: record count mismatch")
    require(digest.hexdigest() == metadata["sha256"], f"{path}: SHA-256 mismatch")


def require_text(row: dict[str, Any], key: str, loc: Any) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{loc}: invalid {key}")
    return value


def add_unique(seen: set[Any], key: Any, loc: str) -> None:
    require(key not in seen, f"{loc}: duplicate key")
    seen.add(key)


def _validate_grade_scale(metadata: dict[str, Any], manifest: Path) -> set[int]:
    raw_scale = metadata.get("grade_scale")
    if raw_scale is None:
        return {0, 1, 2}
    require(
        isinstance(raw_scale, list)
        and bool(raw_scale)
        and all(type(g) is int and g >= 0 for g in raw_scale),
        f"{manifest}: invalid grade_scale",
    )
    return set(raw_scale)


def _resolve_corpus_ids(
    manifest: Path,
    metadata: dict[str, Any],
    sources_root: Path,
    corpus_cache: dict[Path, set[str]],
) -> set[str]:
    corpus_rel = metadata.get("corpus_source")
    require_text({"corpus_source": corpus_rel}, "corpus_source", manifest)
    corpus_dir = (manifest.parent / str(corpus_rel)).resolve()
    require(
        corpus_dir.is_relative_to(sources_root.resolve()),
        f"{manifest}: corpus_source escapes data/sources",
    )
    corpus_manifest_path = corpus_dir / "manifest.json"
    require(corpus_manifest_path.is_file(), f"{manifest}: missing corpus manifest")
    if corpus_dir not in corpus_cache:
        corpus_meta = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
        doc_meta = corpus_meta.get("files", {}).get("documents.jsonl")
        require(isinstance(doc_meta, dict), f"{corpus_manifest_path}: missing documents.jsonl")
        doc_ids: set[str] = set()
        for row, loc in iter_rows(corpus_dir / "documents.jsonl", doc_meta):
            add_unique(doc_ids, require_text(row, "id", loc), loc)
            require_text(row, "text", loc)
        corpus_cache[corpus_dir] = doc_ids
    return corpus_cache[corpus_dir]


def verify(
    manifest: Path,
    *,
    sources_root: Path = SOURCES,
    corpus_cache: dict[Path, set[str]] | None = None,
) -> tuple[str, dict[str, int]]:
    if corpus_cache is None:
        corpus_cache = {}
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    for field in ("source", "source_url", "license", "use"):
        require_text(metadata, field, manifest)
    require(
        metadata["source_url"].startswith("https://"),
        f"{manifest}: invalid source URL",
    )
    inputs = metadata.get("inputs")
    require(isinstance(inputs, list) and bool(inputs), f"{manifest}: no inputs")
    for entry in inputs:
        require(
            require_text(entry, "url", manifest).startswith("https://"),
            f"{manifest}: input URL",
        )
        require(
            bool(entry.get("sha256") or entry.get("revision")),
            f"{manifest}: unpinned input",
        )

    expected_grades = _validate_grade_scale(metadata, manifest)
    seen: dict[str, set[Any]] = {}
    counts: dict[str, int] = {}
    pairs: set[tuple[str, str]] = set()
    grades: set[int] = set()
    files = metadata["files"]

    def checked_path(name: str) -> Path:
        path = manifest.parent / name
        require(
            path.resolve().is_relative_to(manifest.parent.resolve()),
            f"{manifest}: unsafe filename",
        )
        return path

    for name in sorted(name for name in files if name != "qrels.jsonl"):
        path = checked_path(name)
        if name not in JSONL_FILES:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            require(actual == files[name]["sha256"], f"{path}: SHA-256 mismatch")
            continue

        ids: set[Any] = set()
        seen[name] = ids
        for row, loc in iter_rows(path, files[name]):
            add_unique(ids, require_text(row, "id", loc), loc)
            if name == "pairs.jsonl":
                if "bn" in row:
                    bn = require_text(row, "bn", loc)
                    if "en" in row:
                        other = require_text(row, "en", loc)
                    elif "banglish" in row:
                        other = require_text(row, "banglish", loc)
                    else:
                        raise ValueError(f"{loc}: missing en or banglish field")
                    require(
                        bool(BENGALI.search(bn) and LATIN.search(other)),
                        f"{loc}: wrong scripts",
                    )
                    add_unique(pairs, (bn, other), loc)
                elif "query" in row and "text" in row:
                    require(isinstance(row.get("query"), str), f"{loc}: invalid query")
                    require_text(row, "text", loc)
                else:
                    raise ValueError(f"{loc}: expected bn+(en|banglish) or query+text")
            elif name == "items.jsonl":
                require_text(row, "query", loc)
                passages = row.get("passages")
                require(
                    isinstance(passages, list)
                    and bool(passages)
                    and all(isinstance(p, str) and p.strip() for p in passages),
                    f"{loc}: invalid passages",
                )
                annotations = row.get("passage_annotations")
                require(
                    isinstance(annotations, list)
                    and all(type(a) is int for a in annotations),
                    f"{loc}: invalid passage_annotations",
                )
            else:
                value = require_text(row, "text", loc)
                if name == "queries_latn.jsonl":
                    require(bool(LATIN.search(value)), f"{loc}: expected Latin script")
                if name == "transcripts.jsonl":
                    require(
                        not ({"speaker", "speaker_id", "user_id"} & row.keys()),
                        f"{loc}: speaker field present",
                    )
                if name == "reviews.jsonl":
                    require_text(row, "product_group", loc)
                    require_text(row, "product", loc)
                    require_text(row, "category", loc)
                    require(
                        row.get("script") in {"bengali", "latin", "mixed"},
                        f"{loc}: invalid script bucket",
                    )
        counts[name] = len(ids)

    if "qrels.jsonl" in files:
        path = checked_path("qrels.jsonl")
        if "documents.jsonl" in seen:
            doc_ids = seen["documents.jsonl"]
        elif "corpus_source" in metadata:
            doc_ids = _resolve_corpus_ids(manifest, metadata, sources_root, corpus_cache)
        else:
            doc_ids = set()
        query_ids = seen.get("queries.jsonl", set())
        judgments: set[Any] = set()
        seen["qrels.jsonl"] = judgments
        for row, loc in iter_rows(path, files["qrels.jsonl"]):
            qid = require_text(row, "query_id", loc)
            did = require_text(row, "document_id", loc)
            require(qid in query_ids and did in doc_ids, f"{loc}: dangling judgment")
            grade = row.get("grade")
            require(
                type(grade) is int and grade in expected_grades,
                f"{loc}: invalid grade",
            )
            grades.add(grade)
            add_unique(judgments, (qid, did), loc)
        counts["qrels.jsonl"] = len(judgments)

    require(bool(counts), f"{manifest}: no recognized records")
    if "documents.jsonl" in seen:
        corpus_cache[manifest.parent.resolve()] = seen["documents.jsonl"]
    if "queries_latn.jsonl" in seen:
        require("queries.jsonl" in seen, f"{manifest}: queries_latn.jsonl requires queries.jsonl")
        require(
            seen["queries_latn.jsonl"] == seen["queries.jsonl"],
            f"{manifest}: queries_latn.jsonl IDs do not match queries.jsonl",
        )
    if "qrels.jsonl" in seen:
        require(grades == expected_grades, f"{manifest}: missing relevance grades")

    rel = manifest.parent.resolve().relative_to(sources_root.resolve().parent)
    return f"{rel} | {metadata['license']} | {counts}", counts


def check_git_hygiene(repo_root: Path = REPO_ROOT) -> None:
    result = subprocess.check_output(["git", "ls-files", "--", "data/"], cwd=repo_root, text=True)
    require(not result.strip(), "data files are tracked")
    subprocess.run(
        ["git", "check-ignore", "-q", "data/verify_sources.py"],
        cwd=repo_root,
        check=True,
    )


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    manifests = [Path(arg).resolve() for arg in args] or sorted(SOURCES.rglob("manifest.json"))
    require(bool(manifests), "no source manifests")
    corpus_cache: dict[Path, set[str]] = {}
    for path in manifests:
        require(path.is_relative_to(SOURCES.resolve()), f"outside sources: {path}")
        summary, _ = verify(path, sources_root=SOURCES, corpus_cache=corpus_cache)
        print(summary)
    check_git_hygiene(REPO_ROOT)
    print("Data is ignored and untracked.")


if __name__ == "__main__":
    main()
