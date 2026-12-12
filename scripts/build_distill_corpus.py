"""Expand a prepared distillation corpus with leakage-clean MIRACL Bengali corpus passages.

The parent prepared directory is copied unchanged except for ``distill_corpus.jsonl``, which
keeps every original row and appends ``--miracl-passages`` new passages from the local MIRACL
Bengali corpus in seeded hash order. A passage is excluded when it belongs to a MIRACL dev
article (judged passages and their siblings), matches the held-out evaluation deny index,
duplicates an existing training text, or falls outside the character-length bounds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_leakage import (  # noqa: E402
    EvalDenyIndex,
    build_eval_index,
    canonicalize,
    index_wands_holdout,
)
from scripts.common import DATA_DIR, DATA_SOURCES, sha256_file, write_manifest  # noqa: E402
from scripts.generate_banglish_views import iter_jsonl  # noqa: E402
from scripts.sanitize_training_inputs import INPUTS  # noqa: E402

DISTILL = INPUTS["distill"][0]
DEFAULT_PARENT = DATA_DIR / "prepared" / "hillclimb-colab-scored-02"
DEFAULT_PARENT_SHA256 = "b3f836be00bb6baa15c5ab37e07589ec033c99c2faa6f00be1cec7fb53c11ac8"
DEFAULT_ARCHIVE = ROOT / "outputs" / "colab" / "clean-colab-02" / "audited-scored.tar.gz"
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "hillclimb-modal-03"
DEFAULT_LABEL = "miracl-bn-corpus"
MIN_CHARS = 40
# 99th percentile of the corpus is ~1.6k characters; the student trains at 256 tokens, so
# longer passages would mostly be truncated boilerplate (lists, tables).
MAX_CHARS = 1500
# Every text field a training row can carry; used to reject new passages that repeat one.
TEXT_FIELDS = ("text", "source_text", "target_text", "query", "positive")


def _digest(text: str) -> bytes:
    return hashlib.blake2b(canonicalize(text).encode("utf-8"), digest_size=16).digest()


def verify_prepared(directory: Path, root: Path = ROOT) -> dict[str, Any]:
    """Apply the Colab ``verify_data`` receipt checks to a prepared directory."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    scoring = manifest.get("banglatlit_quality")
    if scoring and sha256_file(directory / scoring["file"]) != scoring["sha256"]:
        raise ValueError(f"{directory}: {scoring['file']} sha256 mismatch")
    if set(manifest["files"]) != {name for name, _ in INPUTS.values()}:
        raise ValueError(f"{directory}: unexpected training file set")
    for name, expected in manifest["files"].items():
        path = directory / name
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(f"{path}: sha256 mismatch")
        labels = Counter(row["source"] for row in iter_jsonl(path))
        if labels.total() != expected["records"] or labels != expected["retained_sources"]:
            raise ValueError(f"{path}: record or source counts mismatch")
        for label in labels:
            info = manifest["source_licenses"][label]
            if info["license"] not in manifest["allowed_licenses"]:
                raise ValueError(f"{label}: license {info['license']} not allowed")
            origin = root / info["manifest"]
            if sha256_file(origin) != info["sha256"]:
                raise ValueError(f"{origin}: sha256 mismatch for {label}")
            if json.loads(origin.read_bytes())["license"] != info["license"]:
                raise ValueError(f"{origin}: license mismatch for {label}")
    return manifest


def extract_parent(archive: Path, parent: Path, root: Path = ROOT) -> None:
    """Extract only the prepared parent directory from a Colab archive into ``root``."""
    prefix = parent.resolve().relative_to(root.resolve()).as_posix() + "/"
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.name.startswith(prefix)]
        if not members:
            raise FileNotFoundError(f"{archive}: no members under {prefix}")
        tar.extractall(root, members=members, filter="data")


def _training_digests(parent: Path) -> set[bytes]:
    seen: set[bytes] = set()
    for name, _ in INPUTS.values():
        for row in iter_jsonl(parent / name):
            for field in TEXT_FIELDS:
                if field in row:
                    seen.add(_digest(row[field]))
            for negative in row.get("negatives", ()):
                seen.add(_digest(negative))
    return seen


def build_distill_corpus(
    parent: Path,
    output: Path,
    index: EvalDenyIndex,
    *,
    corpus_dir: Path,
    passages: int,
    seed: int = 0,
    label: str = DEFAULT_LABEL,
    min_chars: int = MIN_CHARS,
    max_chars: int = MAX_CHARS,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Write ``output`` as ``parent`` plus ``passages`` new clean MIRACL corpus passages."""
    if passages < 1:
        raise ValueError("passages must be positive")
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if not index.miracl_dev_articles:
        raise ValueError("eval index has no MIRACL dev articles; refusing an unaudited build")
    parent_manifest = verify_prepared(parent, root)
    if label in parent_manifest["files"][DISTILL]["retained_sources"]:
        raise ValueError(f"{label}: source label already present in {parent}")

    corpus_manifest_path = corpus_dir / "manifest.json"
    corpus_manifest = json.loads(corpus_manifest_path.read_bytes())
    license_name = corpus_manifest["license"]
    if license_name not in parent_manifest["allowed_licenses"]:
        raise ValueError(f"{corpus_manifest_path}: license {license_name} not allowed")
    documents = corpus_dir / "documents.jsonl"
    documents_sha256 = sha256_file(documents)
    if documents_sha256 != corpus_manifest["files"]["documents.jsonl"]["sha256"]:
        raise ValueError(f"{documents}: sha256 does not match its manifest")

    # Seeded hash order over passage IDs; keep byte offsets so the corpus is not held in memory.
    order: list[tuple[bytes, str, int]] = []
    with documents.open("rb") as inp:
        offset = 0
        for line in inp:
            if line.strip():
                doc_id = json.loads(line)["id"]
                key = hashlib.sha256(f"{seed}:{doc_id}".encode()).digest()
                order.append((key, doc_id, offset))
            offset += len(line)
    order.sort()

    seen = _training_digests(parent)
    excluded: Counter[str] = Counter()
    added: list[dict[str, str]] = []
    scanned = 0
    with documents.open("rb") as inp:
        for _, doc_id, offset in order:
            if len(added) == passages:
                break
            scanned += 1
            inp.seek(offset)
            text = json.loads(inp.readline())["text"]
            article = doc_id.partition("#")[0]
            length = len(text.strip())
            if article in index.miracl_dev_articles:
                excluded["miracl_dev_article"] += 1
            elif length < min_chars:
                excluded["too_short"] += 1
            elif length > max_chars:
                excluded["too_long"] += 1
            elif (hit := index.match(text)) is not None:
                excluded[f"eval_{hit['match_type']}"] += 1
            elif (digest := _digest(text)) in seen:
                excluded["duplicate_text"] += 1
            else:
                seen.add(digest)
                added.append(
                    {
                        "id": f"{label}:{doc_id}",
                        "text": text,
                        "source": label,
                        "article_id": article,
                    }
                )
    if len(added) < passages:
        raise ValueError(f"only {len(added)} clean passages available; {passages} requested")

    manifest = json.loads(json.dumps(parent_manifest))
    try:
        manifest_ref = corpus_manifest_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        manifest_ref = str(corpus_manifest_path.resolve())
    manifest["source_licenses"][label] = {
        "license": license_name,
        "manifest": manifest_ref,
        "sha256": sha256_file(corpus_manifest_path),
    }
    manifest["distill_expansion"] = {
        "parent": parent.name,
        "parent_manifest_sha256": sha256_file(parent / "manifest.json"),
        "source": label,
        "corpus_documents_sha256": documents_sha256,
        "corpus_passages": len(order),
        "order": "sha256(f'{seed}:{id}') ascending",
        "seed": seed,
        "requested": passages,
        "added": len(added),
        "scanned": scanned,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "excluded": dict(sorted(excluded.items())),
        "held_out_miracl_articles": len(index.miracl_dev_articles),
        "eval_items": len(index.items),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".distill-corpus-", dir=output.parent) as temporary:
        staged = Path(temporary)
        for path in sorted(parent.iterdir()):
            if path.is_file() and path.name not in {DISTILL, "manifest.json"}:
                shutil.copy2(path, staged / path.name)
        shutil.copyfile(parent / DISTILL, staged / DISTILL)
        with (staged / DISTILL).open("ab") as out:
            for row in added:
                out.write(
                    (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                )
        sources = Counter(manifest["files"][DISTILL]["retained_sources"])
        sources[label] = len(added)
        manifest["files"][DISTILL] = {
            "records": sources.total(),
            "retained_sources": dict(sorted(sources.items())),
            "sha256": sha256_file(staged / DISTILL),
        }
        staged.chmod(0o755)
        write_manifest(staged / "manifest.json", manifest)
        verify_prepared(staged, root)
        staged.rename(output)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument(
        "--parent-manifest-sha256",
        default=DEFAULT_PARENT_SHA256,
        help="expected sha256 of the parent manifest.json ('' to skip)",
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--miracl-passages", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label", default=DEFAULT_LABEL)
    parser.add_argument("--min-chars", type=int, default=MIN_CHARS)
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS)
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument(
        "--wands-eval-queries",
        type=Path,
        default=DATA_DIR / "prepared" / "wands_split" / "wands_eval" / "queries.jsonl",
    )
    args = parser.parse_args(argv)
    try:
        if not args.parent.is_dir():
            extract_parent(args.archive, args.parent)
        actual = sha256_file(args.parent / "manifest.json")
        if args.parent_manifest_sha256 and actual != args.parent_manifest_sha256:
            raise ValueError(f"{args.parent}/manifest.json sha256 {actual} is not expected")
        index = build_eval_index(args.sources_dir, require_complete=True)
        wands = args.sources_dir / "wands-en"
        index_wands_holdout(
            index,
            iter_jsonl(args.wands_eval_queries),
            iter_jsonl(wands / "qrels.jsonl"),
            iter_jsonl(wands / "documents.jsonl"),
        )
        manifest = build_distill_corpus(
            args.parent,
            args.output,
            index,
            corpus_dir=args.sources_dir / "miracl-bn-corpus",
            passages=args.miracl_passages,
            seed=args.seed,
            label=args.label,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(manifest["distill_expansion"], indent=2))
    print(f"{args.output}/manifest.json sha256 {sha256_file(args.output / 'manifest.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
