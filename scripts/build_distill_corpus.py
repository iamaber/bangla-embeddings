"""Expand a prepared distillation corpus with leakage-clean MIRACL Bengali passages."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_leakage import (  # noqa: E402
    EvalDenyIndex,
    load_eval_index_with_wands,
)
from scripts.check_leakage import (  # noqa: E402
    text_digest as _digest,
)
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    hash_key,
    iter_jsonl,
    manifest_ref,
    read_json,
    sha256_file,
    write_jsonl,
    write_manifest,
)
from scripts.sanitize_training_inputs import INPUTS, clean_rows, sanitize  # noqa: E402

DISTILL = INPUTS["distill"][0]
DEFAULT_PARENT = DATA_DIR / "prepared" / "hillclimb-colab-scored-02"
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "hillclimb-modal-03"
DEFAULT_LABEL = "miracl-bn-corpus"
MIN_CHARS, MAX_CHARS = 40, 1500
TEXT_FIELDS = ("text", "source_text", "target_text", "query", "positive")


def verify_zero_leakage(staged: Path, index: EvalDenyIndex, label: str) -> None:
    """Assert staged prepared files have zero EvalDenyIndex matches."""
    audit = sanitize({kind: staged / INPUTS[kind][0] for kind in INPUTS}, index, None)
    leaked = {
        n: info
        for n, info in audit["inputs"].items()
        if info["removed_rows"] or info["removed_negatives"]
    }
    if leaked:
        raise ValueError(f"staged {label} dataset failed zero-leakage check: {leaked}")


def prune_source_licenses(
    files_meta: dict[str, Any], all_licenses: dict[str, Any]
) -> dict[str, Any]:
    retained = {
        label
        for meta in files_meta.values()
        for label, count in meta["retained_sources"].items()
        if count > 0
    }
    return {label: info for label, info in sorted(all_licenses.items()) if label in retained}


def finalize_prepared_dir(
    output: Path,
    datasets: dict[str, list[dict[str, Any]]],
    index: EvalDenyIndex,
    build_manifest: Any,
    *,
    root: Path,
    label: str,
    prefix: str,
) -> dict[str, Any]:
    """Atomically write prepared JSONLs, assert zero leakage, verify manifest, and rename."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=prefix, dir=output.parent) as temporary:
        staged = Path(temporary)
        files_meta = {}
        for kind, rows in datasets.items():
            name = INPUTS[kind][0]
            meta = write_jsonl(staged / name, rows)
            files_meta[name] = {
                **meta,
                "retained_sources": dict(sorted(Counter(r["source"] for r in rows).items())),
            }
        verify_zero_leakage(staged, index, label)
        manifest = build_manifest(files_meta)
        staged.chmod(0o755)
        write_manifest(staged / "manifest.json", manifest)
        verify_prepared(staged, root)
        staged.rename(output)
    return manifest


def verify_prepared(directory: Path, root: Path = ROOT) -> dict[str, Any]:
    manifest = read_json(directory / "manifest.json")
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
            origin = root / info["manifest"]
            if info["license"] not in manifest["allowed_licenses"]:
                raise ValueError(f"{label}: license {info['license']} not allowed")
            if (
                sha256_file(origin) != info["sha256"]
                or read_json(origin)["license"] != info["license"]
            ):
                raise ValueError(f"{origin}: sha256 or license mismatch for {label}")
    return manifest


def _training_digests(rows_by_kind: dict[str, list[dict[str, Any]]]) -> set[bytes]:
    return {
        _digest(text)
        for rows in rows_by_kind.values()
        for row in rows
        for text in (*(row[f] for f in TEXT_FIELDS if f in row), *row.get("negatives", ()))
    }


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
    if passages < 1:
        raise ValueError("passages must be positive")
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if not index.held_out_articles:
        raise ValueError("eval index has no held-out articles; refusing an unaudited build")
    parent_manifest = verify_prepared(parent, root)
    if label in parent_manifest["files"][DISTILL]["retained_sources"]:
        raise ValueError(f"{label}: source label already present in {parent}")

    corpus_manifest_path = corpus_dir / "manifest.json"
    corpus_manifest = read_json(corpus_manifest_path)
    if corpus_manifest["license"] not in parent_manifest["allowed_licenses"]:
        raise ValueError(
            f"{corpus_manifest_path}: license {corpus_manifest['license']} not allowed"
        )
    documents = corpus_dir / "documents.jsonl"
    documents_sha256 = sha256_file(documents)
    if documents_sha256 != corpus_manifest["files"]["documents.jsonl"]["sha256"]:
        raise ValueError(f"{documents}: sha256 does not match its manifest")

    parent_rows: dict[str, list[dict[str, Any]]] = {}
    parent_removed: dict[str, dict[str, int]] = {}
    for kind, (name, _) in INPUTS.items():
        rem: Counter[str] = Counter()
        parent_rows[kind] = list(clean_rows(parent / name, kind, index, rem))
        parent_removed[name] = {"rows": rem["rows"], "negatives": rem["negatives"]}

    order: list[tuple[bytes, str, int]] = []
    with documents.open("rb") as inp:
        offset = 0
        for line in inp:
            if line.strip():
                doc_id = json.loads(line)["id"]
                order.append((hash_key(seed, doc_id), doc_id, offset))
            offset += len(line)
    order.sort()

    seen = _training_digests(parent_rows)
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
            if article in index.held_out_articles:
                excluded["miracl_dev_article"] += 1
            elif length < min_chars:
                excluded["too_short"] += 1
            elif length > max_chars:
                excluded["too_long"] += 1
            elif (hit := index.match(text)) is not None:
                excluded[f"eval_{hit['match_type']}"] += 1
            elif (dig := _digest(text)) in seen:
                excluded["duplicate_text"] += 1
            else:
                seen.add(dig)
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
    all_licenses = {
        **parent_manifest["source_licenses"],
        label: manifest_ref(corpus_manifest_path, root),
    }
    manifest["eval_items"] = len(index.items)
    manifest["held_out_miracl_articles"] = len(index.held_out_articles)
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
        "held_out_miracl_articles": len(index.held_out_articles),
        "eval_items": len(index.items),
        "parent_rows_removed_by_current_eval_index": parent_removed,
    }

    input_names = {name for name, _ in INPUTS.values()}
    datasets = {
        kind: ([*rows, *added] if kind == "distill" else rows) for kind, rows in parent_rows.items()
    }
    if any(not rows for rows in datasets.values()):
        raise ValueError("refusing to publish an empty training input")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".distill-corpus-", dir=output.parent) as temporary:
        staged = Path(temporary)
        for path in sorted(parent.iterdir()):
            if path.is_file() and path.name != "manifest.json" and path.name not in input_names:
                shutil.copy2(path, staged / path.name)
        manifest["files"] = {}
        for kind, rows in datasets.items():
            name = INPUTS[kind][0]
            meta = write_jsonl(staged / name, rows)
            manifest["files"][name] = {
                **meta,
                "retained_sources": dict(sorted(Counter(r["source"] for r in rows).items())),
            }
        manifest["source_licenses"] = prune_source_licenses(manifest["files"], all_licenses)
        verify_zero_leakage(staged, index, label)
        staged.chmod(0o755)
        write_manifest(staged / "manifest.json", manifest)
        verify_prepared(staged, root)
        staged.rename(output)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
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
        index = load_eval_index_with_wands(args.sources_dir, args.wands_eval_queries)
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
