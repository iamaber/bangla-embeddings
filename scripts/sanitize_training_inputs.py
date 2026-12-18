"""Remove held-out text from prepared distillation, anchor, and contrastive inputs."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_leakage import (  # noqa: E402
    EvalDenyIndex,
    build_eval_index,
    index_wands_holdout,
)
from scripts.common import DATA_DIR, DATA_SOURCES, sha256_file, write_jsonl, write_manifest  # noqa: E402
from scripts.generate_banglish_views import iter_jsonl  # noqa: E402

INPUTS = {
    "distill": ("distill_corpus.jsonl", ("text",)),
    "parallel": ("parallel_distill.jsonl", ("source_text", "target_text")),
    "anchors": ("teacher_anchors.jsonl", ("text",)),
    "contrastive": ("contrastive_train.jsonl", ("query", "positive")),
}


def clean_rows(
    path: Path, kind: str, index: EvalDenyIndex, removed: Counter[str]
) -> Iterator[dict[str, Any]]:
    _, keys = INPUTS[kind]
    for row in iter_jsonl(path):
        article_id = row.get("article_id")
        if article_id is not None:
            if not isinstance(article_id, str) or not article_id.strip():
                raise ValueError(f"{path}: article_id must be a nonblank Wikipedia page ID")
            if article_id.strip().partition("#")[0] in index.held_out_articles:
                removed["rows"] += 1
                continue
        if any(index.match(row[key]) is not None for key in keys):
            removed["rows"] += 1
            continue
        if kind == "contrastive":
            negatives = row["negatives"]
            kept_idx = [i for i, text in enumerate(negatives) if index.match(text) is None]
            removed["negatives"] += len(negatives) - len(kept_idx)
            row["negatives"] = [negatives[i] for i in kept_idx]
            for aligned in ("grades", "teacher_neg_scores"):
                vals = row.get(aligned)
                if isinstance(vals, list) and len(vals) == len(negatives):
                    row[aligned] = [vals[i] for i in kept_idx]
        yield row


def sanitize(
    inputs: dict[str, Path], index: EvalDenyIndex, output_dir: Path | None
) -> dict[str, Any]:
    def scan(destination: Path | None) -> dict[str, Any]:
        manifest: dict[str, Any] = {"eval_items": len(index.items), "inputs": {}, "files": {}}
        for kind, path in inputs.items():
            name, _ = INPUTS[kind]
            removed: Counter[str] = Counter()
            kept = clean_rows(path, kind, index, removed)
            result = (
                {"records": sum(1 for _ in kept)}
                if destination is None
                else write_jsonl(destination / name, kept)
            )
            manifest["inputs"][name] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "removed_rows": removed["rows"],
                "removed_negatives": removed["negatives"],
            }
            manifest["files"][name] = result
            print(
                f"{name}: retained {result['records']}; "
                f"excluded {removed['rows']} rows and {removed['negatives']} negatives",
                flush=True,
            )
        return manifest

    if output_dir is None:
        return scan(None)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".clean-inputs-", dir=output_dir.parent) as temporary:
        staged = Path(temporary)
        manifest = scan(staged)
        if any(file["records"] == 0 for file in manifest["files"].values()):
            raise ValueError("refusing to publish an empty training input")
        write_manifest(staged / "manifest.json", manifest)
        staged.rename(output_dir)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in INPUTS:
        parser.add_argument(f"--{kind}", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument(
        "--check", action="store_true", help="fail on any match without writing files"
    )
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument(
        "--wands-eval-queries",
        type=Path,
        default=DATA_DIR / "prepared" / "wands_split" / "wands_eval" / "queries.jsonl",
    )
    args = parser.parse_args(argv)
    try:
        index = build_eval_index(args.sources_dir, require_complete=True)
        wands = args.sources_dir / "wands-en"
        held_queries = iter_jsonl(args.wands_eval_queries)
        index_wands_holdout(
            index,
            held_queries,
            iter_jsonl(wands / "qrels.jsonl"),
            iter_jsonl(wands / "documents.jsonl"),
        )
        result = sanitize({kind: getattr(args, kind) for kind in INPUTS}, index, args.output_dir)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return int(
        args.check
        and any(
            entry["removed_rows"] or entry["removed_negatives"]
            for entry in result["inputs"].values()
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
