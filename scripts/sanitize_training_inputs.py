"""Remove held-out text from prepared distillation, anchor, and contrastive inputs."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.check_leakage import (  # noqa: E402
    EvalDenyIndex,
    load_eval_index_with_wands,
    load_wands_exact,
    text_digest,
)
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    iter_jsonl,
    sha256_file,
    write_jsonl,
    write_manifest,
)

INPUTS = {
    "distill": ("distill_corpus.jsonl", ("text",)),
    "parallel": ("parallel_distill.jsonl", ("source_text", "target_text")),
    "anchors": ("teacher_anchors.jsonl", ("text",)),
    "contrastive": ("contrastive_train.jsonl", ("query", "positive")),
}


CORPUS_ID_PREFIX = "miracl-bn-corpus:"


def _corpus_article_id(row_id: object) -> str | None:
    """Article ID embedded in a ``[...:]miracl-bn-corpus:<article>#<n>`` row ID, if any."""
    if not isinstance(row_id, str):
        return None
    return row_id.partition(CORPUS_ID_PREFIX)[2].partition("#")[0].strip() or None


def clean_rows(
    path: Path,
    kind: str,
    index: EvalDenyIndex,
    removed: Counter[str],
    *,
    wands_exact: set[bytes] | None = None,
) -> Iterator[dict[str, Any]]:
    _, keys = INPUTS[kind]

    def _blocked(text: str) -> bool:
        return (bool(wands_exact) and text_digest(text) in wands_exact) or (
            index.match(text) is not None
        )

    for row in iter_jsonl(path):
        article_id = row.get("article_id")
        if article_id is not None:
            if not isinstance(article_id, str) or not article_id.strip():
                raise ValueError(f"{path}: article_id must be a nonblank Wikipedia page ID")
            article_id = article_id.strip().partition("#")[0]
        else:
            article_id = _corpus_article_id(row.get("id"))
        if article_id in index.held_out_articles:
            removed["rows"] += 1
            continue
        if any(_blocked(row[key]) for key in keys):
            removed["rows"] += 1
            continue
        if kind == "contrastive":
            negatives = row["negatives"]
            kept_idx = [i for i, text in enumerate(negatives) if not _blocked(text)]
            removed["negatives"] += len(negatives) - len(kept_idx)
            row["negatives"] = [negatives[i] for i in kept_idx]
            for aligned in ("grades", "teacher_neg_scores"):
                vals = row.get(aligned)
                if isinstance(vals, list) and len(vals) == len(negatives):
                    row[aligned] = [vals[i] for i in kept_idx]
        yield row


def sanitize(
    inputs: dict[str, Path],
    index: EvalDenyIndex,
    output_dir: Path | None,
    *,
    wands_exact: set[bytes] | None = None,
) -> dict[str, Any]:
    def scan(destination: Path | None) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "eval_items": len(index.items),
            "wands_exact_items": len(wands_exact) if wands_exact else 0,
            "inputs": {},
            "files": {},
        }
        for kind, path in inputs.items():
            name, _ = INPUTS[kind]
            removed: Counter[str] = Counter()
            kept = clean_rows(path, kind, index, removed, wands_exact=wands_exact)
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
        staged.chmod(0o755)
        write_manifest(staged / "manifest.json", manifest)
        staged.rename(output_dir)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in INPUTS:
        parser.add_argument(f"--{kind}", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument("--check", action="store_true", help="fail on any match without writing")
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument(
        "--wands-eval-queries",
        type=Path,
        default=DATA_DIR / "prepared" / "wands_split" / "wands_eval" / "queries.jsonl",
    )
    args = parser.parse_args(argv)
    try:
        index = load_eval_index_with_wands(args.sources_dir, args.wands_eval_queries)
        wands_exact = load_wands_exact(args.sources_dir)
        result = sanitize(
            {kind: getattr(args, kind) for kind in INPUTS},
            index,
            args.output_dir,
            wands_exact=wands_exact,
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return int(
        args.check
        and any(e["removed_rows"] or e["removed_negatives"] for e in result["inputs"].values())
    )


if __name__ == "__main__":
    raise SystemExit(main())
