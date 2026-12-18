#!/usr/bin/env python3
"""Stage SWIM-IR monolingual Bengali and build deny-filtered contrastive rows for KD scoring.

Stages the pinned ``bn`` split of ``nthakur/swim-ir-monolingual`` under
``data/sources/swim-ir-bn/`` and writes a seeded, eval-clean sample of (query, positive) rows in
the ``contrastive_train.jsonl`` schema (``negatives=[]``, ``source='swim-ir-bn'``, ``lang='bn'``)
for ``scripts.score_reranker`` to mine negatives and attach teacher scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.check_leakage import build_eval_index, canonicalize  # noqa: E402
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

REPO_ID = "nthakur/swim-ir-monolingual"
REVISION = "834c20f0ceef6a68e029fb4447d17d20bb0288c3"  # HF card: license cc-by-sa-4.0
BN_PATH = "bn/train-00000-of-00001.parquet"
CARD_URL = f"https://huggingface.co/datasets/{REPO_ID}/blob/{REVISION}/README.md"
LICENSE = "CC-BY-SA-4.0"
SOURCE = "swim-ir-bn"
STAGE_DIR = DATA_SOURCES / SOURCE
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "swim-bn-kd" / "contrastive_swim.jsonl"
DEFAULT_EXISTING = DATA_DIR / "prepared" / "hillclimb-v5-clean" / "contrastive_train.jsonl"
MIN_QUERY_WORDS = 3
EXPECTED_PARQUET_SHA256 = "81afabf1c5f9304419ce2e191c4d6c876d57255ab1a74a3e4fb16fcf8162c3f5"
WORD = re.compile(r"[\w\u0980-\u09ff]")
ID_PATTERN = re.compile(r"^(?:bengali_)+(\d+)#(\d+)$")


def log(message: str) -> None:
    print(f"[fetch_swim_ir_bn] {message}", flush=True)


def _rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def stage() -> tuple[list[dict[str, str]], dict[str, object]]:
    """Download the pinned Bengali parquet and stage it as pairs.jsonl with a manifest."""
    parquet = Path(hf_hub_download(REPO_ID, BN_PATH, repo_type="dataset", revision=REVISION))
    parquet_sha256 = sha256_file(parquet)
    if parquet_sha256 != EXPECTED_PARQUET_SHA256:
        raise ValueError(f"{BN_PATH}: sha256 {parquet_sha256} != pinned {EXPECTED_PARQUET_SHA256}")
    pairs: list[dict[str, str]] = []
    for raw in pq.read_table(parquet).to_pylist():
        match = ID_PATTERN.match(raw["_id"])
        if match is None or raw["code"] != "bn":
            raise ValueError(f"unexpected SWIM-IR row id/code: {raw['_id']!r} {raw['code']!r}")
        pairs.append(
            {
                "id": raw["_id"],
                "article_id": match.group(1),
                "title": normalized(raw["title"]),
                "query": normalized(raw["query"]),
                "text": normalized(raw["text"]),
            }
        )
    files = {"pairs.jsonl": write_jsonl(STAGE_DIR / "pairs.jsonl", pairs)}
    manifest: dict[str, object] = {
        "source": "SWIM-IR monolingual Bengali (bn config, train split)",
        "source_url": f"https://huggingface.co/datasets/{REPO_ID}",
        "card_url": CARD_URL,
        "license": LICENSE,
        "attribution": (
            "Thakur et al., Leveraging LLMs for Synthesizing Training Data Across Many Languages "
            "in Multilingual Dense Retrieval (SWIM-IR), NAACL 2024. Queries are PaLM-2 generated "
            "from Bengali Wikipedia passages."
        ),
        "use": "Synthetic Bengali query-passage pairs for cross-encoder distillation training.",
        "split": "train",
        "inputs": [
            {
                "url": f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{BN_PATH}",
                "revision": REVISION,
                "sha256": sha256_file(parquet),
            }
        ],
        "limitations": [
            "Synthetic LLM queries; about 45% are truncated mid-word or are copied statements.",
            "Ids are bengali_<wiki id>#<passage>, prefix sometimes doubled; wiki ids match MIRACL.",
        ],
        "files": files,
    }
    write_manifest(STAGE_DIR / "manifest.json", manifest)
    log(f"staged {len(pairs)} pairs under {STAGE_DIR}")
    return pairs, manifest


def build_rows(
    pairs: list[dict[str, str]],
    *,
    existing: Path,
    sources_dir: Path,
    seed: int,
    sample: int,
) -> tuple[list[dict[str, object]], dict[str, int], dict[str, int]]:
    """Filter, dedupe and sample SWIM-IR pairs; return rows, step counts and deny-hit sources."""
    index = build_eval_index(sources_dir, require_complete=True)
    if not index.held_out_articles:
        raise SystemExit("eval index has no held-out articles; refusing to build unaudited rows")
    with existing.open(encoding="utf-8") as handle:
        seen_queries = {canonicalize(json.loads(line)["query"]) for line in handle if line.strip()}

    counts: dict[str, int] = {"raw": len(pairs)}
    deny_sources: Counter[str] = Counter()

    def keep(name: str, survivors: list[dict[str, str]]) -> list[dict[str, str]]:
        counts[f"after_{name}"] = len(survivors)
        log(f"after_{name}: {len(survivors)}")
        return survivors

    def clean(text: str) -> bool:
        hit = index.match(text)
        if hit is not None:
            deny_sources[f"{hit['eval_source']}:{hit['eval_kind']}"] += 1
        return hit is None

    rows = keep("question_mark", [p for p in pairs if p["query"].endswith(("?", "？"))])
    rows = keep(
        "min_query_words",
        [
            p
            for p in rows
            if sum(map(bool, map(WORD.search, p["query"].split()))) >= MIN_QUERY_WORDS
        ],
    )
    rows = keep(
        "held_out_article", [p for p in rows if p["article_id"] not in index.held_out_articles]
    )
    rows = keep("eval_deny_query", [p for p in rows if clean(p["query"])])
    positive = {p["id"]: f"{p['title']} | {p['text']}" for p in rows}
    rows = keep(
        "eval_deny_positive",
        [p for p in rows if clean(positive[p["id"]]) and clean(p["text"])],
    )

    rows.sort(key=lambda p: _rank(seed, f"{p['id']}:{p['query']}"))
    rows = keep(
        "existing_train_query", [p for p in rows if canonicalize(p["query"]) not in seen_queries]
    )
    unique: list[dict[str, str]] = []
    query_keys: set[str] = set()
    passage_keys: set[str] = set()
    for p in rows:
        query_key, passage_key = canonicalize(p["query"]), canonicalize(positive[p["id"]])
        if query_key not in query_keys and passage_key not in passage_keys:
            query_keys.add(query_key)
            passage_keys.add(passage_key)
            unique.append(p)
    rows = keep("dedupe_query_and_passage", unique)
    rows = keep("seeded_sample", rows[:sample])

    out: list[dict[str, object]] = [
        {
            "id": f"{SOURCE}:{p['id']}",
            "query": p["query"],
            "positive": positive[p["id"]],
            "negatives": [],
            "lang": "bn",
            "source": SOURCE,
            "article_id": p["article_id"],
        }
        for p in rows
    ]
    return out, counts, dict(deny_sources.most_common())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--existing", type=Path, default=DEFAULT_EXISTING, help="dedupe queries")
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample", type=int, default=30_000)
    args = parser.parse_args(argv)

    pairs, source_manifest = stage()
    rows, counts, deny_sources = build_rows(
        pairs,
        existing=args.existing,
        sources_dir=args.sources_dir,
        seed=args.seed,
        sample=args.sample,
    )
    written = write_jsonl(args.output, rows)
    write_manifest(
        args.output.with_name(f"{args.output.stem}.manifest.json"),
        {
            "stage": "swim_ir_bn_contrastive",
            "source": SOURCE,
            "license": LICENSE,
            "card_url": CARD_URL,
            "revision": REVISION,
            "source_manifest": {
                "path": str(STAGE_DIR / "manifest.json"),
                "sha256": sha256_file(STAGE_DIR / "manifest.json"),
            },
            "inputs": source_manifest["inputs"],
            "existing_queries": {"path": str(args.existing), "sha256": sha256_file(args.existing)},
            "seed": args.seed,
            "sample": args.sample,
            "filters": {
                "question_mark": "query ends with '?' (drops truncated/statement queries)",
                "min_query_words": MIN_QUERY_WORDS,
                "held_out_article": "MIRACL-dev / Mr. TyDi-test judged article ids",
                "eval_deny": "check_leakage.build_eval_index(require_complete=True).match",
                "dedupe": "canonical query and canonical positive, first in seeded order",
            },
            "counts": counts,
            "eval_deny_hits": deny_sources,
            "files": {args.output.name: written},
        },
    )
    log(f"wrote {written['records']} rows to {args.output}")


if __name__ == "__main__":
    main()
