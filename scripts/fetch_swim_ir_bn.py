#!/usr/bin/env python3
"""Stage SWIM-IR monolingual Bengali and build deny-filtered contrastive rows for KD scoring."""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.check_leakage import build_eval_index, canonicalize  # noqa: E402
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    format_doc_text,
    hash_key,
    hf_input_entry,
    iter_jsonl,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

REPO_ID = "nthakur/swim-ir-monolingual"
REVISION = "834c20f0ceef6a68e029fb4447d17d20bb0288c3"
BN_PATH = "bn/train-00000-of-00001.parquet"
CARD_URL = f"https://huggingface.co/datasets/{REPO_ID}/blob/{REVISION}/README.md"
LICENSE = "CC-BY-SA-4.0"
SOURCE = "swim-ir-bn"
STAGE_DIR = DATA_SOURCES / SOURCE
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "kd-r1" / "contrastive_swim.jsonl"
DEFAULT_EXISTING = DATA_DIR / "prepared" / "hillclimb-v5-clean" / "contrastive_train.jsonl"
MIN_QUERY_WORDS = 3
EXPECTED_PARQUET_SHA256 = "81afabf1c5f9304419ce2e191c4d6c876d57255ab1a74a3e4fb16fcf8162c3f5"
WORD = re.compile(r"[\w\u0980-\u09ff]")
ID_PATTERN = re.compile(r"^(?:bengali_)+(\d+)#(\d+)$")


def log(message: str) -> None:
    print(f"[fetch_swim_ir_bn] {message}", flush=True)


def stage(sources_dir: Path = DATA_SOURCES) -> tuple[list[dict[str, str]], dict[str, object]]:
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
    stage_dir = sources_dir / SOURCE
    manifest: dict[str, object] = {
        "source": "SWIM-IR monolingual Bengali (bn config, train split)",
        "source_url": f"https://huggingface.co/datasets/{REPO_ID}",
        "card_url": CARD_URL,
        "license": LICENSE,
        "attribution": "Thakur et al., SWIM-IR, NAACL 2024 (PaLM-2 synthetic queries).",
        "use": "Synthetic Bengali query-passage pairs for cross-encoder distillation training.",
        "split": "train",
        "inputs": [hf_input_entry(REPO_ID, REVISION, BN_PATH, parquet_sha256)],
        "files": {"pairs.jsonl": write_jsonl(stage_dir / "pairs.jsonl", pairs)},
    }
    write_manifest(stage_dir / "manifest.json", manifest)
    log(f"staged {len(pairs)} pairs under {stage_dir}")
    return pairs, manifest


def build_rows(
    pairs: list[dict[str, str]], *, existing: Path, sources_dir: Path, seed: int, sample: int
) -> tuple[list[dict[str, object]], dict[str, int], dict[str, int]]:
    index = build_eval_index(sources_dir, require_complete=True)
    if not index.held_out_articles:
        raise SystemExit("eval index has no held-out articles; refusing to build unaudited rows")
    seen_queries = {canonicalize(r["query"]) for r in iter_jsonl(existing)}
    counts, deny_sources = {"raw": len(pairs)}, Counter()

    def keep(name: str, survivors: list[dict[str, str]]) -> list[dict[str, str]]:
        counts[f"after_{name}"] = len(survivors)
        log(f"after_{name}: {len(survivors)}")
        return survivors

    def clean(text: str) -> bool:
        if (hit := index.match(text)) is None:
            return True
        deny_sources[f"{hit['eval_source']}:{hit['eval_kind']}"] += 1
        return False

    rows = keep("question_mark", [p for p in pairs if p["query"].endswith(("?", "？"))])
    rows = keep(
        "min_query_words",
        [
            p
            for p in rows
            if sum(bool(WORD.search(w)) for w in p["query"].split()) >= MIN_QUERY_WORDS
        ],
    )
    rows = keep(
        "held_out_article", [p for p in rows if p["article_id"] not in index.held_out_articles]
    )
    rows = keep("eval_deny_query", [p for p in rows if clean(p["query"])])
    positive = {p["id"]: format_doc_text(p["title"], p["text"]) for p in rows}
    rows = keep(
        "eval_deny_positive", [p for p in rows if clean(positive[p["id"]]) and clean(p["text"])]
    )
    rows.sort(key=lambda p: hash_key(seed, f"{p['id']}:{p['query']}"))
    rows = keep(
        "existing_train_query", [p for p in rows if canonicalize(p["query"]) not in seen_queries]
    )

    unique, q_keys, p_keys = [], set(), set()
    for p in rows:
        qk, pk = canonicalize(p["query"]), canonicalize(positive[p["id"]])
        if qk not in q_keys and pk not in p_keys:
            q_keys.add(qk)
            p_keys.add(pk)
            unique.append(p)
    rows = keep("seeded_sample", keep("dedupe_query_and_passage", unique)[:sample])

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--existing", type=Path, default=DEFAULT_EXISTING)
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample", type=int, default=30_000)
    args = parser.parse_args(argv)

    pairs, source_manifest = stage(args.sources_dir)
    stage_manifest = args.sources_dir / SOURCE / "manifest.json"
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
                "path": str(stage_manifest),
                "sha256": sha256_file(stage_manifest),
            },
            "inputs": source_manifest["inputs"],
            "existing_queries": {"path": str(args.existing), "sha256": sha256_file(args.existing)},
            "seed": args.seed,
            "sample": args.sample,
            "counts": counts,
            "eval_deny_hits": deny_sources,
            "files": {args.output.name: written},
        },
    )
    log(f"wrote {written['records']} rows to {args.output}")


if __name__ == "__main__":
    main()
