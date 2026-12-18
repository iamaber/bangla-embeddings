#!/usr/bin/env python3
"""Build graded ESCI candidate lists for cross-encoder listwise KD.

Reads ``data/sources/esci-en`` (Apache-2.0, staged by ``fetch_esci_en.py``) and writes one
``contrastive_train.jsonl``-schema row per sampled query: ``positive`` is a seeded Exact (E)
product, ``negatives`` are up to 7 other judged products ordered Substitute, Complement,
Irrelevant (seeded within each label, other E products never used), and ``grades`` holds each
negative's ESCI grade (S=2, C=1, I=0) for later analysis. ``scripts.score_reranker`` then adds
teacher scores; it rewrites ``negatives``, so re-join grades by text after scoring.

Guards: eval deny index (``build_eval_index(require_complete=True)`` + the WANDS holdout) on
every text, canonical-exact match against all WANDS documents/queries (as in v5), and a
token-set Jaccard >= 0.6 guard against WANDS eval queries. Queries that v5 already trained on
whose candidate list is Irrelevant-only (the same E-vs-I signal v5 had) are dropped as
trivially easy; other v5 overlap is kept and counted.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_distill_corpus import _digest  # noqa: E402
from scripts.build_v4_dataset import _hash_key  # noqa: E402
from scripts.check_leakage import build_eval_index, canonicalize, index_wands_holdout  # noqa: E402
from scripts.common import DATA_DIR, DATA_SOURCES, sha256_file, write_jsonl, write_manifest  # noqa: E402
from scripts.generate_banglish_views import iter_jsonl  # noqa: E402

SOURCE = "esci-graded"
ESCI = "esci-en"
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "kd-r1" / "contrastive_esci_graded.jsonl"
DEFAULT_V5 = DATA_DIR / "prepared" / "hillclimb-v5-clean" / "contrastive_train.jsonl"
DEFAULT_WANDS_EVAL = DATA_DIR / "prepared" / "wands_split" / "wands_eval" / "queries.jsonl"
GRADES = {"E": 3, "S": 2, "C": 1, "I": 0}
NEGATIVE_ORDER = ("S", "C", "I")
MIN_QUERY_CHARS = 3
MIN_NEGATIVES = 2
WANDS_JACCARD = 0.6


def log(message: str) -> None:
    print(f"[build_esci_graded] {message}", flush=True)


def token_set(text: str) -> frozenset[str]:
    return frozenset(canonicalize(text).split())


def near_wands(tokens: frozenset[str], wands: Iterable[frozenset[str]]) -> bool:
    """True when ``tokens`` equals or has Jaccard >= 0.6 with any WANDS eval query token set."""
    return any(
        tokens == other or len(tokens & other) >= WANDS_JACCARD * len(tokens | other)
        for other in wands
    )


def build_graded_row(
    qid: str,
    query: str,
    judged: dict[str, list[str]],
    products: dict[str, str],
    *,
    seed: int,
    is_clean: Callable[[str], bool],
    max_negatives: int = 7,
) -> tuple[dict[str, Any] | None, str]:
    """Return ``(row, "ok")`` or ``(None, drop_reason)`` for one judged query.

    ``judged`` maps ESCI label -> product ids. The positive is the first clean E product in
    seeded order; negatives follow S, C, I order (seeded within label), skipping unclean texts and
    any text canonically equal to an E product of the query (or a negative already taken).
    """

    def ranked(label: str) -> list[str]:
        ids = [pid for pid in judged.get(label, ()) if pid in products]
        return sorted(ids, key=lambda pid: _hash_key(seed, f"esci-graded:{label}:{qid}:{pid}"))

    exact = ranked("E")
    pid = next((p for p in exact if is_clean(products[p])), None)
    if pid is None:
        return None, "no_clean_positive"
    taken = {canonicalize(products[p]) for p in exact}
    negatives: list[str] = []
    grades: list[int] = []
    for label in NEGATIVE_ORDER:
        for nid in ranked(label):
            if len(negatives) >= max_negatives:
                break
            text = products[nid]
            key = canonicalize(text)
            if key in taken or not is_clean(text):
                continue
            taken.add(key)
            negatives.append(text)
            grades.append(GRADES[label])
    if len(negatives) < MIN_NEGATIVES:
        return None, "too_few_negatives"
    row = {
        "id": f"{SOURCE}:{qid}:{pid}",
        "query": query,
        "positive": products[pid],
        "negatives": negatives,
        "grades": grades,
        "lang": "en",
        "source": SOURCE,
    }
    return row, "ok"


def build_rows(
    queries: dict[str, str],
    judged: dict[str, dict[str, list[str]]],
    products: dict[str, str],
    *,
    seed: int,
    sample: int,
    max_negatives: int,
    is_clean: Callable[[str], bool],
    wands_queries: list[frozenset[str]],
    v5_queries: set[str],
    v5_positives: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
    """Filter queries step by step, build graded rows in seeded order, cap at ``sample``."""
    counts: dict[str, int] = {"judged_queries": len(judged)}

    def keep(name: str, qids: list[str]) -> list[str]:
        counts[f"after_{name}"] = len(qids)
        log(f"after_{name}: {len(qids)}")
        return qids

    qids = keep(
        "eligible_1E_2nonE",
        [
            q
            for q, labels in judged.items()
            if q in queries
            and labels.get("E")
            and sum(len(labels.get(lab, ())) for lab in NEGATIVE_ORDER) >= MIN_NEGATIVES
        ],
    )
    qids = keep("min_query_chars", [q for q in qids if len(queries[q]) >= MIN_QUERY_CHARS])
    qids = keep(
        "wands_query_jaccard",
        [q for q in qids if not near_wands(token_set(queries[q]), wands_queries)],
    )
    qids = keep("eval_deny_query", [q for q in qids if is_clean(queries[q])])
    qids.sort(key=lambda q: _hash_key(seed, f"esci-graded:q:{q}"))
    seen: set[str] = set()
    unique: list[str] = []
    for q in qids:
        key = canonicalize(queries[q])
        if key not in seen:
            seen.add(key)
            unique.append(q)
    qids = keep("dedupe_query", unique)

    rows: list[dict[str, Any]] = []
    row_drops: Counter[str] = Counter()
    v5_overlap = Counter()
    for q in qids:
        if len(rows) >= sample:
            break
        row, reason = build_graded_row(
            q,
            queries[q],
            judged[q],
            products,
            seed=seed,
            is_clean=is_clean,
            max_negatives=max_negatives,
        )
        if row is None:
            row_drops[reason] += 1
            continue
        in_v5 = canonicalize(row["query"]) in v5_queries
        if in_v5 and not any(row["grades"]):
            row_drops["v5_overlap_irrelevant_only"] += 1
            continue
        v5_overlap["query"] += in_v5
        v5_overlap["positive"] += canonicalize(row["positive"]) in v5_positives
        rows.append(row)
    counts.update({f"dropped_{k}": v for k, v in sorted(row_drops.items())})
    counts["written"] = len(rows)
    log(f"written: {len(rows)} (row drops {dict(row_drops)})")

    by_label = Counter(g for row in rows for g in row["grades"])
    names = {grade: label for label, grade in GRADES.items()}
    stats = {
        "negatives_by_label": {names[g]: by_label[g] for g in sorted(by_label, reverse=True)},
        "negatives_per_row": dict(sorted(Counter(len(r["negatives"]) for r in rows).items())),
        "rows_with_S_or_C": sum(1 for r in rows if any(r["grades"])),
        "kept_v5_overlap": {
            "query": v5_overlap["query"],
            "positive_product_text": v5_overlap["positive"],
        },
    }
    return rows, counts, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument("--v5", type=Path, default=DEFAULT_V5, help="v5 contrastive_train.jsonl")
    parser.add_argument("--wands-eval-queries", type=Path, default=DEFAULT_WANDS_EVAL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample", type=int, default=70_000)
    parser.add_argument("--max-negatives", type=int, default=7)
    args = parser.parse_args(argv)

    esci_dir = args.sources_dir / ESCI
    esci_manifest = json.loads((esci_dir / "manifest.json").read_bytes())
    wands_dir = args.sources_dir / "wands-en"

    index = build_eval_index(args.sources_dir, require_complete=True)
    index_wands_holdout(
        index,
        iter_jsonl(args.wands_eval_queries),
        iter_jsonl(wands_dir / "qrels.jsonl"),
        iter_jsonl(wands_dir / "documents.jsonl"),
    )
    wands_exact = {
        _digest(str(row["text"]))
        for name in ("documents.jsonl", "queries.jsonl")
        for row in iter_jsonl(wands_dir / name)
    }
    wands_queries = [token_set(str(r["text"])) for r in iter_jsonl(args.wands_eval_queries)]
    deny_hits: Counter[str] = Counter()
    verdicts: dict[str, bool] = {}

    def is_clean(text: str) -> bool:
        if text not in verdicts:
            if _digest(text) in wands_exact:
                deny_hits["wands-en:exact_any"] += 1
                verdicts[text] = False
            elif (hit := index.match(text)) is not None:
                deny_hits[f"{hit['eval_source']}:{hit['eval_kind']}"] += 1
                verdicts[text] = False
            else:
                verdicts[text] = True
        return verdicts[text]

    queries = {str(r["id"]): str(r["text"]) for r in iter_jsonl(esci_dir / "queries.jsonl")}
    products = {str(r["id"]): str(r["text"]) for r in iter_jsonl(esci_dir / "documents.jsonl")}
    judged: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in iter_jsonl(esci_dir / "qrels.jsonl"):
        judged[str(r["query_id"])][str(r["label"])].append(str(r["document_id"]))
    v5_rows = [r for r in iter_jsonl(args.v5) if r["source"] == ESCI]
    v5_queries = {canonicalize(r["query"]) for r in v5_rows}
    v5_positives = {canonicalize(r["positive"]) for r in v5_rows}

    rows, counts, stats = build_rows(
        queries,
        judged,
        products,
        seed=args.seed,
        sample=args.sample,
        max_negatives=args.max_negatives,
        is_clean=is_clean,
        wands_queries=wands_queries,
        v5_queries=v5_queries,
        v5_positives=v5_positives,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = write_jsonl(args.output, rows)
    write_manifest(
        args.output.with_name(f"{args.output.stem}.manifest.json"),
        {
            "stage": "esci_graded_contrastive",
            "source": SOURCE,
            "upstream": esci_manifest["source_url"],
            "license": esci_manifest["license"],
            "license_url": esci_manifest["license_url"],
            "attribution": esci_manifest["attribution"],
            "inputs": esci_manifest["inputs"],
            "source_manifest": {
                "path": str(esci_dir / "manifest.json"),
                "sha256": sha256_file(esci_dir / "manifest.json"),
            },
            "v5_contrastive": {"path": str(args.v5), "sha256": sha256_file(args.v5)},
            "wands_eval_queries": {
                "path": str(args.wands_eval_queries),
                "sha256": sha256_file(args.wands_eval_queries),
            },
            "seed": args.seed,
            "sample": args.sample,
            "max_negatives": args.max_negatives,
            "filters": {
                "eligible": "query has >= 1 E and >= 2 S/C/I judged products",
                "min_query_chars": MIN_QUERY_CHARS,
                "wands_query_jaccard": (
                    f"canonical token set equal to or Jaccard >= {WANDS_JACCARD} with a WANDS "
                    "eval query"
                ),
                "eval_deny": (
                    "check_leakage.build_eval_index(require_complete=True) + "
                    "index_wands_holdout .match, plus canonical-exact WANDS documents/queries; "
                    "applied to query, positive and every negative (unclean negatives skipped)"
                ),
                "dedupe_query": "canonical query, first in seeded order",
                "negatives": "S, then C, then I (seeded within label); E products never used",
                "too_few_negatives": f"< {MIN_NEGATIVES} clean negatives after filtering",
                "v5_overlap_irrelevant_only": (
                    "query already in v5 esci-en rows and all negatives are I (trivially easy)"
                ),
            },
            "counts": counts,
            "eval_deny_hits": dict(deny_hits.most_common()),
            **stats,
            "note": "score_reranker rewrites negatives; re-join grades by negative text",
            "files": {args.output.name: written},
        },
    )
    log(f"wrote {written['records']} rows to {args.output}")


if __name__ == "__main__":
    main()
