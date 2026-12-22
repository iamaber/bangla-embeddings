#!/usr/bin/env python3
"""Build graded ESCI candidate lists for cross-encoder listwise KD."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.build_distill_corpus import _digest  # noqa: E402
from scripts.check_leakage import canonicalize, load_eval_index_with_wands  # noqa: E402
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    hash_key,
    iter_jsonl,
    read_json,
    sha256_file,
    write_jsonl,
    write_manifest,
)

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
    """True when tokens equal or have Jaccard >= 0.6 with any WANDS query token set."""
    return any(
        tokens == other or len(tokens & other) >= WANDS_JACCARD * len(tokens | other)
        for other in wands
    )


def load_wands_exact(sources_dir: Path) -> set[bytes]:
    wands_dir = sources_dir / "wands-en"
    return {
        _digest(str(row["text"]))
        for fn in ("documents.jsonl", "queries.jsonl")
        if (wands_dir / fn).is_file()
        for row in iter_jsonl(wands_dir / fn)
    }


def load_esci_source(
    esci_dir: Path, labels: tuple[str, ...] | None = None
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, list[str]]]]:
    queries = {str(r["id"]): str(r["text"]) for r in iter_jsonl(esci_dir / "queries.jsonl")}
    products = {str(r["id"]): str(r["text"]) for r in iter_jsonl(esci_dir / "documents.jsonl")}
    judged: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in iter_jsonl(esci_dir / "qrels.jsonl"):
        lbl = str(r["label"])
        if labels is None or lbl in labels:
            judged[str(r["query_id"])][lbl].append(str(r["document_id"]))
    return queries, products, judged


def wands_query_tokens(
    sources_dir: Path, wands_eval_queries: Path | None = None
) -> list[frozenset[str]]:
    """Unique non-empty canonical token sets of all WANDS queries."""
    paths = dict.fromkeys(
        p.resolve()
        for p in (sources_dir / "wands-en" / "queries.jsonl", wands_eval_queries)
        if p is not None and p.is_file()
    )
    return list(
        dict.fromkeys(
            toks for path in paths for r in iter_jsonl(path) if (toks := token_set(str(r["text"])))
        )
    )


class WandsQueryMatcher:
    """Inverted-index token Jaccard matcher against WANDS queries."""

    def __init__(self, token_sets: Iterable[frozenset[str]]) -> None:
        self.by_token: dict[str, list[frozenset[str]]] = defaultdict(list)
        self.count = 0
        for toks in token_sets:
            self.count += 1
            for tok in toks:
                self.by_token[tok].append(toks)

    def matches(self, tokens: frozenset[str]) -> bool:
        if not self.count or not tokens:
            return False
        candidates = {other for tok in tokens for other in self.by_token.get(tok, ())}
        return bool(candidates) and near_wands(tokens, candidates)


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
    def ranked(label: str) -> list[str]:
        return sorted(
            (pid for pid in judged.get(label, ()) if pid in products),
            key=lambda pid: hash_key(seed, f"esci-graded:{label}:{qid}:{pid}"),
        )

    exact = ranked("E")
    pid = next((p for p in exact if is_clean(products[p])), None)
    if pid is None:
        return None, "no_clean_positive"
    taken = {canonicalize(products[p]) for p in exact}
    negatives, grades = [], []
    for label in NEGATIVE_ORDER:
        for nid in ranked(label):
            if len(negatives) >= max_negatives:
                break
            text = products[nid]
            key = canonicalize(text)
            if key not in taken and is_clean(text):
                taken.add(key)
                negatives.append(text)
                grades.append(GRADES[label])
    if len(negatives) < MIN_NEGATIVES:
        return None, "too_few_negatives"
    return {
        "id": f"{SOURCE}:{qid}:{pid}",
        "query": query,
        "positive": products[pid],
        "negatives": negatives,
        "grades": grades,
        "lang": "en",
        "source": SOURCE,
    }, "ok"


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
    matcher = WandsQueryMatcher(wands_queries)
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
        "wands_query_jaccard", [q for q in qids if not matcher.matches(token_set(queries[q]))]
    )
    qids = keep("eval_deny_query", [q for q in qids if is_clean(queries[q])])
    qids.sort(key=lambda q: hash_key(seed, f"esci-graded:q:{q}"))

    qids = keep(
        "dedupe_query", list({canonicalize(queries[q]): q for q in reversed(qids)}.values())[::-1]
    )

    rows, row_drops, v5_overlap = [], Counter(), Counter()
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
    return (
        rows,
        counts,
        {
            "negatives_by_label": {names[g]: by_label[g] for g in sorted(by_label, reverse=True)},
            "negatives_per_row": dict(sorted(Counter(len(r["negatives"]) for r in rows).items())),
            "rows_with_S_or_C": sum(1 for r in rows if any(r["grades"])),
            "kept_v5_overlap": {
                "query": v5_overlap["query"],
                "positive_product_text": v5_overlap["positive"],
            },
        },
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument("--v5", type=Path, default=DEFAULT_V5)
    parser.add_argument("--wands-eval-queries", type=Path, default=DEFAULT_WANDS_EVAL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample", type=int, default=70_000)
    parser.add_argument("--max-negatives", type=int, default=7)
    args = parser.parse_args(argv)

    esci_dir = args.sources_dir / ESCI
    esci_manifest = read_json(esci_dir / "manifest.json")
    index = load_eval_index_with_wands(args.sources_dir, args.wands_eval_queries)
    wands_exact = load_wands_exact(args.sources_dir)
    wands_queries = wands_query_tokens(args.sources_dir, args.wands_eval_queries)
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

    queries, products, judged = load_esci_source(esci_dir)
    v5_rows = [r for r in iter_jsonl(args.v5) if r["source"] == ESCI]

    rows, counts, stats = build_rows(
        queries,
        judged,
        products,
        seed=args.seed,
        sample=args.sample,
        max_negatives=args.max_negatives,
        is_clean=is_clean,
        wands_queries=wands_queries,
        v5_queries={canonicalize(r["query"]) for r in v5_rows},
        v5_positives={canonicalize(r["positive"]) for r in v5_rows},
    )
    written = write_jsonl(args.output, rows)

    def path_ref(p: Path) -> dict[str, str]:
        return {"path": str(p), "sha256": sha256_file(p)}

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
            "source_manifest": path_ref(esci_dir / "manifest.json"),
            "v5_contrastive": path_ref(args.v5),
            "wands_eval_queries": path_ref(args.wands_eval_queries),
            "seed": args.seed,
            "sample": args.sample,
            "max_negatives": args.max_negatives,
            "counts": counts,
            "eval_deny_hits": dict(deny_hits.most_common()),
            **stats,
            "files": {args.output.name: written},
        },
    )
    log(f"wrote {written['records']} rows to {args.output}")


if __name__ == "__main__":
    main()
