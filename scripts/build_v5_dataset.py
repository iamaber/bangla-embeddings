#!/usr/bin/env python3
"""Build v5 training inputs: hillclimb-v4-clean plus English Amazon ESCI product search."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_distill_corpus import (  # noqa: E402
    _digest,
    finalize_prepared_dir,
    prune_source_licenses,
    verify_prepared,
)
from scripts.build_esci_graded import (  # noqa: E402
    WANDS_JACCARD,
    WandsQueryMatcher,
    load_esci_source,
    load_wands_exact,
    token_set,
    wands_query_tokens,
)
from scripts.build_v4_dataset import WANDS_SOURCES  # noqa: E402
from scripts.check_leakage import EvalDenyIndex, load_eval_index_with_wands  # noqa: E402
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    hash_key,
    iter_jsonl,
    manifest_ref,
    read_json,
    sha256_file,
)
from scripts.sanitize_training_inputs import INPUTS, clean_rows  # noqa: E402

DEFAULT_PARENT = DATA_DIR / "prepared" / "hillclimb-v4-clean"
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "hillclimb-v5-clean"
SOURCE = "esci-en"
MIN_QUERY_CHARS, MIN_DISTILL_QUERY_CHARS = 3, 10


def build_v5_dataset(
    parent: Path,
    output: Path,
    index: EvalDenyIndex,
    *,
    sources_dir: Path,
    wands_eval_queries: Path | None = None,
    seed: int = 42,
    max_pairs: int = 40_000,
    max_negatives: int = 4,
    max_distill_products: int = 30_000,
    max_distill_queries: int = 10_000,
    max_anchor_products: int = 1_500,
    max_anchor_queries: int = 1_500,
    root: Path = ROOT,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    parent_manifest = verify_prepared(parent, root)
    esci_dir = sources_dir / SOURCE
    esci_manifest = read_json(esci_dir / "manifest.json")
    allowed = parent_manifest["allowed_licenses"]
    if esci_manifest["license"] not in allowed:
        raise ValueError(f"{SOURCE}: license {esci_manifest['license']} not in {allowed}")

    wands = load_wands_exact(sources_dir)
    matcher = WandsQueryMatcher(wands_query_tokens(sources_dir, wands_eval_queries))
    verdicts: dict[str, str | None] = {}
    q_verdicts: dict[str, str | None] = {}

    def dirty(text: str, *, is_query: bool = False) -> str | None:
        if text not in verdicts:
            verdicts[text] = (
                "wands_exact"
                if _digest(text) in wands
                else ("eval_deny" if index.match(text) else None)
            )
        reason = verdicts[text]
        if reason is not None or not is_query or not matcher.count:
            return reason
        if text not in q_verdicts:
            q_verdicts[text] = "wands_query_jaccard" if matcher.matches(token_set(text)) else None
        return q_verdicts[text]

    queries, products, judged = load_esci_source(esci_dir, ("E", "I"))

    names = {k: INPUTS[k][0] for k in INPUTS}
    new_rows: dict[str, list[dict[str, Any]]] = {n: [] for n in names.values()}
    dropped: dict[str, Counter[str]] = {n: Counter() for n in names.values()}
    ranked = lambda ks, salt: sorted(ks, key=lambda k: hash_key(seed, f"{salt}:{k}"))  # noqa: E731

    c_name = names["contrastive"]
    seen_q = {_digest(r["query"]) for r in iter_jsonl(parent / c_name)}
    cands = ranked([q for q, j in judged.items() if j["E"] and q in queries], "esci:q")
    cands.sort(key=lambda q: not judged[q]["I"])
    for qid in cands:
        if len(new_rows[c_name]) >= max_pairs:
            break
        query = queries[qid]
        if len(query) < MIN_QUERY_CHARS or _digest(query) in seen_q:
            dropped[c_name]["duplicate_or_short"] += 1
            continue
        if reason := dirty(query, is_query=True):
            dropped[c_name][reason] += 1
            continue
        exact_ids = [p for p in ranked(judged[qid]["E"], f"esci:pos:{qid}") if p in products]
        if not exact_ids:
            continue
        pid = exact_ids[0]
        seen_pair = {_digest(products[p]) for p in exact_ids}
        negs = []
        for n in ranked(judged[qid]["I"], f"esci:neg:{qid}"):
            if n in products and (key := _digest(products[n])) not in seen_pair:
                seen_pair.add(key)
                negs.append(products[n])
                if len(negs) >= max_negatives:
                    break
        if reason := next((r for r in map(dirty, [products[pid], *negs]) if r), None):
            dropped[c_name][reason] += 1
            continue
        seen_q.add(_digest(query))
        new_rows[c_name].append(
            {
                "id": f"{SOURCE}:{qid}:{pid}",
                "query": query,
                "positive": products[pid],
                "negatives": negs,
                "lang": "en",
                "source": SOURCE,
            }
        )

    seen_by_file = {
        names[k]: {_digest(r["text"]) for r in iter_jsonl(parent / names[k])}
        for k in ("anchors", "distill")
    }
    for kind, pool, limit, prefix, salt, extra, min_c, is_q in (
        (
            "anchors",
            products,
            max_anchor_products,
            "anc-esci",
            "esci:anc:p",
            {"role": "passage"},
            1,
            False,
        ),
        (
            "anchors",
            queries,
            max_anchor_queries,
            "anc-esciq",
            "esci:anc:q",
            {"role": "query"},
            MIN_QUERY_CHARS,
            True,
        ),
        ("distill", products, max_distill_products, "esci-en-p", "esci:dst:p", {}, 1, False),
        (
            "distill",
            queries,
            max_distill_queries,
            "esci-en-q",
            "esci:dst:q",
            {},
            MIN_DISTILL_QUERY_CHARS,
            True,
        ),
    ):
        fname, seen, added = names[kind], seen_by_file[names[kind]], 0
        for key in ranked(list(pool), salt):
            if added >= limit:
                break
            text = pool[key]
            if len(text) < min_c or (dig := _digest(text)) in seen:
                dropped[fname]["duplicate_or_short"] += 1
                continue
            if reason := dirty(text, is_query=is_q):
                dropped[fname][reason] += 1
                continue
            seen.add(dig)
            new_rows[fname].append(
                {"id": f"{prefix}:{key}", "text": text, "source": SOURCE, **extra}
            )
            added += 1

    datasets: dict[str, list[dict[str, Any]]] = {}
    parent_eval_removed: dict[str, dict[str, int]] = {}
    parent_wands_removed: dict[str, dict[str, int]] = {}
    for kind, fname in names.items():
        keys = INPUTS[kind][1]
        eval_rem: Counter[str] = Counter()
        wands_rem: Counter[str] = Counter()
        kept_parent = []
        for row in clean_rows(parent / fname, kind, index, eval_rem):
            if row.get("source") in WANDS_SOURCES or any(
                _digest(row[key]) in wands for key in keys
            ):
                wands_rem["rows"] += 1
                continue
            if kind == "contrastive":
                negatives = row["negatives"]
                kept_idx = [i for i, text in enumerate(negatives) if _digest(text) not in wands]
                wands_rem["negatives"] += len(negatives) - len(kept_idx)
                row["negatives"] = [negatives[i] for i in kept_idx]
                for aligned in ("grades", "teacher_neg_scores"):
                    vals = row.get(aligned)
                    if isinstance(vals, list) and len(vals) == len(negatives):
                        row[aligned] = [vals[i] for i in kept_idx]
            kept_parent.append(row)
        datasets[kind] = [*kept_parent, *new_rows[fname]]
        parent_eval_removed[fname] = {"rows": eval_rem["rows"], "negatives": eval_rem["negatives"]}
        parent_wands_removed[fname] = {
            "rows": wands_rem["rows"],
            "negatives": wands_rem["negatives"],
        }

    def _fresh_dirty(text: str, is_q: bool) -> bool:
        return (
            _digest(text) in wands
            or index.match(text) is not None
            or (is_q and matcher.matches(token_set(text)))
        )

    leaked_new = sum(
        1
        for rows in new_rows.values()
        for r in rows
        for text, is_q in (
            (
                r.get("text"),
                r.get("role") == "query" or str(r.get("id", "")).startswith("esci-en-q:"),
            ),
            (r.get("query"), True),
            (r.get("positive"), False),
            *((neg, False) for neg in r.get("negatives", ())),
        )
        if text is not None and _fresh_dirty(text, is_q)
    )
    if leaked_new:
        raise ValueError(f"{leaked_new} WANDS/eval texts remain in new ESCI rows")

    def make_manifest(files_meta: dict[str, Any]) -> dict[str, Any]:
        all_licenses = {
            **parent_manifest["source_licenses"],
            SOURCE: {
                **manifest_ref(esci_dir / "manifest.json", root),
                "license_url": esci_manifest["license_url"],
            },
        }
        return {
            **{k: v for k, v in parent_manifest.items() if k != "excluded"},
            "eval_items": len(index.items),
            "held_out_miracl_articles": len(index.held_out_articles),
            "wands_eval_corpus_exclusion": {
                **parent_manifest.get("wands_eval_corpus_exclusion", {}),
                "wands_fully_held_out": True,
            },
            "parent": {
                "name": parent.name,
                "manifest_sha256": sha256_file(parent / "manifest.json"),
            },
            "files": files_meta,
            "parent_rows_removed_by_current_eval_index": parent_eval_removed,
            "parent_rows_removed_by_wands_exclusion": parent_wands_removed,
            "source_licenses": prune_source_licenses(files_meta, all_licenses),
            "esci_en": {
                "license": esci_manifest["license"],
                "license_evidence": esci_manifest["license_url"],
                "source_url": esci_manifest.get("source_url"),
                "source_sha256": {
                    Path(i["url"]).name: i["sha256"] for i in esci_manifest["inputs"]
                },
                "seed": seed,
                "wands_exact_drop_set": "wands-en documents.jsonl + queries.jsonl",
                "wands_exact_drop_set_size": len(wands),
                "wands_query_jaccard_threshold": WANDS_JACCARD,
                "wands_query_jaccard_set_size": matcher.count,
                "added_rows_by_file": {n: len(r) for n, r in new_rows.items()},
                "dropped_rows_by_file": {n: dict(sorted(c.items())) for n, c in dropped.items()},
            },
        }

    return finalize_prepared_dir(
        output, datasets, index, make_manifest, root=root, label="v5", prefix=".build-v5-"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument(
        "--wands-eval-queries",
        type=Path,
        default=DATA_DIR / "prepared" / "wands_split" / "wands_eval" / "queries.jsonl",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    index = load_eval_index_with_wands(args.sources_dir, args.wands_eval_queries)
    manifest = build_v5_dataset(
        args.parent,
        args.output,
        index,
        sources_dir=args.sources_dir,
        wands_eval_queries=args.wands_eval_queries,
        seed=args.seed,
    )
    print(json.dumps(manifest["files"], indent=2))
    print(f"Wrote {args.output} (eval_items={manifest['eval_items']}, 0 leakage verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
