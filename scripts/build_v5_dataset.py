#!/usr/bin/env python3
"""Build v5 training inputs: hillclimb-v4-clean plus English Amazon ESCI product search.

Copies ``data/prepared/hillclimb-v4-clean`` (verified, never modified), re-filtering its rows
with the current eval deny index (``sanitize_training_inputs.clean_rows``; the index can gain
held-out articles after v4 was built), and appends rows from ``data/sources/esci-en``
(Apache-2.0, staged by ``fetch_esci_en.py``):
- ``contrastive_train.jsonl``: one pair per query, query -> an Exact (E) product, hard
  negatives from Irrelevant (I) products of the same query, seeded hash sampling that takes
  queries with I products first.
- ``teacher_anchors.jsonl``: English ESCI product passages and queries.
- ``distill_corpus.jsonl``: English ESCI product texts and queries.
``parallel_distill.jsonl`` gets no new rows. Every new row uses source label ``esci-en``.

Leakage: a new row is dropped when any of its texts (query, positive, negatives, text) hits
the eval deny index (incl. the WANDS holdout) or canonically equals a WANDS document or query,
or when an ESCI query has token-set Jaccard >= 0.6 with any WANDS query (matching
``build_esci_graded.near_wands``). Per-file added and dropped counts, the ESCI license and source
sha256 go into ``manifest.json`` next to v4's unchanged ``wands_eval_corpus_exclusion`` block,
with ``source_licenses`` pruned to only the source labels retained in the built files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_distill_corpus import _digest, verify_prepared  # noqa: E402
from scripts.build_esci_graded import WANDS_JACCARD, near_wands, token_set  # noqa: E402
from scripts.build_v4_dataset import _hash_key, _manifest_ref  # noqa: E402
from scripts.check_leakage import (  # noqa: E402
    EvalDenyIndex,
    build_eval_index,
    index_wands_holdout,
)
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    sha256_file,
    write_jsonl,
    write_manifest,
)
from scripts.generate_banglish_views import iter_jsonl  # noqa: E402
from scripts.sanitize_training_inputs import INPUTS, clean_rows, sanitize  # noqa: E402

DEFAULT_PARENT = DATA_DIR / "prepared" / "hillclimb-v4-clean"
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "hillclimb-v5-clean"
SOURCE = "esci-en"
MIN_QUERY_CHARS = 3
MIN_DISTILL_QUERY_CHARS = 10


def _wands_digests(sources_dir: Path) -> set[bytes]:
    """Canonical digests of every WANDS document and query (exact-drop set)."""
    wands = sources_dir / "wands-en"
    return {
        _digest(str(row["text"]))
        for name in ("documents.jsonl", "queries.jsonl")
        if (wands / name).is_file()
        for row in iter_jsonl(wands / name)
    }


def _wands_query_tokens(
    sources_dir: Path, wands_eval_queries: Path | None = None
) -> list[frozenset[str]]:
    """Unique non-empty canonical token sets of all WANDS queries."""
    paths: list[Path] = []
    all_queries = sources_dir / "wands-en" / "queries.jsonl"
    if all_queries.is_file():
        paths.append(all_queries)
    if wands_eval_queries is not None and wands_eval_queries.is_file():
        resolved = wands_eval_queries.resolve()
        if all(path.resolve() != resolved for path in paths):
            paths.append(wands_eval_queries)
    seen: set[frozenset[str]] = set()
    token_sets: list[frozenset[str]] = []
    for path in paths:
        for row in iter_jsonl(path):
            tokens = token_set(str(row["text"]))
            if tokens and tokens not in seen:
                seen.add(tokens)
                token_sets.append(tokens)
    return token_sets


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
    esci_manifest = json.loads((esci_dir / "manifest.json").read_bytes())
    allowed = parent_manifest["allowed_licenses"]
    if esci_manifest["license"] not in allowed:
        raise ValueError(f"{SOURCE}: license {esci_manifest['license']} not in {allowed}")

    wands = _wands_digests(sources_dir)
    wands_query_tokens = _wands_query_tokens(sources_dir, wands_eval_queries)
    wands_by_token: dict[str, list[frozenset[str]]] = defaultdict(list)
    for tokens in wands_query_tokens:
        for tok in tokens:
            wands_by_token[tok].append(tokens)
    verdicts: dict[str, str | None] = {}
    query_verdicts: dict[str, str | None] = {}

    def dirty(text: str, *, is_query: bool = False) -> str | None:
        """Return the drop reason for ``text`` (cached), or None when clean."""
        if text not in verdicts:
            if _digest(text) in wands:
                verdicts[text] = "wands_exact"
            elif index.match(text) is not None:
                verdicts[text] = "eval_deny"
            else:
                verdicts[text] = None
        reason = verdicts[text]
        if reason is not None or not is_query or not wands_query_tokens:
            return reason
        if text not in query_verdicts:
            tokens = token_set(text)
            candidates = {other for tok in tokens for other in wands_by_token.get(tok, ())}
            query_verdicts[text] = (
                "wands_query_jaccard" if candidates and near_wands(tokens, candidates) else None
            )
        return query_verdicts[text]

    queries = {str(r["id"]): str(r["text"]) for r in iter_jsonl(esci_dir / "queries.jsonl")}
    products = {str(r["id"]): str(r["text"]) for r in iter_jsonl(esci_dir / "documents.jsonl")}
    judged: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"E": [], "I": []})
    for r in iter_jsonl(esci_dir / "qrels.jsonl"):
        if r["label"] in ("E", "I"):
            judged[str(r["query_id"])][r["label"]].append(str(r["document_id"]))

    names = {kind: INPUTS[kind][0] for kind in INPUTS}
    new_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in names.values()}
    dropped: dict[str, Counter[str]] = {name: Counter() for name in names.values()}

    def ranked(keys: list[str], salt: str) -> list[str]:
        return sorted(keys, key=lambda k: _hash_key(seed, f"{salt}:{k}"))

    # (a) contrastive: one pair per query, E positive, I hard negatives
    name = names["contrastive"]
    seen_queries = {_digest(r["query"]) for r in iter_jsonl(parent / name)}
    # Queries with Irrelevant products come first so most pairs carry labeled hard negatives.
    candidates = ranked([q for q, j in judged.items() if j["E"] and q in queries], "esci:q")
    candidates.sort(key=lambda q: not judged[q]["I"])
    for qid in candidates:
        if len(new_rows[name]) >= max_pairs:
            break
        query = queries[qid]
        if len(query) < MIN_QUERY_CHARS or _digest(query) in seen_queries:
            dropped[name]["duplicate_or_short"] += 1
            continue
        query_reason = dirty(query, is_query=True)
        if query_reason:
            dropped[name][query_reason] += 1
            continue
        pid = ranked(judged[qid]["E"], f"esci:pos:{qid}")[0]
        seen_texts = {_digest(products[p]) for p in judged[qid]["E"]}
        negatives: list[str] = []
        for n in ranked(judged[qid]["I"], f"esci:neg:{qid}"):
            text = products[n]
            key = _digest(text)
            if key in seen_texts:
                continue
            seen_texts.add(key)
            negatives.append(text)
            if len(negatives) >= max_negatives:
                break
        reason = next((r for r in map(dirty, [products[pid], *negatives]) if r is not None), None)
        if reason:
            dropped[name][reason] += 1
            continue
        seen_queries.add(_digest(query))
        new_rows[name].append(
            {
                "id": f"{SOURCE}:{qid}:{pid}",
                "query": query,
                "positive": products[pid],
                "negatives": negatives,
                "lang": "en",
                "source": SOURCE,
            }
        )

    # (b) anchors and (c) distill: seeded product passages + queries, deduped per file
    def add_texts(
        kind: str,
        pool: dict[str, str],
        limit: int,
        id_prefix: str,
        salt: str,
        extra: dict[str, str],
        min_chars: int,
        *,
        is_query: bool = False,
    ) -> None:
        file_name = names[kind]
        seen = seen_texts[file_name]
        added = 0
        for key in ranked(list(pool), salt):
            if added >= limit:
                break
            text = pool[key]
            dig = _digest(text)
            if len(text) < min_chars or dig in seen:
                dropped[file_name]["duplicate_or_short"] += 1
                continue
            reason = dirty(text, is_query=is_query)
            if reason:
                dropped[file_name][reason] += 1
                continue
            seen.add(dig)
            new_rows[file_name].append(
                {"id": f"{id_prefix}:{key}", "text": text, "source": SOURCE, **extra}
            )
            added += 1

    seen_texts = {
        names[kind]: {_digest(r["text"]) for r in iter_jsonl(parent / names[kind])}
        for kind in ("anchors", "distill")
    }
    add_texts(
        "anchors", products, max_anchor_products, "anc-esci", "esci:anc:p", {"role": "passage"}, 1
    )
    add_texts(
        "anchors",
        queries,
        max_anchor_queries,
        "anc-esciq",
        "esci:anc:q",
        {"role": "query"},
        MIN_QUERY_CHARS,
        is_query=True,
    )
    add_texts("distill", products, max_distill_products, "esci-en-p", "esci:dst:p", {}, 1)
    add_texts(
        "distill",
        queries,
        max_distill_queries,
        "esci-en-q",
        "esci:dst:q",
        {},
        MIN_DISTILL_QUERY_CHARS,
        is_query=True,
    )

    # Re-filter parent rows with the current eval index (it can outgrow the one v4 was built
    # with), append the ESCI rows, write atomically, then verify 0 leaks / 0 WANDS matches.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-v5-", dir=output.parent) as temporary:
        staged = Path(temporary)
        files_meta: dict[str, Any] = {}
        parent_removed: dict[str, dict[str, int]] = {}
        for kind, file_name in names.items():
            removed: Counter[str] = Counter()
            rows = [*clean_rows(parent / file_name, kind, index, removed), *new_rows[file_name]]
            parent_removed[file_name] = {"rows": removed["rows"], "negatives": removed["negatives"]}
            meta = write_jsonl(staged / file_name, rows)
            sources = Counter(r["source"] for r in rows)
            files_meta[file_name] = {**meta, "retained_sources": dict(sorted(sources.items()))}

        texts_left = sum(
            1
            for rows in new_rows.values()
            for row in rows
            for text, is_query in (
                (
                    row.get("text"),
                    row.get("role") == "query" or str(row.get("id", "")).startswith("esci-en-q:"),
                ),
                (row.get("query"), True),
                (row.get("positive"), False),
                *((neg, False) for neg in row.get("negatives", ())),
            )
            if text is not None and dirty(text, is_query=is_query) is not None
        )
        if texts_left:
            raise ValueError(f"{texts_left} WANDS/eval texts remain in new ESCI rows")
        audit = sanitize({kind: staged / names[kind] for kind in INPUTS}, index, None)
        leaked = {
            n: info
            for n, info in audit["inputs"].items()
            if info["removed_rows"] or info["removed_negatives"]
        }
        if leaked:
            raise ValueError(f"staged v5 dataset failed zero-leakage check: {leaked}")

        esci_ref = _manifest_ref(esci_dir / "manifest.json", root)
        source_sha256 = {Path(item["url"]).name: item["sha256"] for item in esci_manifest["inputs"]}
        retained_sources = {
            label
            for meta in files_meta.values()
            for label, count in meta["retained_sources"].items()
            if count > 0
        }
        all_source_licenses = {
            **parent_manifest["source_licenses"],
            SOURCE: {**esci_ref, "license_url": esci_manifest["license_url"]},
        }
        source_licenses = {
            label: info
            for label, info in sorted(all_source_licenses.items())
            if label in retained_sources
        }
        manifest: dict[str, Any] = {
            **parent_manifest,
            "eval_items": len(index.items),
            "held_out_miracl_articles": len(index.held_out_articles),
            "parent": {
                "name": parent.name,
                "manifest_sha256": sha256_file(parent / "manifest.json"),
            },
            "files": files_meta,
            "parent_rows_removed_by_current_eval_index": parent_removed,
            "source_licenses": source_licenses,
            "esci_en": {
                "license": esci_manifest["license"],
                "license_evidence": esci_manifest["license_url"],
                "source_url": esci_manifest.get("source_url"),
                "source_sha256": source_sha256,
                "seed": seed,
                "wands_exact_drop_set": "wands-en documents.jsonl + queries.jsonl",
                "wands_exact_drop_set_size": len(wands),
                "wands_query_jaccard_threshold": WANDS_JACCARD,
                "wands_query_jaccard_set_size": len(wands_query_tokens),
                "added_rows_by_file": {n: len(r) for n, r in new_rows.items()},
                "dropped_rows_by_file": {n: dict(sorted(c.items())) for n, c in dropped.items()},
            },
        }
        staged.chmod(0o755)
        write_manifest(staged / "manifest.json", manifest)
        verify_prepared(staged, root)
        staged.rename(output)
    return manifest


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

    index = build_eval_index(args.sources_dir, require_complete=True)
    wands = args.sources_dir / "wands-en"
    index_wands_holdout(
        index,
        iter_jsonl(args.wands_eval_queries),
        iter_jsonl(wands / "qrels.jsonl"),
        iter_jsonl(wands / "documents.jsonl"),
    )
    manifest = build_v5_dataset(
        args.parent,
        args.output,
        index,
        sources_dir=args.sources_dir,
        wands_eval_queries=args.wands_eval_queries,
        seed=args.seed,
    )
    print(json.dumps(manifest["files"], indent=2))
    print("ESCI:", json.dumps(manifest["esci_en"], indent=2))
    print(f"Wrote {args.output} (eval_items={manifest['eval_items']}, 0 leakage verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
