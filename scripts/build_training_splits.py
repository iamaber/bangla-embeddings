#!/usr/bin/env python3
"""Build deterministic WANDS folds and leakage-filtered training JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.check_leakage import (  # noqa: E402
    MIN_CONTAINMENT,
    MIN_SHARED_SHINGLES,
    SHINGLE_WORDS,
    EvalDenyIndex,
    build_eval_index,
    canonicalize,
)
from scripts.common import DATA_DIR, DATA_SOURCES, sha256_file, write_jsonl, write_manifest  # noqa: E402
from scripts.generate_banglish_views import STYLES, generate_training_views, iter_jsonl, romanize  # noqa: E402

REQUIRED = (
    "wands-en",
    "miracl-bn-train",
    "openslr53-bn",
    "ecomreviews-bd",
    "wikipedia-bn",
    "tatoeba-bn-en",
)
OPTIONAL = (
    "dakshina-bn-dev",
    "banglatlit-bn-train",
    "banglatlit-pt",
    "bnsentmix-bn",
    "tbolid-bn",
)
EVAL_SOURCES = ("miracl-bn-dev", "mrtydi-bn-test", "dakshina-bn-test", "belebele-bn")


def _source(root: Path, name: str) -> Path:
    nested, direct = root / "banglatok-reuse" / name, root / name
    return nested if nested.is_dir() or not direct.is_dir() else direct


def _load(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = list(iter_jsonl(path))
    mapped: dict[str, dict[str, Any]] = {}
    for row in rows:
        rid = str(row.get("id", "")).strip()
        if not rid or rid in mapped:
            raise ValueError(f"{path}: missing or duplicate id {rid!r}")
        mapped[rid] = row
    return rows, mapped


def _text(row: dict[str, Any], key: str, path: Path) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: row {row.get('id')!r} has no nonblank {key}")
    return value


def _hash_order(values: Iterable[str]) -> list[str]:
    return sorted(values, key=lambda value: (hashlib.sha256(value.encode()).digest(), value))


def _match(index: EvalDenyIndex, text: str) -> str | None:
    result = index.match(text)
    return result["match_type"] if result else None


def _safe_path(base: Path, relative: str, root: Path) -> Path:
    path = (base / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Source path escapes data/sources: {relative}")
    return path / "documents.jsonl" if path.is_dir() else path


def _manifest(path: Path) -> dict[str, Any]:
    manifest = path / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing staged manifest: {manifest}")
    return json.loads(manifest.read_text(encoding="utf-8"))


def build_training_splits(
    sources_dir: Path = DATA_SOURCES,
    output_dir: Path = DATA_DIR / "prepared",
    wands_max_pos_per_query: int = 8,
) -> dict[str, Any]:
    if wands_max_pos_per_query < 1:
        raise ValueError("wands_max_pos_per_query must be positive")
    sources_dir, output_dir = sources_dir.resolve(), output_dir.resolve()
    if output_dir == sources_dir or output_dir.is_relative_to(sources_dir):
        raise ValueError("output_dir must be outside sources_dir")
    paths = {name: _source(sources_dir, name) for name in REQUIRED}
    missing = [name for name, path in paths.items() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing required staged sources: {', '.join(missing)}")
    paths.update(
        {
            name: _source(sources_dir, name)
            for name in OPTIONAL
            if _source(sources_dir, name).is_dir()
        }
    )
    manifests = {name: _manifest(path) for name, path in paths.items()}

    wdir = paths["wands-en"]
    wqueries, wmap = _load(wdir / "queries.jsonl")
    wdocs, docmap = _load(wdir / "documents.jsonl")
    wrels = list(iter_jsonl(wdir / "qrels.jsonl"))
    wids = set(wmap)
    pairs_seen: set[tuple[str, str]] = set()
    for rel in wrels:
        key = (str(rel.get("query_id", "")), str(rel.get("document_id", "")))
        if (
            key[0] not in wids
            or key[1] not in docmap
            or type(rel.get("grade")) is not int
            or key in pairs_seen
        ):
            raise ValueError(f"wands-en: invalid, duplicate, or dangling qrel {key}")
        pairs_seen.add(key)
    eval_ids = set(_hash_order(wids)[: len(wids) // 5])
    train_ids = wids - eval_ids
    wmap_text = {qid: _text(row, "text", wdir / "queries.jsonl") for qid, row in wmap.items()}
    for row in wdocs:
        _text(row, "text", wdir / "documents.jsonl")

    index = build_eval_index(sources_dir=sources_dir)
    if not index.items:
        raise ValueError("Eval deny index is empty; stage evaluation datasets first")
    # build_eval_index does not cover BanglaTLit; index its held-out pairs when staged.
    banglatlit_test = sources_dir / "banglatlit-bn-test" / "pairs.jsonl"
    if banglatlit_test.is_file():
        for row in iter_jsonl(banglatlit_test):
            rid = str(row["id"])
            index.add("banglatlit-bn-test", "pair_bn", rid, _text(row, "bn", banglatlit_test))
            index.add(
                "banglatlit-bn-test",
                "pair_banglish",
                rid,
                _text(row, "banglish", banglatlit_test),
            )
    deny_ids = {
        item.record_id
        for item in index.items
        if item.kind in {"query", "query_latn", "pair_bn", "pair_banglish"}
    }
    for qid in eval_ids:
        index.add("wands-en", "query", qid, wmap_text[qid])
        deny_ids.add(qid)

    dev_pages: set[str] = set()
    dev = sources_dir / "miracl-bn-dev"
    if dev.is_dir():
        dev_pages = {
            str(row["document_id"]).split("#", 1)[0] for row in iter_jsonl(dev / "qrels.jsonl")
        }
    for name in EVAL_SOURCES:
        queryfile = sources_dir / name / "queries.jsonl"
        if queryfile.is_file():
            for row in iter_jsonl(queryfile):
                for style in STYLES:
                    romanized = romanize(str(row["text"]), style, 0)
                    if romanized:
                        index.add(name, "query_synthetic", f"{row['id']}:{style}", romanized)

    temp_parent = output_dir.parent
    temp_parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".prepared-", dir=temp_parent))
    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    dist_stats: dict[str, Counter[str]] = {}
    grouped_sources = {
        "wikipedia-bn": paths["wikipedia-bn"] / "documents.jsonl",
        "ecomreviews-bd": paths["ecomreviews-bd"] / "reviews.jsonl",
    }
    for name in ("banglatlit-pt", "bnsentmix-bn", "tbolid-bn"):
        if name in paths:
            grouped_sources[name] = paths[name] / "documents.jsonl"
    group_of: dict[str, dict[str, str]] = {}
    leaked_groups: dict[str, dict[str, str]] = {}
    direct_leaks: dict[str, dict[str, str]] = {}
    reserved_groups: dict[str, set[str]] = {}
    try:
        for split, ids in (("wands_train", train_ids), ("wands_eval", eval_ids)):
            rows = [row for row in wqueries if row["id"] in ids]
            rels = [row for row in wrels if row["query_id"] in ids]
            files[f"wands_split/{split}/queries.jsonl"] = write_jsonl(
                staged / "wands_split" / split / "queries.jsonl", rows
            )
            files[f"wands_split/{split}/qrels.jsonl"] = write_jsonl(
                staged / "wands_split" / split / "qrels.jsonl", rels
            )

        for name, path in grouped_sources.items():
            group_map: dict[str, str] = {}
            bad: dict[str, str] = {}
            direct: dict[str, str] = {}
            for row in iter_jsonl(path):
                rid = str(row.get("id", ""))
                if not rid or rid in group_map:
                    raise ValueError(f"{path}: missing or duplicate id {rid!r}")
                text = _text(row, "text", path)
                group = str(
                    (row.get("product_group") if name == "ecomreviews-bd" else row.get("group"))
                    or rid
                )
                group_map[rid] = group
                reason = _match(index, text)
                if reason:
                    direct[rid] = reason
                if (
                    name == "wikipedia-bn"
                    and group.startswith("wiki-bn:")
                    and group.split(":", 1)[1] in dev_pages
                ):
                    reason = reason or "article"
                if reason and group not in bad:
                    bad[group] = reason
            group_of[name], leaked_groups[name], direct_leaks[name] = group_map, bad, direct
            if name == "ecomreviews-bd":
                unique_groups = set(group_map.values())
                reserved_groups[name] = set(_hash_order(unique_groups)[: len(unique_groups) // 5])
            else:
                reserved_groups[name] = set()

        distill: list[dict[str, str]] = []
        for name, path in grouped_sources.items():
            stats = Counter(
                input_rows=0,
                dropped_exact=0,
                dropped_shingle=0,
                dropped_group_leakage=0,
                dropped_group_reserve=0,
                dropped_leakage=0,
                retained_rows=0,
                output_rows=0,
            )
            dist_stats[name] = stats
            for row in iter_jsonl(path):
                stats["input_rows"] += 1
                rid = str(row["id"])
                group = group_of[name][rid]
                reason = leaked_groups[name].get(group)
                direct_reason = direct_leaks[name].get(rid)
                if reason and direct_reason == "exact":
                    stats["dropped_exact"] += 1
                elif reason and direct_reason == "shingle":
                    stats["dropped_shingle"] += 1
                elif reason:
                    stats["dropped_group_leakage"] += 1
                elif group in reserved_groups[name]:
                    stats["dropped_group_reserve"] += 1
                else:
                    stats["retained_rows"] += 1
                    distill.append({"id": f"{name}:{rid}", "text": row["text"], "source": name})
            stats["dropped_leakage"] = (
                stats["dropped_exact"] + stats["dropped_shingle"] + stats["dropped_group_leakage"]
            )
            stats["output_rows"] = sum(row["source"] == name for row in distill)

        ungrouped = [("openslr53-bn", paths["openslr53-bn"] / "transcripts.jsonl", "text")]
        for name in ("banglatlit-pt", "bnsentmix-bn", "tbolid-bn"):
            if name in paths and name not in grouped_sources:
                ungrouped.append((name, paths[name] / "documents.jsonl", "text"))
        for name, path, key in ungrouped:
            stats = Counter(
                input_rows=0,
                dropped_exact=0,
                dropped_shingle=0,
                dropped_group_leakage=0,
                dropped_group_reserve=0,
                dropped_leakage=0,
                retained_rows=0,
                output_rows=0,
            )
            dist_stats[name] = stats
            for row in iter_jsonl(path):
                stats["input_rows"] += 1
                text = _text(row, key, path)
                reason = _match(index, text)
                if reason:
                    stats[f"dropped_{reason}"] += 1
                else:
                    stats["retained_rows"] += 1
                    distill.append({"id": f"{name}:{row['id']}", "text": text, "source": name})
            stats["dropped_leakage"] = stats["dropped_exact"] + stats["dropped_shingle"]
            stats["output_rows"] = sum(row["source"] == name for row in distill)

        tatoeba_path = paths["tatoeba-bn-en"] / "pairs.jsonl"
        tatoeba_pairs = []
        tstats = Counter(
            input_rows=0,
            dropped_exact=0,
            dropped_shingle=0,
            dropped_group_leakage=0,
            dropped_group_reserve=0,
            dropped_leakage=0,
            retained_rows=0,
            output_rows=0,
        )
        for row in iter_jsonl(tatoeba_path):
            tstats["input_rows"] += 1
            bn, en = _text(row, "bn", tatoeba_path), _text(row, "en", tatoeba_path)
            reasons = (_match(index, bn), _match(index, en))
            reason = "exact" if "exact" in reasons else "shingle" if "shingle" in reasons else None
            if reason:
                tstats[f"dropped_{reason}"] += 1
            else:
                tatoeba_pairs.append(row)
                tstats["retained_rows"] += 1
                distill.extend(
                    (
                        {
                            "id": f"tatoeba-bn-en:{row['id']}:bn",
                            "text": bn,
                            "source": "tatoeba-bn-en",
                        },
                        {
                            "id": f"tatoeba-bn-en:{row['id']}:en",
                            "text": en,
                            "source": "tatoeba-bn-en",
                        },
                    )
                )
        tstats["dropped_leakage"] = tstats["dropped_exact"] + tstats["dropped_shingle"]
        tstats["output_rows"] = 2 * len(tatoeba_pairs)
        dist_stats["tatoeba-bn-en"] = tstats
        files["distill_corpus.jsonl"] = write_jsonl(staged / "distill_corpus.jsonl", distill)

        contrast: list[dict[str, Any]] = []
        contrast_stats: dict[str, Counter[str]] = {}
        # Bengali is always the target side of a parallel distillation pair.
        parallel: list[dict[str, str]] = []

        def append_record(
            source: str,
            qid: str,
            query: str,
            lang: str,
            positive: str,
            negatives: list[str],
            view: str,
        ) -> None:
            contrast.append(
                {
                    "id": f"{source}:{qid}:{view}",
                    "query": query,
                    "positive": positive,
                    "negatives": negatives,
                    "lang": lang,
                    "source": source,
                }
            )

        miracl = paths["miracl-bn-train"]
        mmanifest = manifests["miracl-bn-train"]
        corpus = _safe_path(miracl, str(mmanifest.get("corpus_source", ".")), sources_dir)
        if not corpus.is_file():
            raise FileNotFoundError(corpus)
        mq, mqmap = _load(miracl / "queries.jsonl")
        mrels = list(iter_jsonl(miracl / "qrels.jsonl"))
        m_by_q: dict[str, list[tuple[str, int]]] = defaultdict(list)
        needed: set[str] = set()
        seen_judgments: set[tuple[str, str]] = set()
        for rel in mrels:
            qid, did, grade = (
                str(rel.get("query_id", "")),
                str(rel.get("document_id", "")),
                rel.get("grade"),
            )
            if (
                qid not in mqmap
                or not did
                or type(grade) is not int
                or (qid, did) in seen_judgments
            ):
                raise ValueError("miracl-bn-train: invalid, duplicate, or dangling qrel")
            seen_judgments.add((qid, did))
            m_by_q[qid].append((did, grade))
            needed.add(did)
        mdocs = {
            row["id"]: _text(row, "text", corpus)
            for row in iter_jsonl(corpus)
            if row["id"] in needed
        }
        if needed - mdocs.keys():
            raise ValueError(
                f"miracl-bn-train: missing judged documents {sorted(needed - mdocs.keys())[:5]}"
            )
        article_bad: set[str] = set()
        doc_stats = Counter(dropped_exact=0, dropped_shingle=0, dropped_article_leakage=0)
        for did, text in mdocs.items():
            article = did.split("#", 1)[0]
            reason = _match(index, text)
            if article in dev_pages:
                article_bad.add(article)
                doc_stats["dropped_article_leakage"] += 1
            elif reason:
                article_bad.add(article)
                doc_stats[f"dropped_{reason}"] += 1
        mstats = Counter(
            input_rows=0,
            dropped_id=0,
            dropped_exact=0,
            dropped_shingle=0,
            dropped_group_leakage=0,
            dropped_no_clean_positive=0,
            retained_rows=0,
            output_rows=0,
        )
        vst = Counter(dropped_exact=0, dropped_shingle=0, deduplicated=0, retained=0)
        for row in mq:
            qid, query = row["id"], _text(row, "text", miracl / "queries.jsonl")
            mstats["input_rows"] += 1
            if qid in deny_ids:
                mstats["dropped_id"] += 1
                continue
            reason = _match(index, query)
            if reason:
                mstats[f"dropped_{reason}"] += 1
                continue
            accepted_views: list[tuple[str, str]] = []
            if any("\u0980" <= char <= "\u09ff" for char in query):
                views = generate_training_views(query, 0, qid, deny_ids)
                seen_views = {canonicalize(query)}
                for style, view in views.items():
                    canon = canonicalize(view)
                    if not canon or canon in seen_views:
                        vst["deduplicated"] += 1
                        continue
                    seen_views.add(canon)
                    view_reason = _match(index, view)
                    if view_reason:
                        vst[f"dropped_{view_reason}"] += 1
                        continue
                    vst["retained"] += 1
                    accepted_views.append((style, view))
                    parallel.append(
                        {
                            "id": f"miracl-bn-train:{qid}:{style}",
                            "source_text": view,
                            "target_text": query,
                            "source": "miracl-bn-train",
                        }
                    )
            relevant = [
                (did, grade, mdocs[did])
                for did, grade in m_by_q[qid]
                if did.split("#", 1)[0] not in article_bad
            ]
            positives = [(did, text) for did, grade, text in relevant if grade > 0]
            if not positives:
                mstats["dropped_no_clean_positive"] += 1
                continue
            negatives = []
            seen_negative: set[str] = set()
            positive_canon = {canonicalize(text) for _, text in positives}
            for _did, grade, text in sorted(relevant):
                canon = canonicalize(text)
                if grade == 0 and canon not in positive_canon and canon not in seen_negative:
                    negatives.append(text)
                    seen_negative.add(canon)
            mstats["retained_rows"] += 1
            before = len(contrast)
            for did, text in positives:
                append_record(
                    "miracl-bn-train", qid, query, "bn", text, negatives[:4], f"native:{did}"
                )
            for style, view in accepted_views:
                for did, text in positives:
                    append_record(
                        "miracl-bn-train",
                        qid,
                        view,
                        "banglish",
                        text,
                        negatives[:4],
                        f"{style}:{did}",
                    )
            mstats["output_rows"] += len(contrast) - before
        mstats["synthetic_views"] = vst
        mstats["judged_documents"] = doc_stats
        contrast_stats["miracl-bn-train"] = mstats

        # WANDS uses only positive and grade-zero judgments in its training fold.
        w_by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rel in wrels:
            if rel["query_id"] in train_ids:
                w_by_q[rel["query_id"]].append(rel)
        wstats = Counter(
            input_rows=0,
            dropped_id=0,
            dropped_exact=0,
            dropped_shingle=0,
            dropped_group_leakage=0,
            dropped_no_clean_positive=0,
            retained_rows=0,
            output_rows=0,
            capped_positives=0,
            max_positives_per_query=wands_max_pos_per_query,
        )
        wdoc_stats = Counter(dropped_exact=0, dropped_shingle=0, dropped_article_leakage=0)
        w_bad: set[str] = set()
        for rel in wrels:
            did = rel["document_id"]
            if rel["query_id"] not in train_ids:
                continue
            reason = _match(index, _text(docmap[did], "text", wdir / "documents.jsonl"))
            if reason:
                w_bad.add(did)
                wdoc_stats[f"dropped_{reason}"] += 1
        for qid in sorted(train_ids):
            wstats["input_rows"] += 1
            query = wmap_text[qid]
            reason = _match(index, query)
            if reason:
                wstats[f"dropped_{reason}"] += 1
                continue
            rels = [rel for rel in w_by_q[qid] if rel["document_id"] not in w_bad]
            positives = sorted(
                (rel for rel in rels if rel["grade"] > 0),
                key=lambda rel: (-rel["grade"], rel["document_id"]),
            )
            negatives = [rel for rel in rels if rel["grade"] == 0]
            if not positives:
                wstats["dropped_no_clean_positive"] += 1
                continue
            wstats["capped_positives"] += max(0, len(positives) - wands_max_pos_per_query)
            positives = positives[:wands_max_pos_per_query]
            neg_texts = [
                _text(docmap[r["document_id"]], "text", wdir / "documents.jsonl")
                for r in sorted(negatives, key=lambda r: r["document_id"])[:4]
            ]
            for rel in positives:
                append_record(
                    "wands_train",
                    qid,
                    query,
                    "en",
                    _text(docmap[rel["document_id"]], "text", wdir / "documents.jsonl"),
                    neg_texts,
                    f"native:{rel['document_id']}",
                )
            wstats["retained_rows"] += 1
            wstats["output_rows"] += len(positives)
        wstats["judged_documents"] = wdoc_stats
        contrast_stats["wands_train"] = wstats

        # Human pairs are positive-only; BanglaTLit trains only the Banglish→Bengali direction.
        pair_sources = (
            (
                "dakshina-bn-dev",
                paths.get("dakshina-bn-dev", Path("/missing")) / "pairs.jsonl",
                "banglish",
                ("banglish", "bn"),
            ),
            ("tatoeba-bn-en", tatoeba_path, "en", ("bn", "en")),
            (
                "banglatlit-bn-train",
                paths.get("banglatlit-bn-train", Path("/missing")) / "pairs.jsonl",
                "banglish",
                ("banglish",),
            ),
        )
        for source, path, other, query_langs in pair_sources:
            if not path.is_file():
                continue
            stats = Counter(
                input_rows=0,
                dropped_id=0,
                dropped_exact=0,
                dropped_shingle=0,
                dropped_group_leakage=0,
                dropped_no_clean_positive=0,
                retained_rows=0,
                output_rows=0,
            )
            contrast_stats[source] = stats
            for row in iter_jsonl(path):
                stats["input_rows"] += 1
                qid = str(row["id"])
                if qid in deny_ids:
                    stats["dropped_id"] += 1
                    continue
                texts = {"bn": _text(row, "bn", path), other: _text(row, other, path)}
                reasons = {_match(index, text) for text in texts.values()}
                reason = (
                    "exact" if "exact" in reasons else "shingle" if "shingle" in reasons else None
                )
                if reason:
                    stats[f"dropped_{reason}"] += 1
                    continue
                stats["retained_rows"] += 1
                for lang in query_langs:
                    contrast.append(
                        {
                            "id": f"{source}:{qid}:{lang}",
                            "query": texts[lang],
                            "positive": texts[other if lang == "bn" else "bn"],
                            "negatives": [],
                            "lang": lang,
                            "source": source,
                        }
                    )
                stats["output_rows"] += len(query_langs)
                parallel.append(
                    {
                        "id": f"{source}:{qid}",
                        "source_text": texts[other],
                        "target_text": texts["bn"],
                        "source": source,
                    }
                )
        files["contrastive_train.jsonl"] = write_jsonl(staged / "contrastive_train.jsonl", contrast)
        files["parallel_distill.jsonl"] = write_jsonl(staged / "parallel_distill.jsonl", parallel)

        source_meta = {}
        for name, path in paths.items():
            meta = manifests[name]
            source_meta[name] = {
                "manifest_sha256": sha256_file(path / "manifest.json"),
                "source": meta.get("source"),
                "license": meta.get("license"),
                "split": meta.get("split"),
                "inputs": meta.get("inputs", []),
                "consumed_files": {
                    str(file.relative_to(path)): {"sha256": sha256_file(file)}
                    for file in path.rglob("*.jsonl")
                    if file.is_file()
                },
            }
        ecom_groups = set(group_of["ecomreviews-bd"].values())
        missing_eval = [name for name in EVAL_SOURCES if not (sources_dir / name).is_dir()]
        manifest = {
            "seed": 0,
            "sources": source_meta,
            "eval_index": {
                "items": len(index.items),
                "missing_eval_sources": missing_eval,
                "supplemental_eval_sources": ["banglatlit-bn-test"]
                if banglatlit_test.is_file()
                else [],
                "shingle_words": SHINGLE_WORDS,
                "min_shared_shingles": MIN_SHARED_SHINGLES,
                "min_containment": MIN_CONTAINMENT,
            },
            "missing_optional_training_sources": [name for name in OPTIONAL if name not in paths],
            "wands_split": {
                "rule": "ascending SHA-256 of UTF-8 query IDs; first floor(n/5) are eval",
                "queries": len(wids),
                "train_queries": len(train_ids),
                "eval_queries": len(eval_ids),
                "train_qrels": len([r for r in wrels if r["query_id"] in train_ids]),
                "eval_qrels": len([r for r in wrels if r["query_id"] in eval_ids]),
                "ecom_product_groups": len(ecom_groups),
            },
            "distillation": {name: dict(stats) for name, stats in dist_stats.items()},
            "contrastive": {name: dict(stats) for name, stats in contrast_stats.items()},
            "parallel_distill": dict(sorted(Counter(row["source"] for row in parallel).items())),
            "files": files,
        }
        write_manifest(staged / "manifest.json", manifest)
        # Publish data first and the manifest last; existing unrelated files remain untouched.
        for path in sorted(staged.rglob("*"), key=lambda item: item.name == "manifest.json"):
            if path.is_file():
                relative = path.relative_to(staged)
                target = output_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
        return manifest
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", type=Path, default=DATA_SOURCES)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "prepared")
    parser.add_argument("--wands-max-pos-per-query", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        result = build_training_splits(
            args.sources_dir, args.output_dir, args.wands_max_pos_per_query
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Built prepared artifacts: {args.output_dir} ({len(result['files'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
