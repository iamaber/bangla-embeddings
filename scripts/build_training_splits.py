#!/usr/bin/env python3
"""Build deterministic WANDS folds and leakage-filtered training JSONL."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.check_leakage import (  # noqa: E402
    MIN_CONTAINMENT,
    MIN_SHARED_SHINGLES,
    SHINGLE_WORDS,
    EvalDenyIndex,
    build_eval_index,
    canonicalize,
    index_wands_holdout,
)
from scripts.common import (  # noqa: E402
    BENGALI_RE,
    DATA_DIR,
    DATA_SOURCES,
    hash_order,
    iter_jsonl,
    read_json,
    sha256_file,
    write_jsonl,
    write_manifest,
)
from scripts.generate_banglish_views import generate_training_views  # noqa: E402

REQUIRED = (
    "wands-en",
    "miracl-bn-train",
    "openslr53-bn",
    "ecomreviews-bd",
    "wikipedia-bn",
    "tatoeba-bn-en",
)
OPTIONAL = ("dakshina-bn-dev", "banglatlit-bn-train", "banglatlit-pt", "bnsentmix-bn")
_DISTILL_KEYS = (
    "input_rows dropped_exact dropped_shingle dropped_group_leakage "
    "dropped_group_reserve dropped_leakage retained_rows output_rows"
).split()
_CONTRAST_KEYS = (
    "input_rows dropped_id dropped_exact dropped_shingle dropped_group_leakage "
    "dropped_no_clean_positive retained_rows output_rows"
).split()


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
    val = row.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{path}: row {row.get('id')!r} has no nonblank {key}")
    return val


def _match(index: EvalDenyIndex, text: str) -> str | None:
    return res["match_type"] if (res := index.match(text)) else None


def _pick_reason(reasons: set[str | None]) -> str | None:
    return "exact" if "exact" in reasons else ("shingle" if "shingle" in reasons else None)


def _safe_path(base: Path, relative: str, root: Path) -> Path:
    path = (base / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Source path escapes data/sources: {relative}")
    return path / "documents.jsonl" if path.is_dir() else path


def _dedup_negs(texts: list[str], seen: set[str], limit: int = 4) -> list[str]:
    out: list[str] = []
    for text in texts:
        if (c := canonicalize(text)) not in seen:
            seen.add(c)
            out.append(text)
            if len(out) >= limit:
                break
    return out


def _load_wands_partition(
    wdir: Path,
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    set[str],
    set[str],
]:
    wqueries, wmap = _load(wdir / "queries.jsonl")
    wdocs, docmap = _load(wdir / "documents.jsonl")
    wrels = list(iter_jsonl(wdir / "qrels.jsonl"))
    wids, pairs_seen = set(wmap), set()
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
    eval_ids = set(hash_order(wids)[: len(wids) // 5])
    train_ids = wids - eval_ids
    for r in wdocs:
        _text(r, "text", wdir / "documents.jsonl")
    return wqueries, wmap, wdocs, docmap, wrels, train_ids, eval_ids


def build_wands_eval_split(
    sources_dir: Path = DATA_SOURCES, output_dir: Path = DATA_DIR / "prepared"
) -> dict[str, Any]:
    """Write only wands_split/{wands_train,wands_eval} without requiring training corpora."""
    sources_dir, output_dir = sources_dir.resolve(), output_dir.resolve()
    if output_dir == sources_dir or output_dir.is_relative_to(sources_dir):
        raise ValueError("output_dir must be outside sources_dir")
    wdir = _source(sources_dir, "wands-en")
    if not wdir.is_dir():
        raise FileNotFoundError(f"Missing required staged source: wands-en ({wdir})")
    if not (wdir / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing staged manifest: {wdir / 'manifest.json'}")
    wqueries, wmap, _, _, wrels, train_ids, eval_ids = _load_wands_partition(wdir)
    for r in wqueries:
        _text(r, "text", wdir / "queries.jsonl")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".wands-split-", dir=output_dir.parent))
    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    try:
        for split, ids in (("wands_train", train_ids), ("wands_eval", eval_ids)):
            files[f"wands_split/{split}/queries.jsonl"] = write_jsonl(
                staged / "wands_split" / split / "queries.jsonl",
                [r for r in wqueries if r["id"] in ids],
            )
            files[f"wands_split/{split}/qrels.jsonl"] = write_jsonl(
                staged / "wands_split" / split / "qrels.jsonl",
                [r for r in wrels if r["query_id"] in ids],
            )
        for path in sorted(p for p in staged.rglob("*") if p.is_file()):
            target = output_dir / path.relative_to(staged)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
        return {
            "wands_split": {
                "rule": "ascending SHA-256 of UTF-8 query IDs; first floor(n/5) are eval",
                "queries": len(wmap),
                "train_queries": len(train_ids),
                "eval_queries": len(eval_ids),
                "train_qrels": sum(r["query_id"] in train_ids for r in wrels),
                "eval_qrels": sum(r["query_id"] in eval_ids for r in wrels),
            },
            "files": files,
        }
    finally:
        shutil.rmtree(staged, ignore_errors=True)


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

    paths = {n: _source(sources_dir, n) for n in REQUIRED}
    if missing := [n for n, p in paths.items() if not p.is_dir()]:
        raise FileNotFoundError(f"Missing required staged sources: {', '.join(missing)}")
    paths |= {n: p for n in OPTIONAL if (p := _source(sources_dir, n)).is_dir()}
    manifests = {}
    for n, p in paths.items():
        if not (m := p / "manifest.json").is_file():
            raise FileNotFoundError(f"Missing staged manifest: {m}")
        manifests[n] = read_json(m)

    wdir = paths["wands-en"]
    wqueries, wmap, wdocs, docmap, wrels, train_ids, eval_ids = _load_wands_partition(wdir)
    wids = set(wmap)
    wmap_text = {q: _text(r, "text", wdir / "queries.jsonl") for q, r in wmap.items()}

    index = build_eval_index(sources_dir=sources_dir, require_complete=True)
    index_wands_holdout(index, (r for r in wqueries if r["id"] in eval_ids), wrels, wdocs)
    deny_ids = {
        i.record_id
        for i in index.items
        if i.kind in {"query", "query_latn", "pair_bn", "pair_banglish"}
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".prepared-", dir=output_dir.parent))
    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    dist_stats: dict[str, Counter[str]] = {}
    ecom_groups = 0

    try:
        for split, ids in (("wands_train", train_ids), ("wands_eval", eval_ids)):
            files[f"wands_split/{split}/queries.jsonl"] = write_jsonl(
                staged / "wands_split" / split / "queries.jsonl",
                [r for r in wqueries if r["id"] in ids],
            )
            files[f"wands_split/{split}/qrels.jsonl"] = write_jsonl(
                staged / "wands_split" / split / "qrels.jsonl",
                [r for r in wrels if r["query_id"] in ids],
            )

        distill: list[dict[str, str]] = []
        grouped = {
            "wikipedia-bn": paths["wikipedia-bn"] / "documents.jsonl",
            "ecomreviews-bd": paths["ecomreviews-bd"] / "reviews.jsonl",
            **{
                n: paths[n] / "documents.jsonl"
                for n in ("banglatlit-pt", "bnsentmix-bn")
                if n in paths
            },
        }
        for name, path in grouped.items():
            gmap, bad, direct = {}, {}, {}
            rows = list(iter_jsonl(path))
            for row in rows:
                rid = str(row.get("id", ""))
                if not rid or rid in gmap:
                    raise ValueError(f"{path}: missing or duplicate id {rid!r}")
                text = _text(row, "text", path)
                group = str(
                    (row.get("product_group") if name == "ecomreviews-bd" else row.get("group"))
                    or rid
                )
                gmap[rid] = group
                if reason := _match(index, text):
                    direct[rid] = reason
                if (
                    name == "wikipedia-bn"
                    and group.startswith("wiki-bn:")
                    and group.split(":", 1)[1] in index.held_out_articles
                ):
                    reason = reason or "article"
                if reason and group not in bad:
                    bad[group] = reason
            ug = set(gmap.values())
            if name == "ecomreviews-bd":
                ecom_groups = len(ug)
            reserved = set(hash_order(ug)[: len(ug) // 5]) if name == "ecomreviews-bd" else set()
            st = dist_stats[name] = Counter(dict.fromkeys(_DISTILL_KEYS, 0))
            for row in rows:
                st["input_rows"] += 1
                rid, group = str(row["id"]), gmap[str(row["id"])]
                reason, dreason = bad.get(group), direct.get(rid)
                if reason and dreason in ("exact", "shingle"):
                    st[f"dropped_{dreason}"] += 1
                elif reason:
                    st["dropped_group_leakage"] += 1
                elif group in reserved:
                    st["dropped_group_reserve"] += 1
                else:
                    st["retained_rows"] += 1
                    ex = {"id": f"{name}:{rid}", "text": row["text"], "source": name}
                    if name == "wikipedia-bn" and group.startswith("wiki-bn:"):
                        ex["article_id"] = group.split(":", 1)[1]
                    distill.append(ex)
            st["dropped_leakage"] = (
                st["dropped_exact"] + st["dropped_shingle"] + st["dropped_group_leakage"]
            )
            st["output_rows"] = st["retained_rows"]

        tat_p = paths["tatoeba-bn-en"] / "pairs.jsonl"
        for name, path, extractor in (
            (
                "openslr53-bn",
                paths["openslr53-bn"] / "transcripts.jsonl",
                lambda r, p: [(f"openslr53-bn:{r['id']}", _text(r, "text", p))],
            ),
            (
                "tatoeba-bn-en",
                tat_p,
                lambda r, p: [
                    (f"tatoeba-bn-en:{r['id']}:bn", _text(r, "bn", p)),
                    (f"tatoeba-bn-en:{r['id']}:en", _text(r, "en", p)),
                ],
            ),
        ):
            st = dist_stats[name] = Counter(dict.fromkeys(_DISTILL_KEYS, 0))
            for row in iter_jsonl(path):
                st["input_rows"] += 1
                items = extractor(row, path)
                if reason := _pick_reason({_match(index, text) for _, text in items}):
                    st[f"dropped_{reason}"] += 1
                else:
                    st["retained_rows"] += 1
                    distill.extend({"id": rid, "text": text, "source": name} for rid, text in items)
            st["dropped_leakage"] = st["dropped_exact"] + st["dropped_shingle"]
            st["output_rows"] = st["retained_rows"] * (2 if name == "tatoeba-bn-en" else 1)
        files["distill_corpus.jsonl"] = write_jsonl(staged / "distill_corpus.jsonl", distill)

        contrast: list[dict[str, Any]] = []
        contrast_stats: dict[str, dict[str, Any]] = {}
        parallel: list[dict[str, str]] = []

        def add_c(
            src: str,
            qid: str,
            q: str,
            lang: str,
            pos: str,
            negs: list[str],
            view: str,
            *,
            art: str | None = None,
        ) -> None:
            contrast.append(
                {
                    "id": f"{src}:{qid}:{view}",
                    "query": q,
                    "positive": pos,
                    "negatives": negs,
                    "lang": lang,
                    "source": src,
                    **({"article_id": art} if art is not None else {}),
                }
            )

        miracl = paths["miracl-bn-train"]
        corpus = _safe_path(
            miracl, str(manifests["miracl-bn-train"].get("corpus_source", ".")), sources_dir
        )
        if not corpus.is_file():
            raise FileNotFoundError(corpus)
        mq, mqmap = _load(miracl / "queries.jsonl")
        m_by_q: dict[str, list[tuple[str, int]]] = defaultdict(list)
        needed, seen_j = set(), set()
        for rel in iter_jsonl(miracl / "qrels.jsonl"):
            qid, did, g = (
                str(rel.get("query_id", "")),
                str(rel.get("document_id", "")),
                rel.get("grade"),
            )
            if qid not in mqmap or not did or type(g) is not int or (qid, did) in seen_j:
                raise ValueError("miracl-bn-train: invalid, duplicate, or dangling qrel")
            seen_j.add((qid, did))
            m_by_q[qid].append((did, g))
            needed.add(did)
        mdocs = {r["id"]: _text(r, "text", corpus) for r in iter_jsonl(corpus) if r["id"] in needed}
        if miss := needed - mdocs.keys():
            raise ValueError(f"miracl-bn-train: missing judged documents {sorted(miss)[:5]}")
        art_bad, doc_st = (
            set(),
            Counter(dropped_exact=0, dropped_shingle=0, dropped_article_leakage=0),
        )
        for did, text in mdocs.items():
            art = did.partition("#")[0]
            if art in index.held_out_articles:
                art_bad.add(art)
                doc_st["dropped_article_leakage"] += 1
            elif reason := _match(index, text):
                art_bad.add(art)
                doc_st[f"dropped_{reason}"] += 1

        mst = Counter(dict.fromkeys(_CONTRAST_KEYS, 0))
        vst = Counter(dropped_exact=0, dropped_shingle=0, deduplicated=0, retained=0)
        for row in mq:
            qid, query = row["id"], _text(row, "text", miracl / "queries.jsonl")
            mst["input_rows"] += 1
            if qid in deny_ids:
                mst["dropped_id"] += 1
                continue
            if reason := _match(index, query):
                mst[f"dropped_{reason}"] += 1
                continue
            views_ok = []
            if BENGALI_RE.search(query):
                seen_v = {canonicalize(query)}
                for style, view in generate_training_views(query, 0, qid, deny_ids).items():
                    if not (canon := canonicalize(view)) or canon in seen_v:
                        vst["deduplicated"] += 1
                        continue
                    seen_v.add(canon)
                    if vr := _match(index, view):
                        vst[f"dropped_{vr}"] += 1
                        continue
                    vst["retained"] += 1
                    views_ok.append((style, view))
                    parallel.append(
                        {
                            "id": f"miracl-bn-train:{qid}:{style}",
                            "source_text": view,
                            "target_text": query,
                            "source": "miracl-bn-train",
                        }
                    )
            rel_docs = [
                (d, g, mdocs[d]) for d, g in m_by_q[qid] if d.partition("#")[0] not in art_bad
            ]
            positives = [(d, t) for d, g, t in rel_docs if g > 0]
            if not positives:
                mst["dropped_no_clean_positive"] += 1
                continue
            negs = _dedup_negs(
                [t for _, g, t in sorted(rel_docs) if g == 0],
                {canonicalize(t) for _, t in positives},
            )
            mst["retained_rows"] += 1
            before = len(contrast)
            for did, text in positives:
                art = did.partition("#")[0]
                add_c("miracl-bn-train", qid, query, "bn", text, negs, f"native:{did}", art=art)
                for style, view in views_ok:
                    add_c(
                        "miracl-bn-train",
                        qid,
                        view,
                        "banglish",
                        text,
                        negs,
                        f"{style}:{did}",
                        art=art,
                    )
            mst["output_rows"] += len(contrast) - before
        contrast_stats["miracl-bn-train"] = {
            **mst,
            "synthetic_views": vst,
            "judged_documents": doc_st,
        }

        w_by_q, wdoc_st, w_bad = (
            defaultdict(list),
            Counter(dropped_exact=0, dropped_shingle=0, dropped_article_leakage=0),
            set(),
        )
        for rel in wrels:
            if rel["query_id"] not in train_ids:
                continue
            w_by_q[rel["query_id"]].append(rel)
            if reason := _match(index, docmap[rel["document_id"]]["text"]):
                w_bad.add(rel["document_id"])
                wdoc_st[f"dropped_{reason}"] += 1
        wst = Counter(
            dict.fromkeys(_CONTRAST_KEYS, 0)
            | {"capped_positives": 0, "max_positives_per_query": wands_max_pos_per_query}
        )
        for qid in sorted(train_ids):
            wst["input_rows"] += 1
            query = wmap_text[qid]
            if reason := _match(index, query):
                wst[f"dropped_{reason}"] += 1
                continue
            rels = [r for r in w_by_q[qid] if r["document_id"] not in w_bad]
            pos_rels = sorted(
                (r for r in rels if r["grade"] > 0), key=lambda r: (-r["grade"], r["document_id"])
            )
            if not pos_rels:
                wst["dropped_no_clean_positive"] += 1
                continue
            wst["capped_positives"] += max(0, len(pos_rels) - wands_max_pos_per_query)
            pos_rels = pos_rels[:wands_max_pos_per_query]
            neg_texts = [
                docmap[r["document_id"]]["text"]
                for r in sorted(
                    (r for r in rels if r["grade"] == 0), key=lambda r: r["document_id"]
                )
            ]
            negs = _dedup_negs(
                neg_texts, {canonicalize(docmap[r["document_id"]]["text"]) for r in pos_rels}
            )
            for r in pos_rels:
                add_c(
                    "wands_train",
                    qid,
                    query,
                    "en",
                    docmap[r["document_id"]]["text"],
                    negs,
                    f"native:{r['document_id']}",
                )
            wst["retained_rows"] += 1
            wst["output_rows"] += len(pos_rels)
        contrast_stats["wands_train"] = {**wst, "judged_documents": wdoc_st}

        for src, path, other, qlangs in (
            (
                "dakshina-bn-dev",
                paths.get("dakshina-bn-dev", Path("/missing")) / "pairs.jsonl",
                "banglish",
                ("banglish", "bn"),
            ),
            ("tatoeba-bn-en", tat_p, "en", ("bn", "en")),
            (
                "banglatlit-bn-train",
                paths.get("banglatlit-bn-train", Path("/missing")) / "pairs.jsonl",
                "banglish",
                ("banglish",),
            ),
        ):
            if not path.is_file():
                continue
            st = contrast_stats[src] = Counter(dict.fromkeys(_CONTRAST_KEYS, 0))
            for row in iter_jsonl(path):
                st["input_rows"] += 1
                qid = str(row["id"])
                if qid in deny_ids:
                    st["dropped_id"] += 1
                    continue
                texts = {"bn": _text(row, "bn", path), other: _text(row, other, path)}
                if reason := _pick_reason({_match(index, t) for t in texts.values()}):
                    st[f"dropped_{reason}"] += 1
                    continue
                st["retained_rows"] += 1
                for lang in qlangs:
                    add_c(
                        src,
                        qid,
                        texts[lang],
                        lang,
                        texts[other if lang == "bn" else "bn"],
                        [],
                        lang,
                    )
                st["output_rows"] += len(qlangs)
                parallel.append(
                    {
                        "id": f"{src}:{qid}",
                        "source_text": texts[other],
                        "target_text": texts["bn"],
                        "source": src,
                    }
                )

        files["contrastive_train.jsonl"] = write_jsonl(staged / "contrastive_train.jsonl", contrast)
        files["parallel_distill.jsonl"] = write_jsonl(staged / "parallel_distill.jsonl", parallel)

        manifest = {
            "seed": 0,
            "sources": {
                n: {
                    "manifest_sha256": sha256_file(p / "manifest.json"),
                    "source": manifests[n].get("source"),
                    "license": manifests[n].get("license"),
                    "split": manifests[n].get("split"),
                    "inputs": manifests[n].get("inputs", []),
                    "consumed_files": {
                        str(f.relative_to(p)): {"sha256": sha256_file(f)}
                        for f in p.rglob("*.jsonl")
                        if f.is_file()
                    },
                }
                for n, p in paths.items()
            },
            "eval_index": {
                "items": len(index.items),
                "wands_eval_only_relevant_docs": sum(
                    i.kind == "eval_only_relevant_doc" for i in index.items
                ),
                "shingle_words": SHINGLE_WORDS,
                "min_shared_shingles": MIN_SHARED_SHINGLES,
                "min_containment": MIN_CONTAINMENT,
            },
            "missing_optional_training_sources": [n for n in OPTIONAL if n not in paths],
            "wands_split": {
                "rule": "ascending SHA-256 of UTF-8 query IDs; first floor(n/5) are eval",
                "queries": len(wids),
                "train_queries": len(train_ids),
                "eval_queries": len(eval_ids),
                "train_qrels": sum(r["query_id"] in train_ids for r in wrels),
                "eval_qrels": sum(r["query_id"] in eval_ids for r in wrels),
                "ecom_product_groups": ecom_groups,
            },
            "distillation": {n: dict(s) for n, s in dist_stats.items()},
            "contrastive": {n: dict(s) for n, s in contrast_stats.items()},
            "parallel_distill": dict(sorted(Counter(r["source"] for r in parallel).items())),
            "files": files,
        }
        write_manifest(staged / "manifest.json", manifest)
        all_files = sorted(p for p in staged.rglob("*") if p.is_file())
        for path in (
            *(p for p in all_files if p.name != "manifest.json"),
            *(p for p in all_files if p.name == "manifest.json"),
        ):
            target = output_dir / path.relative_to(staged)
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
    parser.add_argument(
        "--wands-eval-only",
        action="store_true",
        help="only write wands_split/{wands_train,wands_eval} from data/sources/wands-en",
    )
    args = parser.parse_args(argv)
    try:
        result = (
            build_wands_eval_split(args.sources_dir, args.output_dir)
            if args.wands_eval_only
            else build_training_splits(
                args.sources_dir, args.output_dir, args.wands_max_pos_per_query
            )
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Built prepared artifacts: {args.output_dir} ({len(result['files'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
