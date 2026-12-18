#!/usr/bin/env python3
"""Build leakage-clean v4 training inputs with WANDS fully held out.

Extends a verified prepared directory (default: ``data/prepared/hillclimb-modal-03``, never
modified in place) with strictly permissive, leakage-filtered records from:
- ``castorini/mr-tydi`` (Apache-2.0, pinned rev) English & Bengali ``train.jsonl.gz``:
  English & Bengali distillation passages, Bengali query->Banglish parallel pairs, and
  hard-negative contrastive retrieval rows. Bengali passages from Wikipedia articles judged by
  MIRACL dev or Mr. TyDi test are rejected by article ID, and Bengali contrastive pairs whose
  (query, positive) already exist in the parent (shared MIRACL train origin) are skipped.
  The downloaded files are recorded (repo, revision, sha256) in
  ``<output-parent>/mrtydi-train-provenance/manifest.json``, referenced by every Mr. TyDi
  source label. It stays outside ``data/sources/``, whose manifests must describe staged
  records that ``verify_sources.py`` checks.
- ``miracl-bn-corpus`` (Apache-2.0, already held-out-article-free) + ``openslr53-bn``
  (CC-BY-SA-4.0) + Bengali-script ``ecomreviews-bd`` (CC-BY-4.0): longer-form and
  conversational Bengali->Banglish parallel pairs and diverse Bengali distillation text.
- Balanced non-WANDS Bengali + English query/passage anchors in ``teacher_anchors.jsonl``.

Full WANDS holdout exclusion (applied to BOTH parent-inherited and newly added rows):
- ``wands-en-catalog`` is never sampled, and rows from WANDS sources (``wands_train``,
  ``wands-en-train``, ``wands-en-catalog``) are dropped.
- A row whose ``text``, ``source_text``, ``target_text``, ``query``, or ``positive`` matches
  a canonical document in ``data/sources/wands-en/documents.jsonl`` is dropped; a matching
  entry in ``negatives`` is removed from the row, which is kept.
- Per-file removed rows and negatives (parent, new) are recorded under
  ``wands_eval_corpus_exclusion`` in ``manifest.json``, and a post-write check verifies 0 WANDS
  corpus matches and 0 ``EvalDenyIndex`` leaks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_distill_corpus import TEXT_FIELDS, _digest, verify_prepared  # noqa: E402
from scripts.check_leakage import (  # noqa: E402
    EvalDenyIndex,
    build_eval_index,
    index_wands_holdout,
    iter_jsonl_or_gz,
)
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)
from scripts.generate_banglish_views import STYLES, iter_jsonl, romanize  # noqa: E402
from scripts.sanitize_training_inputs import INPUTS, sanitize  # noqa: E402

MRTYDI_REPO = "castorini/mr-tydi"
MRTYDI_REV = "1d43c80218d06d0ef80f5b172ccabd848b948bc1"
MRTYDI_LICENSE = "Apache-2.0"
MRTYDI_BN_TRAIN = "mrtydi-v1.1-bengali/train.jsonl.gz"
MRTYDI_EN_TRAIN = "mrtydi-v1.1-english/train.jsonl.gz"
MRTYDI_MANIFEST_DIR = "mrtydi-train-provenance"

DEFAULT_PARENT = DATA_DIR / "prepared" / "hillclimb-modal-03"
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "hillclimb-v4-clean"
BENGALI_RE = re.compile(r"[\u0980-\u09ff]")
WANDS_SOURCES = frozenset({"wands_train", "wands-en-train", "wands-en-catalog"})

_Pool = list[tuple[bytes, str, str]]


def _hash_key(seed: int, key: str) -> bytes:
    return hashlib.sha256(f"{seed}:{key}".encode()).digest()


def _passage_text(passage: dict[str, Any]) -> str:
    title = normalized(passage.get("title"))
    body = normalized(passage.get("text") or passage.get("contents"))
    if title and body:
        return f"{title} | {body}"
    return title or body


def _article_id(docid: str) -> str:
    return str(docid).strip().partition("#")[0]


def _is_clean_text(
    text: str,
    index: EvalDenyIndex,
    *,
    min_chars: int = 30,
    max_chars: int = 1800,
    article_id: str | None = None,
) -> bool:
    stripped = text.strip()
    if len(stripped) < min_chars or len(stripped) > max_chars:
        return False
    if article_id and article_id in index.held_out_articles:
        return False
    return index.match(stripped) is None


def _wands_corpus_digests(sources_dir: Path) -> tuple[set[bytes], str | None]:
    wands_docs = sources_dir / "wands-en" / "documents.jsonl"
    if not wands_docs.is_file():
        return set(), None
    digests = {_digest(str(row["text"])) for row in iter_jsonl(wands_docs)}
    return digests, sha256_file(wands_docs)


def _row_hits_wands(row: dict[str, Any], wands_doc_digests: set[bytes]) -> bool:
    if row.get("source") in WANDS_SOURCES:
        return True
    return bool(wands_doc_digests) and any(
        f in row and _digest(str(row[f])) in wands_doc_digests for f in TEXT_FIELDS
    )


def _strip_wands_negatives(
    row: dict[str, Any], wands_doc_digests: set[bytes]
) -> tuple[dict[str, Any], int]:
    negatives = row.get("negatives")
    if not wands_doc_digests or not negatives:
        return row, 0
    kept = [neg for neg in negatives if _digest(str(neg)) not in wands_doc_digests]
    removed = len(negatives) - len(kept)
    if not removed:
        return row, 0
    return {**row, "negatives": kept}, removed


def _manifest_ref(path: Path, root: Path) -> dict[str, str]:
    data = json.loads(path.read_bytes())
    try:
        ref = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        ref = str(path.resolve())
    return {"license": data["license"], "manifest": ref, "sha256": sha256_file(path)}


def _write_mrtydi_manifest(directory: Path, file_sha256: dict[str, str]) -> Path:
    path = directory / "manifest.json"
    write_manifest(
        path,
        {
            "license": MRTYDI_LICENSE,
            "repo": MRTYDI_REPO,
            "revision": MRTYDI_REV,
            "files": {name: {"sha256": sha} for name, sha in sorted(file_sha256.items())},
        },
    )
    return path


class _V4Builder:
    def __init__(self, parent: Path, index: EvalDenyIndex, wands_doc_digests: set[bytes]) -> None:
        self.index = index
        self.wands_doc_digests = wands_doc_digests
        self.excluded: Counter[str] = Counter()
        file_names = [name for name, _ in INPUTS.values()]
        self.wands_rows = {origin: dict.fromkeys(file_names, 0) for origin in ("parent", "new")}
        self.wands_negatives = {
            origin: dict.fromkeys(file_names, 0) for origin in ("parent", "new")
        }
        self.distill_rows = self._filter_parent(parent, "distill")
        self.parallel_rows = self._filter_parent(parent, "parallel")
        self.contrastive_rows = self._filter_parent(parent, "contrastive")
        self.anchor_rows = self._filter_parent(parent, "anchors")

        self.seen_distill: set[bytes] = set()
        for rows in (
            self.distill_rows,
            self.parallel_rows,
            self.contrastive_rows,
            self.anchor_rows,
        ):
            for r in rows:
                for field in TEXT_FIELDS:
                    if field in r:
                        self.seen_distill.add(_digest(str(r[field])))
                for neg in r.get("negatives", ()):
                    self.seen_distill.add(_digest(str(neg)))
        self.parallel_targets = {_digest(r["target_text"]) for r in self.parallel_rows}
        self.anchor_texts = {_digest(r["text"]) for r in self.anchor_rows}
        self.contrastive_pairs = {
            (_digest(r["query"]), _digest(r["positive"])) for r in self.contrastive_rows
        }

    def _filter_parent(self, parent: Path, kind: str) -> list[dict[str, Any]]:
        name, _ = INPUTS[kind]
        kept: list[dict[str, Any]] = []
        for row in iter_jsonl(parent / name):
            if _row_hits_wands(row, self.wands_doc_digests):
                self.wands_rows["parent"][name] += 1
                continue
            stripped, removed = _strip_wands_negatives(row, self.wands_doc_digests)
            self.wands_negatives["parent"][name] += removed
            kept.append(stripped)
        return kept

    def hits_wands_corpus(self, text: str) -> bool:
        return bool(self.wands_doc_digests) and _digest(text) in self.wands_doc_digests

    def add_distill(
        self, row_id: str, text: str, source: str, *, article_id: str | None = None
    ) -> bool:
        if self.hits_wands_corpus(text):
            self.wands_rows["new"][INPUTS["distill"][0]] += 1
            return False
        if not _is_clean_text(
            text, self.index, min_chars=40, max_chars=1800, article_id=article_id
        ):
            self.excluded[f"distill_{source}"] += 1
            return False
        dig = _digest(text)
        if dig in self.seen_distill:
            self.excluded[f"distill_dup_{source}"] += 1
            return False
        self.seen_distill.add(dig)
        rec: dict[str, Any] = {"id": row_id, "text": text, "source": source}
        if article_id:
            rec["article_id"] = article_id
        self.distill_rows.append(rec)
        return True

    def add_parallel(
        self,
        row_id: str,
        bn_text: str,
        style: str,
        source: str,
        variant_seed: int,
        *,
        min_chars: int = 25,
    ) -> bool:
        if not BENGALI_RE.search(bn_text):
            return False
        if self.hits_wands_corpus(bn_text):
            self.wands_rows["new"][INPUTS["parallel"][0]] += 1
            return False
        if not _is_clean_text(bn_text, self.index, min_chars=min_chars, max_chars=700):
            self.excluded[f"parallel_{source}"] += 1
            return False
        bn_dig = _digest(bn_text)
        if bn_dig in self.parallel_targets:
            return False
        banglish = romanize(bn_text, style, variant_seed)
        if not banglish or len(banglish.strip()) < 6 or self.index.match(banglish) is not None:
            self.excluded[f"parallel_synth_{source}"] += 1
            return False
        if self.hits_wands_corpus(banglish):
            self.wands_rows["new"][INPUTS["parallel"][0]] += 1
            return False
        self.parallel_targets.add(bn_dig)
        self.parallel_rows.append(
            {
                "id": row_id,
                "source_text": banglish,
                "target_text": bn_text,
                "source": source,
            }
        )
        return True

    def add_contrastive(self, record: dict[str, Any]) -> bool:
        name = INPUTS["contrastive"][0]
        pair = (_digest(record["query"]), _digest(record["positive"]))
        if pair in self.contrastive_pairs:
            self.excluded[f"contrastive_dup_{record['source']}"] += 1
            return False
        if _row_hits_wands(record, self.wands_doc_digests):
            self.wands_rows["new"][name] += 1
            return False
        stripped, removed = _strip_wands_negatives(record, self.wands_doc_digests)
        self.wands_negatives["new"][name] += removed
        self.contrastive_pairs.add(pair)
        self.contrastive_rows.append(stripped)
        return True

    def add_anchor(self, row_id: str, text: str, source: str, role: str) -> bool:
        if self.hits_wands_corpus(text):
            self.wands_rows["new"][INPUTS["anchors"][0]] += 1
            return False
        if not _is_clean_text(text, self.index, min_chars=15, max_chars=1500):
            return False
        dig = _digest(text)
        if dig in self.anchor_texts:
            return False
        self.anchor_texts.add(dig)
        self.anchor_rows.append({"id": row_id, "text": text, "source": source, "role": role})
        return True


def _add_mrtydi_en(
    builder: _V4Builder, path: Path, *, seed: int, max_docs: int
) -> tuple[_Pool, _Pool]:
    index = builder.index
    candidates: _Pool = []
    anchor_pool: _Pool = []
    query_anchor_pool: _Pool = []
    for row in iter_jsonl_or_gz(path):
        qid = str(row["query_id"])
        query = normalized(row["query"])
        if not query or index.match(query) is not None or builder.hits_wands_corpus(query):
            builder.excluded["mrtydi_en_query"] += 1
            continue
        query_anchor_pool.append((_hash_key(seed + 6, f"en:q:{qid}"), f"mrtydi-en-q:{qid}", query))
        pos_texts: list[str] = []
        for p in row.get("positive_passages", ()):
            docid = str(p["docid"])
            text = _passage_text(p)
            if _is_clean_text(text, index, min_chars=40, max_chars=1800):
                pos_texts.append(text)
                candidates.append((_hash_key(seed, f"en:pos:{docid}"), f"mrtydi-en:{docid}", text))
                anchor_pool.append(
                    (_hash_key(seed + 1, f"en:anc:{docid}"), f"mrtydi-en:{docid}", text)
                )
        neg_texts: list[str] = []
        for p in row.get("negative_passages", ()):
            docid = str(p["docid"])
            text = _passage_text(p)
            if _is_clean_text(text, index, min_chars=40, max_chars=1800):
                if len(neg_texts) < 4:
                    neg_texts.append(text)
                candidates.append((_hash_key(seed, f"en:neg:{docid}"), f"mrtydi-en:{docid}", text))
        for idx, pos in enumerate(pos_texts):
            builder.add_contrastive(
                {
                    "id": f"mrtydi-en-train:{qid}:p{idx}",
                    "query": query,
                    "positive": pos,
                    "negatives": neg_texts,
                    "lang": "en",
                    "source": "mrtydi-en-train",
                }
            )
    candidates.sort(key=lambda item: item[0])
    added = 0
    for _, rid, text in candidates:
        if added >= max_docs:
            break
        if builder.add_distill(rid, text, "mrtydi-en-train"):
            added += 1
    return anchor_pool, query_anchor_pool


def _add_mrtydi_bn(builder: _V4Builder, path: Path, *, seed: int, max_docs: int) -> _Pool:
    index = builder.index
    candidates: list[tuple[bytes, str, str, str]] = []
    query_anchor_pool: _Pool = []
    for row_idx, row in enumerate(iter_jsonl_or_gz(path)):
        qid = str(row["query_id"])
        query = normalized(row["query"])
        if not query or index.match(query) is not None:
            builder.excluded["mrtydi_bn_query"] += 1
            continue
        query_anchor_pool.append((_hash_key(seed + 2, f"bn:q:{qid}"), f"mrtydi-bn-q:{qid}", query))
        style = STYLES[row_idx % len(STYLES)]
        builder.add_parallel(
            f"mrtydi-bn-q:{qid}:{style}",
            query,
            style,
            "mrtydi-bn-query-synth",
            row_idx,
            min_chars=12,
        )

        pos_items: list[tuple[str, str]] = []
        for p in row.get("positive_passages", ()):
            docid = str(p["docid"])
            art = _article_id(docid)
            text = _passage_text(p)
            if _is_clean_text(text, index, min_chars=40, max_chars=1800, article_id=art):
                pos_items.append((art, text))
                candidates.append(
                    (_hash_key(seed, f"bn:pos:{docid}"), f"mrtydi-bn:{docid}", text, art)
                )
        neg_texts: list[str] = []
        for p in row.get("negative_passages", ()):
            docid = str(p["docid"])
            art = _article_id(docid)
            text = _passage_text(p)
            if _is_clean_text(text, index, min_chars=40, max_chars=1800, article_id=art):
                if len(neg_texts) < 4:
                    neg_texts.append(text)
                candidates.append(
                    (_hash_key(seed, f"bn:neg:{docid}"), f"mrtydi-bn:{docid}", text, art)
                )
        for idx, (art, pos) in enumerate(pos_items):
            builder.add_contrastive(
                {
                    "id": f"mrtydi-bn-train:{qid}:native:{idx}",
                    "query": query,
                    "positive": pos,
                    "negatives": neg_texts,
                    "lang": "bn",
                    "source": "mrtydi-bn-train",
                    "article_id": art,
                }
            )
            for s_idx, v_style in enumerate(STYLES[:2]):
                synth = romanize(query, v_style, row_idx + s_idx)
                if synth and index.match(synth) is None:
                    builder.add_contrastive(
                        {
                            "id": f"mrtydi-bn-train:{qid}:{v_style}:{idx}",
                            "query": synth,
                            "positive": pos,
                            "negatives": neg_texts,
                            "lang": "banglish",
                            "source": "mrtydi-bn-train",
                            "article_id": art,
                        }
                    )
    candidates.sort(key=lambda item: item[0])
    added = 0
    for _, rid, text, art in candidates:
        if added >= max_docs:
            break
        if builder.add_distill(rid, text, "mrtydi-bn-train-docs", article_id=art):
            added += 1
    return query_anchor_pool


def _add_ecomreviews(
    builder: _V4Builder, path: Path, *, seed: int, max_docs: int, max_parallel: int
) -> None:
    if not path.is_file() or (max_docs <= 0 and max_parallel <= 0):
        return
    pool = [
        (_hash_key(seed, f"ecom:{r['id']}"), str(r["id"]), normalized(r["text"]))
        for r in iter_jsonl(path)
        if r.get("script") == "bengali" and BENGALI_RE.search(str(r.get("text", "")))
    ]
    pool.sort(key=lambda item: item[0])
    added_docs = 0
    added_parallel = 0
    for idx, (_, rid, text) in enumerate(pool):
        if added_docs < max_docs:
            if builder.add_distill(f"ecom-bn:{rid}", text, "ecomreviews-bd-bn"):
                added_docs += 1
        if added_parallel < max_parallel:
            style = STYLES[idx % len(STYLES)]
            if builder.add_parallel(f"ecom-par:{rid}", text, style, "ecomreviews-bd-synth", idx):
                added_parallel += 1


def _add_parallel_pool(
    builder: _V4Builder, pool: _Pool, limit: int, id_prefix: str, source: str
) -> None:
    pool.sort(key=lambda item: item[0])
    added = 0
    for idx, (_, rid, text) in enumerate(pool):
        if added >= limit:
            break
        style = STYLES[idx % len(STYLES)]
        if builder.add_parallel(f"{id_prefix}:{rid}", text, style, source, idx):
            added += 1


def _add_miracl_parallel(builder: _V4Builder, *, seed: int, limit: int) -> None:
    pool = [
        (_hash_key(seed + 3, r["id"]), r["id"], r["text"])
        for r in builder.distill_rows
        if r.get("source") == "miracl-bn-corpus" and 80 <= len(r["text"].strip()) <= 650
    ]
    _add_parallel_pool(builder, pool, limit, "miracl-long", "miracl-bn-long-synth")


def _add_openslr_parallel(builder: _V4Builder, path: Path, *, seed: int, limit: int) -> None:
    if not path.is_file() or limit <= 0:
        return
    pool = [
        (_hash_key(seed + 4, str(r["id"])), str(r["id"]), normalized(r["text"]))
        for r in iter_jsonl(path)
        if 25 <= len(str(r.get("text", "")).strip()) <= 350
    ]
    _add_parallel_pool(builder, pool, limit, "openslr-par", "openslr53-bn-synth")


def _add_anchors(builder: _V4Builder, specs: Iterable[tuple[_Pool, int, str, str, str]]) -> None:
    for pool, limit, id_prefix, source, role in specs:
        pool.sort(key=lambda item: item[0])
        added = 0
        for _, rid, text in pool:
            if added >= limit:
                break
            if builder.add_anchor(f"{id_prefix}:{rid}", text, source, role):
                added += 1


def build_v4_dataset(
    parent: Path,
    output: Path,
    index: EvalDenyIndex,
    *,
    sources_dir: Path,
    mrtydi_bn_path: Path,
    mrtydi_en_path: Path,
    seed: int = 42,
    max_mrtydi_en_docs: int = 55_000,
    max_mrtydi_bn_docs: int = 25_000,
    max_ecom_bn_docs: int = 10_000,
    max_miracl_parallel: int = 15_000,
    max_openslr_parallel: int = 12_000,
    max_ecom_parallel: int = 5_000,
    max_bn_anchors: int = 1_000,
    max_bn_query_anchors: int = 500,
    max_en_anchors: int = 1_000,
    max_en_query_anchors: int = 500,
    root: Path = ROOT,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if not index.held_out_articles:
        raise ValueError("eval index has no held-out articles; refusing an unaudited build")

    parent_manifest = verify_prepared(parent, root)
    wands_doc_digests, wands_docs_sha256 = _wands_corpus_digests(sources_dir)
    builder = _V4Builder(parent, index, wands_doc_digests)
    en_anchors, en_query_anchors = _add_mrtydi_en(
        builder, mrtydi_en_path, seed=seed, max_docs=max_mrtydi_en_docs
    )
    bn_query_anchors = _add_mrtydi_bn(
        builder, mrtydi_bn_path, seed=seed, max_docs=max_mrtydi_bn_docs
    )
    _add_ecomreviews(
        builder,
        sources_dir / "ecomreviews-bd" / "reviews.jsonl",
        seed=seed,
        max_docs=max_ecom_bn_docs,
        max_parallel=max_ecom_parallel,
    )
    _add_miracl_parallel(builder, seed=seed, limit=max_miracl_parallel)
    _add_openslr_parallel(
        builder,
        sources_dir / "openslr53-bn" / "transcripts.jsonl",
        seed=seed,
        limit=max_openslr_parallel,
    )
    bn_anchors = [
        (_hash_key(seed + 5, r["id"]), r["id"], r["text"])
        for r in builder.distill_rows
        if r.get("source") == "miracl-bn-corpus"
    ]
    _add_anchors(
        builder,
        (
            (bn_anchors, max_bn_anchors, "anc-bn", "miracl-bn-corpus", "passage"),
            (bn_query_anchors, max_bn_query_anchors, "anc-bnq", "mrtydi-bn-train", "query"),
            (en_anchors, max_en_anchors, "anc-en", "mrtydi-en-train", "passage"),
            (en_query_anchors, max_en_query_anchors, "anc-enq", "mrtydi-en-train", "query"),
        ),
    )

    mrtydi_files = {MRTYDI_BN_TRAIN: mrtydi_bn_path, MRTYDI_EN_TRAIN: mrtydi_en_path}
    mrtydi_sha256 = {name: sha256_file(path) for name, path in mrtydi_files.items()}
    mrtydi_manifest = _write_mrtydi_manifest(output.parent / MRTYDI_MANIFEST_DIR, mrtydi_sha256)
    mrtydi_ref = _manifest_ref(mrtydi_manifest, root)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-v4-", dir=output.parent) as temporary:
        staged = Path(temporary)
        datasets = {
            "distill": builder.distill_rows,
            "parallel": builder.parallel_rows,
            "contrastive": builder.contrastive_rows,
            "anchors": builder.anchor_rows,
        }
        files_meta: dict[str, Any] = {}
        for kind, rows in datasets.items():
            name, _ = INPUTS[kind]
            wands_left = sum(
                1
                for r in rows
                if _row_hits_wands(r, wands_doc_digests)
                or _strip_wands_negatives(r, wands_doc_digests)[1]
            )
            if wands_left:
                raise ValueError(f"{name}: {wands_left} WANDS rows remain after filtering")
            meta = write_jsonl(staged / name, rows)
            sources = Counter(r["source"] for r in rows)
            files_meta[name] = {
                "records": meta["records"],
                "sha256": meta["sha256"],
                "retained_sources": dict(sorted(sources.items())),
            }

        audit = sanitize(
            {kind: staged / INPUTS[kind][0] for kind in INPUTS},
            index,
            None,
        )
        leaked = {
            name: info
            for name, info in audit["inputs"].items()
            if info["removed_rows"] or info["removed_negatives"]
        }
        if leaked:
            raise ValueError(f"staged v4 dataset failed zero-leakage check: {leaked}")

        source_licenses = dict(parent_manifest["source_licenses"])
        for label, repo_file in (
            ("mrtydi-en-train", MRTYDI_EN_TRAIN),
            ("mrtydi-bn-train", MRTYDI_BN_TRAIN),
            ("mrtydi-bn-train-docs", MRTYDI_BN_TRAIN),
            ("mrtydi-bn-query-synth", MRTYDI_BN_TRAIN),
        ):
            source_licenses[label] = {
                **mrtydi_ref,
                "repo": MRTYDI_REPO,
                "revision": MRTYDI_REV,
                "file": repo_file,
                "file_sha256": mrtydi_sha256[repo_file],
            }
        source_licenses["miracl-bn-long-synth"] = _manifest_ref(
            sources_dir / "miracl-bn-corpus" / "manifest.json", root
        )
        ecom_manifest = sources_dir / "ecomreviews-bd" / "manifest.json"
        if ecom_manifest.is_file():
            ecom_ref = _manifest_ref(ecom_manifest, root)
            source_licenses["ecomreviews-bd-bn"] = ecom_ref
            source_licenses["ecomreviews-bd-synth"] = ecom_ref
        openslr_manifest = sources_dir / "openslr53-bn" / "manifest.json"
        if openslr_manifest.is_file():
            source_licenses["openslr53-bn-synth"] = _manifest_ref(openslr_manifest, root)
        retained_sources = {
            label
            for meta in files_meta.values()
            for label, count in meta["retained_sources"].items()
            if count > 0
        }
        source_licenses = {
            label: info
            for label, info in sorted(source_licenses.items())
            if label in retained_sources
        }

        manifest: dict[str, Any] = {
            "allowed_licenses": parent_manifest["allowed_licenses"],
            "eval_items": len(index.items),
            "held_out_miracl_articles": len(index.held_out_articles),
            "parent": {
                "name": parent.name,
                "manifest_sha256": sha256_file(parent / "manifest.json"),
            },
            "wands_eval_corpus_exclusion": {
                "wands_fully_held_out": True,
                "wands_catalog_sampled": False,
                "wands_documents_count": len(wands_doc_digests),
                "wands_documents_sha256": wands_docs_sha256,
                "removed_parent_rows_by_file": builder.wands_rows["parent"],
                "removed_new_rows_by_file": builder.wands_rows["new"],
                "removed_parent_negatives_by_file": builder.wands_negatives["parent"],
                "removed_new_negatives_by_file": builder.wands_negatives["new"],
            },
            "files": files_meta,
            "source_licenses": source_licenses,
            "excluded": dict(sorted(builder.excluded.items())),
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

    from huggingface_hub import hf_hub_download

    mrtydi_bn = Path(
        hf_hub_download(MRTYDI_REPO, MRTYDI_BN_TRAIN, repo_type="dataset", revision=MRTYDI_REV)
    )
    mrtydi_en = Path(
        hf_hub_download(MRTYDI_REPO, MRTYDI_EN_TRAIN, repo_type="dataset", revision=MRTYDI_REV)
    )

    index = build_eval_index(args.sources_dir, require_complete=True)
    wands = args.sources_dir / "wands-en"
    index_wands_holdout(
        index,
        iter_jsonl(args.wands_eval_queries),
        iter_jsonl(wands / "qrels.jsonl"),
        iter_jsonl(wands / "documents.jsonl"),
    )
    manifest = build_v4_dataset(
        args.parent,
        args.output,
        index,
        sources_dir=args.sources_dir,
        mrtydi_bn_path=mrtydi_bn,
        mrtydi_en_path=mrtydi_en,
        seed=args.seed,
    )
    print(json.dumps(manifest["files"], indent=2))
    print(
        "WANDS eval corpus exclusion:",
        json.dumps(manifest["wands_eval_corpus_exclusion"], indent=2),
    )
    print(f"Wrote {args.output} (eval_items={manifest['eval_items']}, 0 leakage verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
