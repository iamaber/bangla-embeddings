#!/usr/bin/env python3
"""Build leakage-clean v4 training inputs with WANDS fully held out."""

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
    TEXT_FIELDS,
    _digest,
    finalize_prepared_dir,
    prune_source_licenses,
    verify_prepared,
)
from scripts.build_esci_graded import load_wands_exact  # noqa: E402
from scripts.check_leakage import EvalDenyIndex, load_eval_index_with_wands  # noqa: E402
from scripts.common import (  # noqa: E402
    BENGALI_RE,
    DATA_DIR,
    DATA_SOURCES,
    format_doc_text,
    hash_key,
    iter_jsonl,
    iter_jsonl_or_gz,
    manifest_ref,
    normalized,
    sha256_file,
    write_manifest,
)
from scripts.generate_banglish_views import STYLES, romanize  # noqa: E402
from scripts.sanitize_training_inputs import INPUTS, clean_rows  # noqa: E402

MRTYDI_REPO = "castorini/mr-tydi"
MRTYDI_REV = "1d43c80218d06d0ef80f5b172ccabd848b948bc1"
MRTYDI_LICENSE = "Apache-2.0"
MRTYDI_BN_TRAIN = "mrtydi-v1.1-bengali/train.jsonl.gz"
MRTYDI_EN_TRAIN = "mrtydi-v1.1-english/train.jsonl.gz"
MRTYDI_MANIFEST_DIR = "mrtydi-train-provenance"
DEFAULT_PARENT = DATA_DIR / "prepared" / "hillclimb-modal-03"
DEFAULT_OUTPUT = DATA_DIR / "prepared" / "hillclimb-v4-clean"
WANDS_SOURCES = frozenset({"wands_train", "wands-en-train", "wands-en-catalog"})
_Pool = list[tuple[bytes, str, str]]


def _is_clean(
    text: str,
    index: EvalDenyIndex,
    *,
    lo: int = 30,
    hi: int = 1800,
    art: str | None = None,
    raw_body: str | None = None,
) -> bool:
    s = text.strip()
    if not lo <= len(s) <= hi or (art and art in index.held_out_articles):
        return False
    return index.match(s) is None and (raw_body is None or index.match(raw_body) is None)


def _row_hits_wands(row: dict[str, Any], wands: set[bytes]) -> bool:
    return row.get("source") in WANDS_SOURCES or (
        bool(wands) and any(f in row and _digest(str(row[f])) in wands for f in TEXT_FIELDS)
    )


def _strip_wands_negs(row: dict[str, Any], wands: set[bytes]) -> tuple[dict[str, Any], int]:
    negs = row.get("negatives")
    if not wands or not negs:
        return row, 0
    kept_idx = [i for i, n in enumerate(negs) if _digest(str(n)) not in wands]
    removed = len(negs) - len(kept_idx)
    if not removed:
        return row, 0
    out = {**row, "negatives": [negs[i] for i in kept_idx]}
    for aligned in ("grades", "teacher_neg_scores"):
        vals = row.get(aligned)
        if isinstance(vals, list) and len(vals) == len(negs):
            out[aligned] = [vals[i] for i in kept_idx]
    return out, removed


def _take_top(pool: list[tuple[Any, ...]], limit: int, add_fn: Any) -> int:
    added = 0
    for idx, item in enumerate(sorted(pool, key=lambda x: x[0])):
        if added >= limit:
            break
        added += int(add_fn(idx, item))
    return added


class _V4Builder:
    def __init__(self, parent: Path, index: EvalDenyIndex, wands: set[bytes]) -> None:
        self.index, self.wands, self.excluded = index, wands, Counter()
        fnames = [n for n, _ in INPUTS.values()]
        self.wands_rows = {o: dict.fromkeys(fnames, 0) for o in ("parent", "new")}
        self.wands_negatives = {o: dict.fromkeys(fnames, 0) for o in ("parent", "new")}
        self.parent_removed: dict[str, dict[str, int]] = {}
        self.rows = {k: self._filter_parent(parent, k) for k in INPUTS}
        self.seen_distill = {
            _digest(str(t))
            for rows in self.rows.values()
            for r in rows
            for t in (*(r[f] for f in TEXT_FIELDS if f in r), *r.get("negatives", ()))
        }
        self.parallel_targets = {_digest(r["target_text"]) for r in self.rows["parallel"]}
        self.anchor_texts = {_digest(r["text"]) for r in self.rows["anchors"]}
        self.contrastive_pairs = {
            (_digest(r["query"]), _digest(r["positive"])) for r in self.rows["contrastive"]
        }

    def _filter_parent(self, parent: Path, kind: str) -> list[dict[str, Any]]:
        name = INPUTS[kind][0]
        kept, dropped = [], Counter()
        for row in clean_rows(parent / name, kind, self.index, dropped):
            if _row_hits_wands(row, self.wands):
                self.wands_rows["parent"][name] += 1
                continue
            row, rem = _strip_wands_negs(row, self.wands)
            self.wands_negatives["parent"][name] += rem
            kept.append(row)
        self.parent_removed[name] = {"rows": dropped["rows"], "negatives": dropped["negatives"]}
        return kept

    def hits_wands(self, text: str) -> bool:
        return bool(self.wands) and _digest(text) in self.wands

    def _check_wands(self, text: str, kind: str) -> bool:
        if not self.hits_wands(text):
            return False
        self.wands_rows["new"][INPUTS[kind][0]] += 1
        return True

    def add_distill(self, rid: str, text: str, source: str, *, art: str | None = None) -> bool:
        if self._check_wands(text, "distill"):
            return False
        if not _is_clean(text, self.index, lo=40, hi=1800, art=art):
            self.excluded[f"distill_{source}"] += 1
            return False
        if (dig := _digest(text)) in self.seen_distill:
            self.excluded[f"distill_dup_{source}"] += 1
            return False
        self.seen_distill.add(dig)
        self.rows["distill"].append(
            {"id": rid, "text": text, "source": source, **({"article_id": art} if art else {})}
        )
        return True

    def add_parallel(
        self, rid: str, bn: str, style: str, source: str, vseed: int, *, min_chars: int = 25
    ) -> bool:
        if not BENGALI_RE.search(bn) or self._check_wands(bn, "parallel"):
            return False
        if not _is_clean(bn, self.index, lo=min_chars, hi=700):
            self.excluded[f"parallel_{source}"] += 1
            return False
        if (dig := _digest(bn)) in self.parallel_targets:
            return False
        bl = romanize(bn, style, vseed)
        if not bl or len(bl.strip()) < 6 or self.index.match(bl) is not None:
            self.excluded[f"parallel_synth_{source}"] += 1
            return False
        if self._check_wands(bl, "parallel"):
            return False
        self.parallel_targets.add(dig)
        self.rows["parallel"].append(
            {"id": rid, "source_text": bl, "target_text": bn, "source": source}
        )
        return True

    def add_contrastive(self, rec: dict[str, Any]) -> bool:
        name = INPUTS["contrastive"][0]
        pair = (_digest(rec["query"]), _digest(rec["positive"]))
        if pair in self.contrastive_pairs:
            self.excluded[f"contrastive_dup_{rec['source']}"] += 1
            return False
        if _row_hits_wands(rec, self.wands):
            self.wands_rows["new"][name] += 1
            return False
        rec, rem = _strip_wands_negs(rec, self.wands)
        self.wands_negatives["new"][name] += rem
        self.contrastive_pairs.add(pair)
        self.rows["contrastive"].append(rec)
        return True

    def add_anchor(self, rid: str, text: str, source: str, role: str) -> bool:
        if self._check_wands(text, "anchors") or not _is_clean(text, self.index, lo=15, hi=1500):
            return False
        if (dig := _digest(text)) in self.anchor_texts:
            return False
        self.anchor_texts.add(dig)
        self.rows["anchors"].append({"id": rid, "text": text, "source": source, "role": role})
        return True


def _add_mrtydi(
    builder: _V4Builder, path: Path, lang: str, *, seed: int, max_docs: int
) -> tuple[_Pool, _Pool]:
    is_bn = lang == "bn"
    cands: list[tuple[bytes, str, str, str | None]] = []
    anc_pool, q_anc_pool = [], []
    src = f"mrtydi-{lang}-train"
    doc_src = "mrtydi-bn-train-docs" if is_bn else src

    for row_idx, row in enumerate(iter_jsonl_or_gz(path)):
        qid, query = str(row["query_id"]), normalized(row["query"])
        if (
            not query
            or builder.index.match(query) is not None
            or (not is_bn and builder.hits_wands(query))
        ):
            builder.excluded[f"mrtydi_{lang}_query"] += 1
            continue
        pos_items, negs = [], []
        for field, is_pos in (("positive_passages", True), ("negative_passages", False)):
            for p in row.get(field, ()):
                docid = str(p["docid"])
                art = docid.strip().partition("#")[0] if is_bn else None
                body = normalized(p.get("text") or p.get("contents"))
                text = format_doc_text(p.get("title"), body)
                if not _is_clean(text, builder.index, lo=40, hi=1800, art=art, raw_body=body):
                    continue
                tag = "pos" if is_pos else "neg"
                cands.append(
                    (hash_key(seed, f"{lang}:{tag}:{docid}"), f"mrtydi-{lang}:{docid}", text, art)
                )
                if is_pos:
                    pos_items.append((art, text))
                    if not is_bn:
                        anc_pool.append(
                            (hash_key(seed + 1, f"en:anc:{docid}"), f"mrtydi-en:{docid}", text)
                        )
                elif len(negs) < 4:
                    negs.append(text)
        if not is_bn or pos_items:
            q_salt = seed + (2 if is_bn else 6)
            q_anc_pool.append(
                (hash_key(q_salt, f"{lang}:q:{qid}"), f"mrtydi-{lang}-q:{qid}", query)
            )
        if is_bn and pos_items:
            style = STYLES[row_idx % len(STYLES)]
            builder.add_parallel(
                f"mrtydi-bn-q:{qid}:{style}",
                query,
                style,
                "mrtydi-bn-query-synth",
                row_idx,
                min_chars=12,
            )
        for idx, (art, pos) in enumerate(pos_items):
            base = {
                "positive": pos,
                "negatives": negs,
                "source": src,
                **({"article_id": art} if art else {}),
            }
            rid_tag = f"native:{idx}" if is_bn else f"p{idx}"
            builder.add_contrastive(
                {"id": f"{src}:{qid}:{rid_tag}", "query": query, "lang": lang, **base}
            )
            if is_bn:
                for s_idx, v_style in enumerate(STYLES[:2]):
                    synth = romanize(query, v_style, row_idx + s_idx)
                    if synth and builder.index.match(synth) is None:
                        builder.add_contrastive(
                            {
                                "id": f"{src}:{qid}:{v_style}:{idx}",
                                "query": synth,
                                "lang": "banglish",
                                **base,
                            }
                        )

    _take_top(
        cands, max_docs, lambda _, item: builder.add_distill(item[1], item[2], doc_src, art=item[3])
    )
    return anc_pool, q_anc_pool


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
    wands_docs = sources_dir / "wands-en" / "documents.jsonl"
    wands_digests = load_wands_exact(sources_dir)
    wands_docs_sha = sha256_file(wands_docs) if wands_docs.is_file() else None
    builder = _V4Builder(parent, index, wands_digests)

    en_anc, en_q_anc = _add_mrtydi(
        builder, mrtydi_en_path, "en", seed=seed, max_docs=max_mrtydi_en_docs
    )
    _, bn_q_anc = _add_mrtydi(builder, mrtydi_bn_path, "bn", seed=seed, max_docs=max_mrtydi_bn_docs)

    def add_par(pool: _Pool, limit: int, prefix: str, src: str) -> None:
        _take_top(
            pool,
            limit,
            lambda i, x: builder.add_parallel(
                f"{prefix}:{x[1]}", x[2], STYLES[i % len(STYLES)], src, i
            ),
        )

    ecom_p = sources_dir / "ecomreviews-bd" / "reviews.jsonl"
    if ecom_p.is_file() and (max_ecom_bn_docs > 0 or max_ecom_parallel > 0):
        ecom_pool = [
            (hash_key(seed, f"ecom:{r['id']}"), str(r["id"]), normalized(r["text"]))
            for r in iter_jsonl(ecom_p)
            if r.get("script") == "bengali" and BENGALI_RE.search(str(r.get("text", "")))
        ]
        _take_top(
            ecom_pool,
            max_ecom_bn_docs,
            lambda _, x: builder.add_distill(f"ecom-bn:{x[1]}", x[2], "ecomreviews-bd-bn"),
        )
        add_par(ecom_pool, max_ecom_parallel, "ecom-par", "ecomreviews-bd-synth")

    add_par(
        [
            (hash_key(seed + 3, r["id"]), r["id"], r["text"])
            for r in builder.rows["distill"]
            if r.get("source") == "miracl-bn-corpus" and 80 <= len(r["text"].strip()) <= 650
        ],
        max_miracl_parallel,
        "miracl-long",
        "miracl-bn-long-synth",
    )
    if (
        openslr_p := sources_dir / "openslr53-bn" / "transcripts.jsonl"
    ).is_file() and max_openslr_parallel > 0:
        add_par(
            [
                (hash_key(seed + 4, str(r["id"])), str(r["id"]), normalized(r["text"]))
                for r in iter_jsonl(openslr_p)
                if 25 <= len(str(r.get("text", "")).strip()) <= 350
            ],
            max_openslr_parallel,
            "openslr-par",
            "openslr53-bn-synth",
        )

    bn_anc = [
        (hash_key(seed + 5, r["id"]), r["id"], r["text"])
        for r in builder.rows["distill"]
        if r.get("source") == "miracl-bn-corpus"
    ]
    for pool, limit, prefix, src, role in (
        (bn_anc, max_bn_anchors, "anc-bn", "miracl-bn-corpus", "passage"),
        (bn_q_anc, max_bn_query_anchors, "anc-bnq", "mrtydi-bn-train", "query"),
        (en_anc, max_en_anchors, "anc-en", "mrtydi-en-train", "passage"),
        (en_q_anc, max_en_query_anchors, "anc-enq", "mrtydi-en-train", "query"),
    ):
        _take_top(
            pool,
            limit,
            lambda _, x, p=prefix, s=src, r=role: builder.add_anchor(f"{p}:{x[1]}", x[2], s, r),
        )

    for kind, rows in builder.rows.items():
        if left := sum(
            1
            for r in rows
            if _row_hits_wands(r, wands_digests) or _strip_wands_negs(r, wands_digests)[1]
        ):
            raise ValueError(f"{INPUTS[kind][0]}: {left} WANDS rows remain after filtering")

    mrtydi_sha = {
        MRTYDI_BN_TRAIN: sha256_file(mrtydi_bn_path),
        MRTYDI_EN_TRAIN: sha256_file(mrtydi_en_path),
    }

    def make_manifest(files_meta: dict[str, Any]) -> dict[str, Any]:
        mrtydi_m = output.parent / MRTYDI_MANIFEST_DIR / "manifest.json"
        write_manifest(
            mrtydi_m,
            {
                "license": MRTYDI_LICENSE,
                "repo": MRTYDI_REPO,
                "revision": MRTYDI_REV,
                "files": {n: {"sha256": s} for n, s in sorted(mrtydi_sha.items())},
            },
        )
        mref = manifest_ref(mrtydi_m, root)
        licenses = dict(parent_manifest["source_licenses"])
        for lbl, rfile in (
            ("mrtydi-en-train", MRTYDI_EN_TRAIN),
            ("mrtydi-bn-train", MRTYDI_BN_TRAIN),
            ("mrtydi-bn-train-docs", MRTYDI_BN_TRAIN),
            ("mrtydi-bn-query-synth", MRTYDI_BN_TRAIN),
        ):
            licenses[lbl] = {
                **mref,
                "repo": MRTYDI_REPO,
                "revision": MRTYDI_REV,
                "file": rfile,
                "file_sha256": mrtydi_sha[rfile],
            }
        licenses["miracl-bn-long-synth"] = manifest_ref(
            sources_dir / "miracl-bn-corpus" / "manifest.json", root
        )
        if (em := sources_dir / "ecomreviews-bd" / "manifest.json").is_file():
            licenses["ecomreviews-bd-bn"] = licenses["ecomreviews-bd-synth"] = manifest_ref(
                em, root
            )
        if (om := sources_dir / "openslr53-bn" / "manifest.json").is_file():
            licenses["openslr53-bn-synth"] = manifest_ref(om, root)
        return {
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
                "wands_documents_count": len(wands_digests),
                "wands_documents_sha256": wands_docs_sha,
                "removed_parent_rows_by_file": builder.wands_rows["parent"],
                "removed_new_rows_by_file": builder.wands_rows["new"],
                "removed_parent_negatives_by_file": builder.wands_negatives["parent"],
                "removed_new_negatives_by_file": builder.wands_negatives["new"],
            },
            "files": files_meta,
            "parent_rows_removed_by_current_eval_index": builder.parent_removed,
            "source_licenses": prune_source_licenses(files_meta, licenses),
            "excluded": dict(sorted(builder.excluded.items())),
        }

    return finalize_prepared_dir(
        output, builder.rows, index, make_manifest, root=root, label="v4", prefix=".build-v4-"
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

    from huggingface_hub import hf_hub_download

    bn = Path(
        hf_hub_download(MRTYDI_REPO, MRTYDI_BN_TRAIN, repo_type="dataset", revision=MRTYDI_REV)
    )
    en = Path(
        hf_hub_download(MRTYDI_REPO, MRTYDI_EN_TRAIN, repo_type="dataset", revision=MRTYDI_REV)
    )
    index = load_eval_index_with_wands(args.sources_dir, args.wands_eval_queries)
    manifest = build_v4_dataset(
        args.parent,
        args.output,
        index,
        sources_dir=args.sources_dir,
        mrtydi_bn_path=bn,
        mrtydi_en_path=en,
        seed=args.seed,
    )
    print(json.dumps(manifest["files"], indent=2))
    print(f"Wrote {args.output} (eval_items={manifest['eval_items']}, 0 leakage verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
