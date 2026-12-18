#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import re
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

REPO = "amazon-science/esci-data"
REVISION = "7916cdf6ab75a462e77f20ab40428a10923998d5"
LICENSE = "Apache-2.0"
LICENSE_URL = f"https://github.com/{REPO}/blob/{REVISION}/LICENSE"
MEDIA_URL = f"https://media.githubusercontent.com/media/{REPO}/{REVISION}/shopping_queries_dataset"
FILES = {
    "shopping_queries_dataset_examples.parquet": (
        "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a"
    ),
    "shopping_queries_dataset_products.parquet": (
        "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265"
    ),
}
RAW_DIR = DATA_DIR / "raw" / "esci-data" / REVISION
OUTPUT_DIR = DATA_SOURCES / "esci-en"
LOCALE = "us"
MAX_PRODUCT_CHARS = 2400
GRADES = {"E": 3, "S": 2, "C": 1, "I": 0}
TAG_RE = re.compile(r"<[^>]+>")
LETTER_RE = re.compile(r"[^\W\d_]")


def is_english(text: str) -> bool:
    letters = LETTER_RE.findall(text)
    if not letters:
        return False
    return sum(ch.isascii() for ch in letters) >= 0.95 * len(letters)


def _cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:|-")


def _clean_html(text: str | None) -> str:
    return normalized(TAG_RE.sub(" ", html.unescape(text or "")))


def product_text(
    title: str | None,
    brand: str | None,
    bullets: str | None,
    description: str | None,
    max_chars: int = MAX_PRODUCT_CHARS,
) -> str:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    title = normalized(title)
    if not title:
        return ""
    parts = [f"Title: {title}"]
    brand = normalized(brand)
    if brand:
        parts.append(f"Brand: {brand}")
    bullet_lines = list(
        dict.fromkeys(b for line in (bullets or "").splitlines() if (b := _clean_html(line)))
    )
    if bullet_lines:
        parts.append(f"Details: {'; '.join(bullet_lines)}")
    desc = _clean_html(description)
    if (
        desc
        and desc not in bullet_lines
        and desc != "; ".join(bullet_lines)
        and desc != " ".join(bullet_lines)
    ):
        parts.append(f"Description: {desc}")
    return _cap(" | ".join(parts), max_chars)


def download(name: str, sha256: str) -> Path:
    path = RAW_DIR / name
    if not path.is_file() or sha256_file(path) != sha256:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{MEDIA_URL}/{name}", part)
        actual = sha256_file(part)
        if actual != sha256:
            part.unlink(missing_ok=True)
            raise ValueError(f"{path}: sha256 {actual} != pinned {sha256}")
        part.rename(path)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage Amazon ESCI (US English) source files.")
    parser.add_argument(
        "--max-product-chars",
        type=int,
        default=MAX_PRODUCT_CHARS,
        help=f"maximum characters per formatted product text (default: {MAX_PRODUCT_CHARS})",
    )
    args = parser.parse_args(argv)
    if args.max_product_chars <= 0:
        parser.error("--max-product-chars must be positive")

    paths = {name: download(name, sha) for name, sha in FILES.items()}

    examples = pq.read_table(
        paths["shopping_queries_dataset_examples.parquet"],
        columns=["query_id", "query", "product_id", "esci_label", "split"],
        filters=[("product_locale", "=", LOCALE), ("large_version", "=", 1)],
    ).to_pydict()
    judged_products = set(examples["product_id"])

    products: dict[str, str] = {}
    product_file = pq.ParquetFile(paths["shopping_queries_dataset_products.parquet"])
    columns = [
        "product_id",
        "product_title",
        "product_brand",
        "product_bullet_point",
        "product_description",
        "product_locale",
    ]
    for batch in product_file.iter_batches(batch_size=50_000, columns=columns):
        cols = batch.to_pydict()
        for pid, title, brand, bullets, desc, locale in zip(
            *(cols[c] for c in columns), strict=True
        ):
            if locale != LOCALE or pid not in judged_products:
                continue
            text = product_text(title, brand, bullets, desc, max_chars=args.max_product_chars)
            if text and is_english(text):
                products[pid] = text

    queries: dict[str, dict[str, str]] = {}
    qrels: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for qid, query, pid, label, split in zip(
        examples["query_id"],
        examples["query"],
        examples["product_id"],
        examples["esci_label"],
        examples["split"],
        strict=True,
    ):
        qid = str(qid)
        text = normalized(query)
        if pid not in products or not text or not is_english(text) or (qid, pid) in seen_pairs:
            continue
        seen_pairs.add((qid, pid))
        queries.setdefault(qid, {"id": qid, "text": text, "split": split})
        qrels.append({"query_id": qid, "document_id": pid, "label": label, "grade": GRADES[label]})

    used = {row["document_id"] for row in qrels}
    documents = [{"id": pid, "text": products[pid]} for pid in sorted(used)]
    query_rows = sorted(queries.values(), key=lambda r: int(r["id"]))
    qrels.sort(key=lambda r: (int(str(r["query_id"])), str(r["document_id"])))

    files = {
        "queries.jsonl": write_jsonl(OUTPUT_DIR / "queries.jsonl", query_rows),
        "documents.jsonl": write_jsonl(OUTPUT_DIR / "documents.jsonl", documents),
        "qrels.jsonl": write_jsonl(OUTPUT_DIR / "qrels.jsonl", qrels),
    }
    manifest = {
        "source": "Amazon Shopping Queries Dataset (ESCI), US locale",
        "source_url": f"https://github.com/{REPO}",
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "attribution": (
            "Reddy et al., Shopping Queries Dataset: A Large-Scale ESCI Benchmark for "
            "Improving Product Search, arXiv:2206.06588, 2022."
        ),
        "use": (
            "English product-search contrastive training, distillation text, and anchors. "
            "Not an evaluation set in this repo."
        ),
        "language": "English",
        "locale": LOCALE,
        "split": "train+test of the upstream large_version (both used for training only)",
        "grade_scale": sorted(GRADES.values()),
        "label_grades": GRADES,
        "max_product_chars": args.max_product_chars,
        "product_text": (
            "'Title: <title> | Brand: <brand> | Details: <bullets> | Description: <description>', "
            f"capped at {args.max_product_chars} chars"
        ),
        "inputs": [
            {
                "url": f"{MEDIA_URL}/{name}",
                "revision": REVISION,
                "sha256": sha,
                "bytes": paths[name].stat().st_size,
            }
            for name, sha in FILES.items()
        ],
        "filters": [
            f"product_locale == {LOCALE!r} and large_version == 1",
            "query and product text >= 95% ASCII letters",
            "products without a title dropped",
        ],
        "files": files,
    }
    write_manifest(OUTPUT_DIR / "manifest.json", manifest)
    labels: dict[str, int] = {}
    for row in qrels:
        labels[str(row["label"])] = labels.get(str(row["label"]), 0) + 1
    print(
        f"Staged esci-en: {len(query_rows)} queries, {len(documents)} products, "
        f"{len(qrels)} qrels {labels}"
    )


if __name__ == "__main__":
    main()
