#!/usr/bin/env python3
"""Fetch and stage positive-answer IndicQA Bengali retrieval judgments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import (  # noqa: E402
    DATA_SOURCES,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

REPO_ID = "ai4bharat/IndicQA"
REVISION = "d7e91454f5c8a85b82e2549453521a2b7a185c44"
CARD_FILENAME = "README.md"
DATA_FILENAME = "data/indicqa.bn.json"
CARD_SHA256 = "384a9d2d2ef7e2a17dc6ed5665a486c7544e6ad586a45d766aefc634fefa2f3f"
SOURCE_URL = "https://huggingface.co/datasets/ai4bharat/IndicQA"
ATTRIBUTION = "AI4Bharat, IndicQA Bengali (indicqa.bn)."


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def _input(filename: str, path: Path) -> dict[str, str]:
    return {
        "url": f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{filename}",
        "revision": REVISION,
        "sha256": sha256_file(path),
    }


def parse_records(
    raw: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, object]]]:
    """Parse answerable QA rows, deduplicating contexts, queries, and judgments."""
    source = json.loads(raw.read_text(encoding="utf-8"))
    _require(
        isinstance(source, dict) and isinstance(source.get("data"), list),
        "IndicQA: data must be a list",
    )
    documents: list[dict[str, str]] = []
    queries: list[dict[str, str]] = []
    qrels: list[dict[str, object]] = []
    document_ids: dict[str, str] = {}
    query_texts: dict[str, str] = {}
    judgment_keys: set[tuple[str, str]] = set()
    for article_index, article in enumerate(source["data"]):
        _require(
            isinstance(article, dict) and isinstance(article.get("paragraphs"), list),
            f"IndicQA data[{article_index}]: invalid paragraphs",
        )
        for paragraph_index, paragraph in enumerate(article["paragraphs"]):
            location = f"IndicQA data[{article_index}].paragraphs[{paragraph_index}]"
            _require(isinstance(paragraph, dict), f"{location}: expected object")
            _require(
                isinstance(paragraph.get("context"), str),
                f"{location}: missing or invalid context",
            )
            context = normalized(paragraph["context"])
            _require(
                isinstance(paragraph.get("qas"), list),
                f"{location}: qas must be a list",
            )
            for question_index, qa in enumerate(paragraph["qas"]):
                qloc = f"{location}.qas[{question_index}]"
                _require(isinstance(qa, dict), f"{qloc}: expected object")
                raw_id = qa.get("id")
                _require(
                    isinstance(raw_id, (int, str)) and not isinstance(raw_id, bool),
                    f"{qloc}: invalid id",
                )
                query_id = f"indicqa-bn-q-{raw_id}"
                _require(
                    isinstance(qa.get("question"), str),
                    f"{qloc}: missing or invalid question",
                )
                question = normalized(qa["question"])
                answers = qa.get("answers")
                _require(isinstance(answers, list), f"{qloc}: answers must be a list")
                _require(
                    all(
                        isinstance(answer, dict) and isinstance(answer.get("text"), str)
                        for answer in answers
                    ),
                    f"{qloc}: invalid answer",
                )
                if not any(normalized(answer["text"]) for answer in answers):
                    continue
                _require(bool(context), f"{qloc}: answerable question has blank context")
                _require(bool(question), f"{qloc}: answerable question has blank question")

                old_question = query_texts.get(query_id)
                if old_question is not None and old_question != question:
                    raise ValueError(f"{qloc}: conflicting question text for id {raw_id!r}")
                if old_question is None:
                    query_texts[query_id] = question
                    queries.append({"id": query_id, "text": question})
                document_id = document_ids.get(context)
                if document_id is None:
                    document_id = f"indicqa-bn-doc-{len(documents) + 1:06d}"
                    document_ids[context] = document_id
                    documents.append({"id": document_id, "text": context})
                judgment = (query_id, document_id)
                if judgment not in judgment_keys:
                    judgment_keys.add(judgment)
                    qrels.append({"query_id": query_id, "document_id": document_id, "grade": 1})
    _require(
        bool(documents and queries and qrels), "IndicQA parsing produced an empty required output"
    )
    return documents, queries, qrels


def stage(raw: Path, card: Path, sources: Path) -> None:
    """Stage Bengali IndicQA with positive judgments only."""
    card_digest = sha256_file(card)
    _require(card_digest == CARD_SHA256, f"Unexpected IndicQA README SHA-256: {card_digest}")
    documents, queries, qrels = parse_records(raw)
    directory = sources / "indicqa-bn-eval"
    files = {
        "documents.jsonl": write_jsonl(directory / "documents.jsonl", documents),
        "queries.jsonl": write_jsonl(directory / "queries.jsonl", queries),
        "qrels.jsonl": write_jsonl(directory / "qrels.jsonl", qrels),
    }
    manifest = {
        "source": "IndicQA Bengali (indicqa.bn)",
        "source_url": SOURCE_URL,
        "license": "CC-BY-4.0",
        "attribution": ATTRIBUTION,
        "license_url": (
            f"https://huggingface.co/datasets/{REPO_ID}/raw/{REVISION}/{CARD_FILENAME}"
        ),
        "use": (
            "Held-out evaluation only (Tier 3 native Bengali retrieval). Never train or distill."
        ),
        "split": "indicqa.bn",
        "grade_scale": [1],
        "inputs": [_input(DATA_FILENAME, raw), _input(CARD_FILENAME, card)],
        "limitations": ["QA rows without a nonblank answer were excluded."],
        "files": files,
    }
    write_manifest(directory / "manifest.json", manifest)
    print(
        f"Staged indicqa-bn-eval: {len(documents)} docs, {len(queries)} queries, {len(qrels)} qrels"
    )


def main() -> None:
    try:
        card = Path(hf_hub_download(REPO_ID, CARD_FILENAME, repo_type="dataset", revision=REVISION))
        if sha256_file(card) != CARD_SHA256:
            raise ValueError(
                "Pinned IndicQA README license metadata did not match the reviewed card"
            )
        raw = Path(hf_hub_download(REPO_ID, DATA_FILENAME, repo_type="dataset", revision=REVISION))
        stage(raw, card, DATA_SOURCES)
    except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
        print(f"Skipped indicqa-bn-eval: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
