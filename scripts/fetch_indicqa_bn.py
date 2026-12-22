#!/usr/bin/env python3
"""Fetch and stage positive-answer IndicQA Bengali retrieval judgments."""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (  # noqa: E402
    DATA_SOURCES,
    hf_input_entry,
    normalized,
    read_json,
    sha256_file,
    write_jsonl,
    write_manifest,
)

REPO_ID = "ai4bharat/IndicQA"
REVISION = "d7e91454f5c8a85b82e2549453521a2b7a185c44"
CARD_FILENAME = "README.md"
DATA_FILENAME = "data/indicqa.bn.json"
CARD_SHA256 = "384a9d2d2ef7e2a17dc6ed5665a486c7544e6ad586a45d766aefc634fefa2f3f"


def parse_records(
    raw: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, object]]]:
    source = read_json(raw)
    if not isinstance(source, dict) or not isinstance(source.get("data"), list):
        raise ValueError("IndicQA: data must be a list")
    documents, queries, qrels = [], [], []
    doc_ids: dict[str, str] = {}
    q_texts: dict[str, str] = {}
    seen_qrels: set[tuple[str, str]] = set()
    for a_i, article in enumerate(source["data"]):
        if not isinstance(article, dict) or not isinstance(article.get("paragraphs"), list):
            raise ValueError(f"IndicQA data[{a_i}]: invalid paragraphs")
        for p_i, para in enumerate(article["paragraphs"]):
            loc = f"IndicQA data[{a_i}].paragraphs[{p_i}]"
            if (
                not isinstance(para, dict)
                or not isinstance(para.get("context"), str)
                or not isinstance(para.get("qas"), list)
            ):
                raise ValueError(f"{loc}: invalid paragraph")
            context = normalized(para["context"])
            for q_i, qa in enumerate(para["qas"]):
                qloc = f"{loc}.qas[{q_i}]"
                if (
                    not isinstance(qa, dict)
                    or isinstance(raw_id := qa.get("id"), bool)
                    or not isinstance(raw_id, (int, str))
                ):
                    raise ValueError(f"{qloc}: invalid qa or id")
                answers = qa.get("answers")
                if (
                    not isinstance(qa.get("question"), str)
                    or not isinstance(answers, list)
                    or not all(
                        isinstance(a, dict) and isinstance(a.get("text"), str) for a in answers
                    )
                ):
                    raise ValueError(f"{qloc}: invalid question or answers")
                if not any(normalized(a["text"]) for a in answers):
                    continue
                question = normalized(qa["question"])
                if not context or not question:
                    raise ValueError(f"{qloc}: answerable question has blank context or question")
                qid = f"indicqa-bn-q-{raw_id}"
                if q_texts.get(qid, question) != question:
                    raise ValueError(f"{qloc}: conflicting question text for id {raw_id!r}")
                if qid not in q_texts:
                    q_texts[qid] = question
                    queries.append({"id": qid, "text": question})
                if (did := doc_ids.get(context)) is None:
                    did = doc_ids[context] = f"indicqa-bn-doc-{len(documents) + 1:06d}"
                    documents.append({"id": did, "text": context})
                if (qid, did) not in seen_qrels:
                    seen_qrels.add((qid, did))
                    qrels.append({"query_id": qid, "document_id": did, "grade": 1})
    if not (documents and queries and qrels):
        raise ValueError("IndicQA parsing produced an empty required output")
    return documents, queries, qrels


def stage(raw: Path, card: Path, sources: Path) -> None:
    if (card_sha := sha256_file(card)) != CARD_SHA256:
        raise ValueError(f"Unexpected IndicQA README SHA-256: {card_sha}")
    documents, queries, qrels = parse_records(raw)
    directory = sources / "indicqa-bn-eval"
    write_manifest(
        directory / "manifest.json",
        {
            "source": "IndicQA Bengali (indicqa.bn)",
            "source_url": f"https://huggingface.co/datasets/{REPO_ID}",
            "license": "CC-BY-4.0",
            "attribution": "AI4Bharat, IndicQA Bengali (indicqa.bn).",
            "license_url": f"https://huggingface.co/datasets/{REPO_ID}/raw/{REVISION}/{CARD_FILENAME}",
            "use": "Held-out evaluation only. Never train or distill.",
            "split": "indicqa.bn",
            "grade_scale": [1],
            "inputs": [
                hf_input_entry(REPO_ID, REVISION, DATA_FILENAME, sha256_file(raw)),
                hf_input_entry(REPO_ID, REVISION, CARD_FILENAME, card_sha),
            ],
            "limitations": ["QA rows without a nonblank answer were excluded."],
            "files": {
                "documents.jsonl": write_jsonl(directory / "documents.jsonl", documents),
                "queries.jsonl": write_jsonl(directory / "queries.jsonl", queries),
                "qrels.jsonl": write_jsonl(directory / "qrels.jsonl", qrels),
            },
        },
    )
    print(
        f"Staged indicqa-bn-eval: {len(documents)} docs, {len(queries)} queries, {len(qrels)} qrels"
    )


def main() -> int:
    try:
        card = Path(hf_hub_download(REPO_ID, CARD_FILENAME, repo_type="dataset", revision=REVISION))
        raw = Path(hf_hub_download(REPO_ID, DATA_FILENAME, repo_type="dataset", revision=REVISION))
        stage(raw, card, DATA_SOURCES)
    except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
        print(f"Failed indicqa-bn-eval: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
