from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from scripts.common import sha256_file, write_jsonl, write_manifest
from scripts.eval_retrieval import EncoderStats
from scripts.sanitize_training_inputs import INPUTS


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def stage_source(
    path: Path,
    files: dict[str, list[dict[str, Any]]],
    *,
    license_name: str = "Apache-2.0",
    extra: dict[str, Any] | None = None,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    file_meta = {name: write_jsonl(path / name, rows) for name, rows in files.items()}
    manifest: dict[str, Any] = {
        "source": path.name,
        "source_url": "https://example.org/dataset",
        "license": license_name,
        "use": "Unit test fixture",
        "inputs": [{"url": "https://example.org/data.jsonl", "sha256": "0" * 64}],
        "files": file_meta,
        **(extra or {}),
    }
    mpath = path / "manifest.json"
    write_manifest(mpath, manifest)
    return mpath


def stage_retrieval(
    path: Path,
    *,
    docs: list[tuple[str, str]] | None = None,
    queries: list[tuple[str, str]] | None = None,
    queries_latn: list[tuple[str, str]] | None = None,
    qrels: list[tuple[str, str, int]] | None = None,
    license_name: str = "Apache-2.0",
    extra: dict[str, Any] | None = None,
) -> Path:
    files: dict[str, list[dict[str, Any]]] = {}
    if docs is not None:
        files["documents.jsonl"] = [{"id": i, "text": t} for i, t in docs]
    if queries is not None:
        files["queries.jsonl"] = [{"id": i, "text": t} for i, t in queries]
    if queries_latn is not None:
        files["queries_latn.jsonl"] = [{"id": i, "text": t} for i, t in queries_latn]
    if qrels is not None:
        files["qrels.jsonl"] = [{"query_id": q, "document_id": d, "grade": g} for q, d, g in qrels]
    return stage_source(path, files, license_name=license_name, extra=extra)


def cli_args(**kwargs: Any) -> list[str]:
    """Convert keyword arguments into flat CLI argv flags (lists repeat, True is flag-only)."""
    out: list[str] = []
    for key, val in kwargs.items():
        if val is None or val is False:
            continue
        flag = "--" + key.replace("_", "-")
        if val is True:
            out.append(flag)
        elif isinstance(val, (list, tuple)):
            for item in val:
                out.extend((flag, str(item)))
        else:
            out.extend((flag, str(val)))
    return out


def c_row(
    rid: str,
    query: str,
    positive: str,
    negatives: list[str] | tuple[str, ...] = (),
    *,
    lang: str = "bn",
    source: str = "s",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": rid,
        "query": query,
        "positive": positive,
        "negatives": list(negatives),
        "lang": lang,
        "source": source,
        **extra,
    }


def make_prepared_parent(
    parent: Path,
    rows: dict[str, list[dict[str, Any]]],
    source_licenses: dict[str, dict[str, Any]],
    *,
    allowed_licenses: tuple[str, ...] | list[str] = (
        "Apache-2.0",
        "MIT",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "CC0-1.0",
    ),
    extra: dict[str, Any] | None = None,
) -> Path:
    files = {}
    for kind, (name, _) in INPUTS.items():
        meta = write_jsonl(parent / name, rows[kind])
        files[name] = {**meta, "retained_sources": dict(Counter(r["source"] for r in rows[kind]))}
    write_manifest(
        parent / "manifest.json",
        {
            "allowed_licenses": list(allowed_licenses),
            "files": files,
            "source_licenses": source_licenses,
            **(extra or {}),
        },
    )
    return parent


def manifest_entry(manifest_path: Path, license_name: str) -> dict[str, str]:
    return {
        "license": license_name,
        "manifest": str(manifest_path),
        "sha256": sha256_file(manifest_path),
    }


def encoder_stats(device: str = "cpu", dtype: str = "fp32", max_length: int = 128) -> EncoderStats:
    return {
        "model_revision": None,
        "device": device,
        "dtype": dtype,
        "max_length": max_length,
        "total_params": 12,
        "embedding_params": 8,
        "model_size_bytes": 1_250_000,
    }


def save_tiny_roberta(path: Path, hidden: int = 32, heads: int = 4) -> tuple[Any, Any]:
    import transformers

    from banglatok_embed.student import export_student_hf_tokenizer

    export_student_hf_tokenizer(path)
    tok = transformers.AutoTokenizer.from_pretrained(path)
    model = transformers.RobertaModel(
        transformers.RobertaConfig(
            vocab_size=27_776,
            hidden_size=hidden,
            num_hidden_layers=1,
            num_attention_heads=heads,
            intermediate_size=4 * hidden,
            max_position_embeddings=514,
            type_vocab_size=1,
            pad_token_id=0,
            bos_token_id=2,
            eos_token_id=3,
        ),
        add_pooling_layer=False,
    )
    model.config.mask_token_id = 27_760
    model.save_pretrained(path)
    return model, tok


def dict_embedder(vectors: dict[str, list[float]]):
    return lambda texts: np.array([vectors[t] for t in texts], dtype=np.float32)


def install_fake_wandb(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    runs: list[Any] = []

    class FakeRun:
        url = "https://wandb.example/run"

        def __init__(self, **kwargs: Any):
            self.init, self.logs, self.summary, self.finished = kwargs, [], {}, False
            runs.append(self)

        def log(self, values: dict[str, Any], **kwargs: Any) -> None:
            self.logs.append((kwargs.get("step"), values))

        def finish(self) -> None:
            self.finished = True

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=FakeRun))
    return runs


@pytest.fixture
def block_wandb_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)


@pytest.fixture
def single_thread_torch():
    torch = pytest.importorskip("torch")
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(old)
