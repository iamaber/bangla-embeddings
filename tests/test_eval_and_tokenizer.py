from __future__ import annotations

import hashlib
import json
import sys
from math import log2
from pathlib import Path
from types import SimpleNamespace

import banglatok
import numpy as np
import pytest

from scripts import bench_latency, benchmark_suite
from scripts.common import write_jsonl, write_manifest
from scripts.eval_retrieval import (
    DEFAULT_MODEL,
    EncoderStats,
    RetrievalDataset,
    chunked_top_k,
    evaluate_dataset,
    load_dataset,
    load_encoder,
    resolve_model_selection,
)
from scripts.metrics import evaluate_rankings, mrr_at_k, ndcg_at_k, recall_at_k
from scripts.verify_tokenizer import main as tokenizer_main
from scripts.verify_tokenizer import verify_tokenizer


def test_perfect_and_reversed_rankings() -> None:
    grades = {"d2": 2, "d1": 1, "d0": 0}
    perfect = ["d2", "d1", "d0"]
    assert recall_at_k(perfect, grades) == 1
    assert ndcg_at_k(perfect, grades) == 1
    assert mrr_at_k(perfect, grades) == 1

    reversed_ranking = perfect[::-1]
    assert recall_at_k(reversed_ranking, grades, k=2) == 0.5
    assert ndcg_at_k(reversed_ranking, grades, k=2) == pytest.approx(
        (1 / log2(3)) / (3 + 1 / log2(3))
    )
    assert mrr_at_k(reversed_ranking, grades, k=2) == 0.5
    assert mrr_at_k(reversed_ranking, grades, k=1) == 0


def test_binary_grades_and_unjudged_or_duplicate_hits() -> None:
    grades = {"yes": 1, "also yes": 1, "no": 0}
    ranking = ["unjudged", "yes", "yes", "no", "also yes"]
    assert recall_at_k(ranking, grades, k=4) == 0.5
    assert ndcg_at_k(ranking, grades, k=4) == pytest.approx((1 / log2(3)) / (1 + 1 / log2(3)))
    assert mrr_at_k(ranking, grades, k=4) == 0.5


def test_skip_no_positives_but_count_missing_rankings() -> None:
    assert evaluate_rankings(
        {"hit": ["d1"], "no positives": ["d0"], "unjudged": ["d0"]},
        {"hit": {"d1": 1}, "no positives": {"d0": 0}, "missing ranking": {"d1": 1}},
    ) == {
        "recall@10": 0.5,
        "ndcg@10": 0.5,
        "mrr@10": 0.5,
        "num_queries": 2,
        "num_skipped_no_positive": 2,
    }
    assert evaluate_rankings({"q": ["d"]}, {"q": {"d": 0}}, k=1) == {
        "recall@1": 0.0,
        "ndcg@1": 0.0,
        "mrr@1": 0.0,
        "num_queries": 0,
        "num_skipped_no_positive": 1,
    }


def test_pypi_tokenizer_artifacts_and_vocab() -> None:
    assert verify_tokenizer() == {
        "bn-bpe-28k.bntok": "508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd",
    }
    with banglatok.Tokenizer.from_pretrained("bn-bpe-28k") as tokenizer:
        assert tokenizer.vocab_size == 27_760


def test_default_model_and_resolve_model_selection(tmp_path: Path) -> None:
    assert DEFAULT_MODEL == "iamaber/banglatok-embed-base"
    assert resolve_model_selection(DEFAULT_MODEL) == (
        "iamaber/banglatok-embed-base",
        "iamaber/banglatok-embed-base",
    )
    local_dir = tmp_path / "local-checkpoint"
    local_dir.mkdir()
    assert resolve_model_selection(str(local_dir)) == (
        str(local_dir.resolve()),
        "local-checkpoint",
    )


def test_export_hf_prints_artifact_hashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "export"
    tokenizer_main(["--export-hf", str(output)])
    stdout = capsys.readouterr().out
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = output / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert f"{digest}  {path}" in stdout.splitlines()


def test_vocab_transplant_preserves_pinned_token_boundaries(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import Unigram
    from tokenizers.pre_tokenizers import Metaspace, Sequence, WhitespaceSplit

    from banglatok_embed.student import (
        export_student_hf_tokenizer,
        init_student_from_pretrained,
    )

    export_student_hf_tokenizer(tmp_path)
    student_tokenizer = transformers.AutoTokenizer.from_pretrained(tmp_path)
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "the", "▁the", "a", "▁a", "▁"]
    ids = {token: index for index, token in enumerate(tokens)}
    backend = Tokenizer(Unigram([(token, 0.0) for token in tokens], unk_id=ids["<unk>"]))
    backend.pre_tokenizer = Sequence([WhitespaceSplit(), Metaspace()])
    source_tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        mask_token="<mask>",
    )
    dims = dict(hidden_size=8, num_attention_heads=2, num_hidden_layers=1, intermediate_size=16)
    source = transformers.XLMRobertaModel(
        transformers.XLMRobertaConfig(vocab_size=len(tokens), pad_token_id=1, **dims),
        add_pooling_layer=False,
    )
    student = transformers.RobertaModel(
        transformers.RobertaConfig(
            vocab_size=27_776, pad_token_id=0, bos_token_id=2, eos_token_id=3, **dims
        ),
        add_pooling_layer=False,
    )
    student.config.mask_token_id = 27_760
    source_rows = source.embeddings.word_embeddings.weight.detach()
    source_rows.copy_(torch.arange(source_rows.numel()).reshape_as(source_rows))
    student_rows = student.embeddings.word_embeddings.weight.detach()
    invalid_bytes = student_tokenizer.convert_tokens_to_ids(
        [f"<0x{byte:02X}>" for byte in range(0x80, 0x100)]
    )
    initial_invalid_rows = -torch.arange(1, 129, dtype=student_rows.dtype)[:, None].expand(-1, 8)
    student_rows[invalid_bytes] = initial_invalid_rows

    source_tokenizer.pad_token = "<s>"
    with pytest.raises(ValueError):
        init_student_from_pretrained(student, student_tokenizer, source, source_tokenizer)
    source_tokenizer.pad_token = "<pad>"
    summary = init_student_from_pretrained(student, student_tokenizer, source, source_tokenizer)

    assert source_tokenizer.encode("the", add_special_tokens=False) == [ids["▁the"]]
    for student_piece, source_piece in {
        "the": "the",
        " the": "▁the",
        "a": "a",
        " a": "▁a",
        "<0x61>": "a",
        " ": "▁",
        "<0x20>": "▁",
        "<pad>": "<pad>",
        "<s>": "<s>",
        "</s>": "</s>",
        "<unk>": "<unk>",
        "<mask>": "<mask>",
    }.items():
        torch.testing.assert_close(
            student_rows[student_tokenizer.convert_tokens_to_ids(student_piece)],
            source_rows[ids[source_piece]],
        )
    torch.testing.assert_close(student_rows[invalid_bytes], initial_invalid_rows)
    torch.testing.assert_close(
        student_rows[student_tokenizer.convert_tokens_to_ids(" a movie")],
        (source_rows[ids["▁a"]] + source_rows[ids["▁"]]) / 2,
    )
    global_mean = source_rows.mean(dim=0)
    torch.testing.assert_close(
        student_rows[student_tokenizer.convert_tokens_to_ids("আমি")], global_mean
    )
    torch.testing.assert_close(student_rows[-1], global_mean)
    assert 0 < summary["matched_tokens"] < summary["total_regular_tokens"] - len(invalid_bytes)


def test_chunked_top_k_matches_dense_order() -> None:
    queries = np.array([[1, 0], [0, 1], [-1, -1], [0, 0]], dtype=np.float32)
    documents = np.array([[0, 1], [2, 2], [2, 1], [0, 1], [1, 0], [2, 2], [-1, 0]])
    dense = np.argsort(-(queries @ documents.T), axis=1, kind="stable")
    for k in (1, 2, 4, 10):
        for chunk_size in (1, 3, 5, 20):
            actual = chunked_top_k(queries, documents, k, chunk_size=chunk_size, query_chunk_size=2)
            np.testing.assert_array_equal(actual, dense[:, :k])
    assert chunked_top_k(queries, documents[:0]).shape == (len(queries), 0)


def test_load_and_evaluate_linked_corpus(tmp_path: Path) -> None:
    source = tmp_path / "eval"
    corpus = tmp_path / "corpus"
    doc_meta = write_jsonl(
        corpus / "documents.jsonl",
        [
            *({"id": f"d{i}", "text": "বিভ্রান্তিকর"} for i in range(10)),
            {"id": "high", "text": "সঠিক"},
            {"id": "partial", "text": "আংশিক"},
            {"id": "negative", "text": "অন্যান্য"},
        ],
    )
    write_manifest(corpus / "manifest.json", {"files": {"documents.jsonl": doc_meta}})
    query_meta = write_jsonl(
        source / "queries.jsonl", [{"id": qid, "text": "প্রশ্ন"} for qid in ("q1", "q2", "q3")]
    )
    alt_query_meta = write_jsonl(
        source / "queries_latn.jsonl", [{"id": qid, "text": "proshno"} for qid in ("q1", "q2")]
    )
    qrels_meta = write_jsonl(
        source / "qrels.jsonl",
        [
            {"query_id": "q1", "document_id": "high", "grade": 2},
            {"query_id": "q1", "document_id": "partial", "grade": 1},
            {"query_id": "q1", "document_id": "negative", "grade": 0},
            {"query_id": "q2", "document_id": "negative", "grade": 0},
            {"query_id": "q3", "document_id": "high", "grade": 1},
        ],
    )
    write_manifest(
        source / "manifest.json",
        {
            "corpus_source": "../corpus",
            "files": {
                "queries.jsonl": query_meta,
                "queries_latn.jsonl": alt_query_meta,
                "qrels.jsonl": qrels_meta,
            },
        },
    )

    native = load_dataset("eval", sources_root=tmp_path)
    assert native.queries["q1"] == "প্রশ্ন"
    assert native.qrels["q3"] == {"high": 1}
    dataset = load_dataset("eval", "queries_latn.jsonl", sources_root=tmp_path)
    assert dataset.queries == {"q1": "proshno", "q2": "proshno"}
    assert dataset.documents["high"] == "সঠিক"
    assert dataset.qrels == {"q1": {"high": 2, "partial": 1, "negative": 0}, "q2": {"negative": 0}}

    vectors = {
        "Q:proshno": [1, 0],
        "P:বিভ্রান্তিকর": [1, 0],
        "P:সঠিক": [0.8, 0.6],
        "P:আংশিক": [0.6, 0.8],
        "P:অন্যান্য": [0, 1],
    }

    def embed(texts: list[str]) -> np.ndarray:
        return np.array([vectors[text] for text in texts], dtype=np.float32)

    for mode, expected_score, n_docs in (("full", 0.0, 13), ("judged", 1.0, 3)):
        report = evaluate_dataset(
            dataset,
            embed,
            candidate_mode=mode,
            batch_size=2,
            chunk_size=3,
            query_prefix="Q:",
            passage_prefix="P:",
        )
        assert report["recall@10"] == report["ndcg@10"] == report["mrr@10"] == expected_score
        assert report["num_queries"] == report["num_skipped_no_positive"] == 1
        assert report["num_encoded_documents"] == n_docs
        assert report["errors"] == 0
        assert report["work_items"] == n_docs + 5


def test_load_inline_corpus(tmp_path: Path) -> None:
    source = tmp_path / "inline"
    files = {
        "documents.jsonl": write_jsonl(source / "documents.jsonl", [{"id": "d", "text": "answer"}]),
        "queries.jsonl": write_jsonl(source / "queries.jsonl", [{"id": "q", "text": "question"}]),
        "qrels.jsonl": write_jsonl(
            source / "qrels.jsonl", [{"query_id": "q", "document_id": "d", "grade": 1}]
        ),
    }
    write_manifest(source / "manifest.json", {"files": files})
    dataset = load_dataset("inline", sources_root=tmp_path)
    assert dataset.documents == {"d": "answer"}
    assert dataset.queries == {"q": "question"}
    assert dataset.qrels == {"q": {"d": 1}}


def test_load_bitext_pairs(tmp_path: Path) -> None:
    source = tmp_path / "pairs"
    pairs_meta = write_jsonl(
        source / "pairs.jsonl",
        [{"id": "p1", "bn": "বাংলা", "banglish": "bangla"}, {"id": "p2", "bn": "দুই", "en": "two"}],
    )
    write_manifest(source / "manifest.json", {"files": {"pairs.jsonl": pairs_meta}})
    dataset = load_dataset("pairs", sources_root=tmp_path)
    assert dataset.documents == {"p1": "বাংলা", "p2": "দুই"}
    assert dataset.queries == {"p1": "bangla", "p2": "two"}
    assert dataset.qrels == {"p1": {"p1": 1}, "p2": {"p2": 1}}


def test_pooling_on_local_student_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from banglatok_embed.student import export_student_hf_tokenizer

    export_student_hf_tokenizer(tmp_path)
    model = transformers.RobertaModel(
        transformers.RobertaConfig(
            vocab_size=27_776,
            hidden_size=8,
            num_attention_heads=2,
            num_hidden_layers=1,
            intermediate_size=16,
            pad_token_id=0,
        ),
        add_pooling_layer=False,
    )
    model.save_pretrained(tmp_path)

    def forward(self, input_ids, attention_mask, **kwargs):
        hidden = torch.zeros((*input_ids.shape, 2))
        hidden[..., 1] = torch.where(attention_mask.bool(), 0.0, 1000.0)
        hidden[:, 0, 0] = 3
        hidden[:, 1, 1] = 4
        return SimpleNamespace(last_hidden_state=hidden)

    monkeypatch.setattr(transformers.RobertaModel, "forward", forward)
    params = sum(p.numel() for p in model.parameters())
    texts = ["বাংলা বাংলা", "বাংলা বাংলা বাংলা বাংলা বাংলা"]
    mean, stats = load_encoder(str(tmp_path), device="cpu", dtype="fp32", max_length=32)
    cls, _ = load_encoder(str(tmp_path), device="cpu", dtype="fp32", max_length=32, pooling="cls")
    assert stats["model_revision"] is None
    assert stats["total_params"] == params
    assert stats["embedding_params"] == 27_776 * 8
    np.testing.assert_allclose(mean(texts), [[0.6, 0.8], [0.6, 0.8]])
    np.testing.assert_allclose(cls(texts), [[1, 0], [1, 0]])


def _encoder_stats(device: str, dtype: str, max_length: int) -> EncoderStats:
    return {
        "model_revision": None,
        "device": device,
        "dtype": dtype,
        "max_length": max_length,
        "total_params": 12,
        "embedding_params": 8,
        "model_size_bytes": 1_250_000,
    }


@pytest.mark.usefixtures("block_wandb_import")
def test_benchmark_suite_reports_and_compares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def load(source, query_file=None):
        filename = Path(query_file or "queries.jsonl")
        best = (
            source == "banglatlit-bn-test"
            or (source == "belebele-bn" and filename.name == "queries.jsonl")
            or (
                source == "wands-en"
                and filename.parts[-4:]
                == ("prepared", "wands_split", "wands_eval", "queries.jsonl")
            )
            or (
                source == "miracl-bn-dev"
                and filename.parts[-2:]
                == ("eval_synthetic", "miracl-bn-dev-synthetic-banglish.jsonl")
            )
        )
        return RetrievalDataset(
            {"gold": "yes", "distractor": "no"},
            {"q": "yes" if best else "no"},
            {"q": {"gold": 1}},
            {"source": source, "query_file": str(filename)},
        )

    def load_encoder_stub(model, *, device, dtype, max_length, pooling):
        def embed(texts):
            return np.array(
                [[1, 0] if text == "yes" else [0, 1] for text in texts], dtype=np.float32
            )

        return embed, _encoder_stats(device, dtype, max_length)

    monkeypatch.setattr(benchmark_suite, "load_dataset", load)
    monkeypatch.setattr(benchmark_suite, "load_encoder", load_encoder_stub)
    common = ["--query-prefix", "", "--passage-prefix", "", "--output-dir", str(tmp_path)]
    fast_path, full_path = tmp_path / "fast-run.json", tmp_path / "full-run.json"
    benchmark_suite.main([*common, "--suite", "fast", "--tag", "fast-run"])
    benchmark_suite.main([*common, "--suite", "full", "--tag", "full-run"])
    fast = json.loads(fast_path.read_text())
    full = json.loads(full_path.read_text())
    rank2 = 1 / log2(3)
    assert fast["summary"]["banglish_human_mean_ndcg10"] == pytest.approx((1 + rank2) / 2)
    assert fast["summary"]["bangla_native_mean_ndcg10"] == pytest.approx((1 + rank2) / 2)
    assert full["summary"]["bangla_native_mean_ndcg10"] == pytest.approx((1 + 2 * rank2) / 3)
    assert full["summary"]["wands_en_ndcg10"] == 1
    synthetic = "miracl-bn-dev-synthetic-banglish"
    assert synthetic not in fast["benchmarks"]
    assert full["benchmarks"][synthetic]["ndcg@10"] == 1
    assert full["benchmarks"][synthetic]["synthetic"] is True

    logged = []

    class Run:
        url = "https://wandb.example/run"

        def __init__(self, **kwargs):
            logged.append(kwargs)

        def log(self, values):
            logged.append(values)

        def finish(self):
            logged.append("finished")

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=Run))
    wandb_args = ["--wandb-project", "proj", "--wandb-group", "exp"]
    benchmark_suite.main([*common, "--suite", "full", "--tag", "logged", *wandb_args])
    init, metrics, finished = logged
    assert init["project"] == "proj" and init["group"] == "exp"
    assert init["name"] == "logged" and init["job_type"] == "eval"
    assert metrics[f"{synthetic}/ndcg@10"] == 1
    assert metrics["belebele-bn/mrr@10"] == 1
    assert metrics["summary/wands_en_ndcg10"] == 1
    assert metrics["summary/errors"] == 0 and metrics["summary/num_benchmarks"] == 8
    assert finished == "finished"

    capsys.readouterr()
    benchmark_suite.main(["--compare", str(fast_path), str(full_path)])
    table = capsys.readouterr().out.splitlines()
    assert any("|" in line and "fast-run" in line and "full-run" in line for line in table)
    row = next(line for line in table if "banglish_human_mean_ndcg10" in line)
    assert row.count(f"{(1 + rank2) / 2:.4f}") == 2
    assert any(synthetic in line and "1.0000" in line for line in table)


def _latency_dataset() -> RetrievalDataset:
    ids = [str(i) for i in range(256)]
    return RetrievalDataset(
        {i: f"বাংলা {i}" for i in ids},
        {i: f"bangla {i}" for i in ids},
        {i: {i: 1} for i in ids},
        {"source": "banglatlit-bn-test", "source_manifest_sha256": "fixture"},
    )


def test_latency_cli_aggregates_alternating_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 0.0
    doc_order = []

    def load(model, *, device, dtype, max_length, pooling):
        doc_batch = queries = 0
        scale = 1 if pooling == "cls" else 2
        doc_prefix, query_prefix = ("", "") if model == "cls-model" else ("D:", "Q:")

        def embed(texts):
            nonlocal now, doc_batch, queries
            if texts[0].startswith(doc_prefix + "বাংলা"):
                assert all(text.startswith(doc_prefix + "বাংলা") for text in texts)
                doc_order.append(model)
                doc_batch += 1
                queries = 0
                now += doc_batch * scale
            else:
                assert len(texts) == 1 and texts[0].startswith(query_prefix + "bangla")
                queries += 1
                now += (doc_batch + queries / 32) * scale / 1000
            return np.array([[0.6, 0.8]] * len(texts), dtype=np.float32)

        return embed, _encoder_stats(device, dtype, max_length)

    monkeypatch.setattr(bench_latency, "load_dataset", lambda _: _latency_dataset())
    monkeypatch.setattr(bench_latency, "load_encoder", load)
    monkeypatch.setattr(bench_latency, "perf_counter", lambda: now)
    out = tmp_path / "latency.json"
    bench_latency.main(
        [
            "--models",
            "cls::cls-model::cls::::",
            '{"name":"mean","model":"mean-model","pooling":"mean",'
            '"query_prefix":"Q:","passage_prefix":"D:"}',
            "--batch-size",
            "256",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--out",
            str(out),
        ]
    )
    report = json.loads(out.read_text())
    assert report["errors"] == 0
    assert doc_order[-10:] == ["cls-model", "mean-model"] * 5
    cls = report["models"]["cls"]
    assert [run["work_items"] for run in cls["passes"]] == [288] * 5
    stats = cls["summary"]
    assert stats["docs_per_second"] == pytest.approx({"median": 64, "min": 256 / 6, "max": 128})
    assert stats["single_query_p50_ms"]["median"] == pytest.approx(4.515625)
    assert stats["single_query_p95_ms"]["median"] == pytest.approx(4.9515625)
    assert stats["total_params"] == {"median": 12, "min": 12, "max": 12}
    assert stats["embedding_params"] == {"median": 8, "min": 8, "max": 8}
    assert stats["disk_mb"] == {"median": 1.25, "min": 1.25, "max": 1.25}
    other = report["models"]["mean"]["summary"]
    assert other["docs_per_second"]["median"] == pytest.approx(32)
    assert other["single_query_p95_ms"]["median"] == pytest.approx(9.903125)


@pytest.mark.parametrize("bad_query", [[float("nan"), 0], [2, 0], [0, 1]])
def test_latency_cli_rejects_invalid_timed_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_query: list[float]
) -> None:
    query_count = 0

    def load(model, *, device, dtype, max_length, pooling):
        def embed(texts):
            nonlocal query_count
            if texts[0].startswith("bangla"):
                query_count += 1
                if query_count > 1:
                    return np.array([bad_query], dtype=np.float32)
            return np.array([[1, 0]] * len(texts), dtype=np.float32)

        return embed, _encoder_stats(device, dtype, max_length)

    monkeypatch.setattr(bench_latency, "load_dataset", lambda _: _latency_dataset())
    monkeypatch.setattr(bench_latency, "load_encoder", load)
    out = tmp_path / "latency.json"
    with pytest.raises(SystemExit, match="Invalid embeddings or scores per model"):
        bench_latency.main(["--models", "invalid::model::mean::::", "--out", str(out)])
    assert not out.exists()
