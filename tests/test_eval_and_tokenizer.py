from __future__ import annotations

import hashlib
import subprocess
import sys
from math import log2
from pathlib import Path

import banglatok
import numpy as np
import pytest

from scripts.common import REPO_ROOT
from scripts.eval_retrieval import (
    DEFAULT_MODEL,
    chunked_top_k,
    evaluate_dataset,
    load_dataset,
    load_encoder,
    resolve_model_selection,
)
from scripts.metrics import evaluate_rankings, mrr_at_k, ndcg_at_k, recall_at_k
from scripts.verify_tokenizer import main as tokenizer_main
from scripts.verify_tokenizer import verify_tokenizer
from tests.conftest import (
    dict_embedder,
    save_tiny_roberta,
    stage_retrieval,
    stage_source,
)


def test_retrieval_metrics_and_ranking_edge_cases() -> None:
    grades, perfect = {"d2": 2, "d1": 1, "d0": 0}, ["d2", "d1", "d0"]
    assert (
        recall_at_k(perfect, grades),
        ndcg_at_k(perfect, grades),
        mrr_at_k(perfect, grades),
    ) == (1, 1, 1)
    rev = perfect[::-1]
    assert (
        recall_at_k(rev, grades, k=2) == 0.5
        and mrr_at_k(rev, grades, k=2) == 0.5
        and mrr_at_k(rev, grades, k=1) == 0
    )
    assert ndcg_at_k(rev, grades, k=2) == pytest.approx((1 / log2(3)) / (3 + 1 / log2(3)))

    bin_grades, ranking = (
        {"yes": 1, "also yes": 1, "no": 0},
        ["unjudged", "yes", "yes", "no", "also yes"],
    )
    assert (
        recall_at_k(ranking, bin_grades, k=4) == 0.5 and mrr_at_k(ranking, bin_grades, k=4) == 0.5
    )
    assert ndcg_at_k(ranking, bin_grades, k=4) == pytest.approx((1 / log2(3)) / (1 + 1 / log2(3)))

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


def test_tokenizer_artifacts_standalone_export_and_model_resolution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert verify_tokenizer() == {
        "bn-bpe-28k.bntok": "508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd"
    }
    with banglatok.Tokenizer.from_pretrained("bn-bpe-28k") as tok:
        assert tok.vocab_size == 27_760

    assert DEFAULT_MODEL == "iamaber/banglatok-embed-base"
    assert resolve_model_selection(DEFAULT_MODEL) == (DEFAULT_MODEL, DEFAULT_MODEL)
    local_dir = tmp_path / "local-checkpoint"
    local_dir.mkdir()
    assert resolve_model_selection(str(local_dir)) == (str(local_dir.resolve()), "local-checkpoint")

    output = tmp_path / "export"
    tokenizer_main(["--export-hf", str(output)])
    stdout = capsys.readouterr().out.splitlines()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = output / name
        assert f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}" in stdout

    standalone = tmp_path / "standalone"
    res = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
            "from banglatok_embed.student import export_student_hf_tokenizer; "
            f"assert export_student_hf_tokenizer({str(standalone)!r})['mask_token_id'] == 27760",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_vocab_transplant_preserves_pinned_token_boundaries(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import Unigram
    from tokenizers.pre_tokenizers import Metaspace, Sequence, WhitespaceSplit

    from banglatok_embed.student import export_student_hf_tokenizer, init_student_from_pretrained

    export_student_hf_tokenizer(tmp_path)
    student_tok = transformers.AutoTokenizer.from_pretrained(tmp_path)
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "the", "▁the", "a", "▁a", "▁"]
    ids = {t: i for i, t in enumerate(tokens)}
    backend = Tokenizer(Unigram([(t, 0.0) for t in tokens], unk_id=ids["<unk>"]))
    backend.pre_tokenizer = Sequence([WhitespaceSplit(), Metaspace()])
    src_tok = transformers.PreTrainedTokenizerFast(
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
    src_rows, stu_rows = (
        source.embeddings.word_embeddings.weight.detach(),
        student.embeddings.word_embeddings.weight.detach(),
    )
    src_rows.copy_(torch.arange(src_rows.numel()).reshape_as(src_rows))
    invalid_bytes = student_tok.convert_tokens_to_ids([f"<0x{b:02X}>" for b in range(0x80, 0x100)])
    init_invalid = -torch.arange(1, 129, dtype=stu_rows.dtype)[:, None].expand(-1, 8)
    stu_rows[invalid_bytes] = init_invalid

    src_tok.pad_token = "<s>"
    with pytest.raises(ValueError):
        init_student_from_pretrained(student, student_tok, source, src_tok)
    src_tok.pad_token = "<pad>"
    summary = init_student_from_pretrained(student, student_tok, source, src_tok)

    for stu_p, src_p in {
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
            stu_rows[student_tok.convert_tokens_to_ids(stu_p)], src_rows[ids[src_p]]
        )
    torch.testing.assert_close(stu_rows[invalid_bytes], init_invalid)
    torch.testing.assert_close(
        stu_rows[student_tok.convert_tokens_to_ids(" a movie")],
        (src_rows[ids["▁a"]] + src_rows[ids["▁"]]) / 2,
    )
    torch.testing.assert_close(
        stu_rows[student_tok.convert_tokens_to_ids("আমি")], src_rows.mean(dim=0)
    )
    assert 0 < summary["matched_tokens"] < summary["total_regular_tokens"] - len(invalid_bytes)


def test_chunked_top_k_and_dataset_loaders(tmp_path: Path) -> None:
    queries = np.array([[1, 0], [0, 1], [-1, -1], [0, 0]], dtype=np.float32)
    docs = np.array([[0, 1], [2, 2], [2, 1], [0, 1], [1, 0], [2, 2], [-1, 0]])
    dense = np.argsort(-(queries @ docs.T), axis=1, kind="stable")
    for k in (1, 2, 4, 10):
        for cs in (1, 3, 20):
            np.testing.assert_array_equal(
                chunked_top_k(queries, docs, k, chunk_size=cs, query_chunk_size=2), dense[:, :k]
            )
    assert chunked_top_k(queries, docs[:0]).shape == (len(queries), 0)

    stage_retrieval(
        tmp_path / "corpus",
        docs=[
            *((f"d{i}", "বিভ্রান্তিকর") for i in range(10)),
            ("high", "সঠিক"),
            ("partial", "আংশিক"),
            ("negative", "অন্যান্য"),
        ],
    )
    stage_retrieval(
        tmp_path / "eval",
        queries=[(q, "প্রশ্ন") for q in ("q1", "q2", "q3")],
        queries_latn=[(q, "proshno") for q in ("q1", "q2")],
        qrels=[
            ("q1", "high", 2),
            ("q1", "partial", 1),
            ("q1", "negative", 0),
            ("q2", "negative", 0),
            ("q3", "high", 1),
        ],
        extra={"corpus_source": "../corpus"},
    )
    assert load_dataset("eval", sources_root=tmp_path).qrels["q3"] == {"high": 1}
    dataset = load_dataset("eval", "queries_latn.jsonl", sources_root=tmp_path)
    embed = dict_embedder(
        {
            "Q:proshno": [1, 0],
            "P:বিভ্রান্তিকর": [1, 0],
            "P:সঠিক": [0.8, 0.6],
            "P:আংশিক": [0.6, 0.8],
            "P:অন্যান্য": [0, 1],
        }
    )
    for mode, expected_score, n_docs in (("full", 0.0, 13), ("judged", 1.0, 3)):
        rep = evaluate_dataset(
            dataset,
            embed,
            candidate_mode=mode,
            batch_size=2,
            chunk_size=3,
            query_prefix="Q:",
            passage_prefix="P:",
        )
        assert rep["recall@10"] == rep["ndcg@10"] == rep["mrr@10"] == expected_score
        assert rep["num_queries"] == rep["num_skipped_no_positive"] == 1
        assert rep["num_encoded_documents"] == n_docs and rep["work_items"] == n_docs + 5

    stage_retrieval(
        tmp_path / "inline",
        docs=[("d", "answer")],
        queries=[("q", "question")],
        qrels=[("q", "d", 1)],
    )
    assert load_dataset("inline", sources_root=tmp_path).documents == {"d": "answer"}
    stage_source(
        tmp_path / "pairs",
        {
            "pairs.jsonl": [
                {"id": "p1", "bn": "বাংলা", "banglish": "bangla"},
                {"id": "p2", "bn": "দুই", "en": "two"},
            ]
        },
    )
    pair_ds = load_dataset("pairs", sources_root=tmp_path)
    assert pair_ds.documents == {"p1": "বাংলা", "p2": "দুই"} and pair_ds.queries == {
        "p1": "bangla",
        "p2": "two",
    }


def test_load_encoder_real_unmocked_roberta_pooling(tmp_path: Path, single_thread_torch) -> None:
    pytest.importorskip("transformers")
    model, _ = save_tiny_roberta(tmp_path, hidden=8, heads=2)
    params = sum(p.numel() for p in model.parameters())
    texts = ["বাংলা বাংলা", "বাংলা বাংলা বাংলা বাংলা বাংলা"]
    mean, stats = load_encoder(str(tmp_path), device="cpu", dtype="fp32", max_length=32)
    cls, _ = load_encoder(str(tmp_path), device="cpu", dtype="fp32", max_length=32, pooling="cls")
    assert (
        stats["model_revision"] is None
        and stats["total_params"] == params
        and stats["embedding_params"] == 27_776 * 8
    )
    mean_vecs, cls_vecs = mean(texts), cls(texts)
    assert mean_vecs.shape == cls_vecs.shape == (2, 8) and not np.allclose(mean_vecs, cls_vecs)
    np.testing.assert_allclose(np.linalg.norm(mean_vecs, axis=1), [1.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(cls_vecs, axis=1), [1.0, 1.0], atol=1e-5)
