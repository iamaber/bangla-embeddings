from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts import benchmark_suite, eval_retrieval
from scripts.common import write_jsonl, write_manifest
from scripts.eval_retrieval import EncoderStats, RetrievalDataset, evaluate_dataset
from src.bangla_embeddings.hybrid import (
    BM25Index,
    chunked_hybrid_top_k,
    corpus_has_bengali_script,
    fuse_scores,
    has_bengali_script,
    is_cross_script_banglish,
    tokenize,
    validate_bm25_params,
)


def _encoder_stats() -> EncoderStats:
    return {
        "model_revision": None,
        "device": "cpu",
        "dtype": "fp32",
        "max_length": 128,
        "total_params": 16,
        "embedding_params": 8,
        "model_size_bytes": 1024,
    }


def test_tokenize_unicode_bengali_and_nfc() -> None:
    assert tokenize("বাংলাদেশের রাজধানী ঢাকা।") == ["বাংলাদেশের", "রাজধানী", "ঢাকা"]
    assert tokenize("Python 3.12 দিয়ে কোডিং!") == ["python", "3", "12", "দিয়ে", "কোডিং"]
    # NFD decomposed ড়া (ড + ় + া) normalizes to match precomposed ড়া.
    assert tokenize("ড\u09bcা") == tokenize("ড়া")
    assert tokenize("") == []
    assert tokenize("।?! , -") == []


def test_script_detection_and_banglish_gating() -> None:
    assert has_bengali_script("বাংলা")
    assert has_bengali_script("Python কী?")
    assert not has_bengali_script("tumi kemon acho")
    assert not has_bengali_script("")

    assert corpus_has_bengali_script(["hello", "বাংলা খবর"])
    assert not corpus_has_bengali_script(["wooden dining table", "led desk lamp"])
    assert not corpus_has_bengali_script([])

    # Bengali corpus + Latin/Banglish query -> gated.
    assert is_cross_script_banglish("tumi kemon acho", corpus_has_bengali=True)
    assert is_cross_script_banglish("dhaka weather 2025", corpus_has_bengali=True)
    assert is_cross_script_banglish("", corpus_has_bengali=True)
    # Bengali corpus + Bengali or code-mixed query -> NOT gated.
    assert not is_cross_script_banglish("তুমি কেমন আছো", corpus_has_bengali=True)
    assert not is_cross_script_banglish("Python কী?", corpus_has_bengali=True)
    # English/Latin corpus -> NOT gated regardless of query script.
    assert not is_cross_script_banglish("wooden dining table", corpus_has_bengali=False)
    assert not is_cross_script_banglish("বাংলা", corpus_has_bengali=False)


def test_bm25_exact_formula_parameters_and_scoring_paths() -> None:
    docs = [
        "ঢাকা বাংলাদেশের রাজধানী ঢাকা",
        "চট্টগ্রাম বাংলাদেশের বন্দর নগরী",
        "coffee table wooden modern",
        "wooden dining table chair",
    ]
    k1, b = 1.5, 0.75
    index = BM25Index(docs, k1=k1, b=b)
    assert index.num_docs == 4
    assert index.corpus_has_bengali is True
    assert index.avgdl == pytest.approx(4.0)
    assert index.vocab_size > 0
    assert index.idf("ঢাকা") > index.idf("বাংলাদেশের") > 0.0
    assert index.idf("nonexistent") == 0.0

    # Verify exact closed-form Okapi BM25 for query with repeated term ("ঢাকা ঢাকা বাংলাদেশের").
    # N=4, avgdl=4.0, dl=[4, 4, 4, 4] -> length norm factor = 1.0 for every doc.
    idf_dhaka = math.log1p((4 - 1 + 0.5) / (1 + 0.5))
    idf_bd = math.log1p((4 - 2 + 0.5) / (2 + 0.5))
    tf_dhaka_d0 = (2 * (k1 + 1)) / (2 + k1)
    tf_bd_d0 = (1 * (k1 + 1)) / (1 + k1)
    expected = np.array(
        [
            2 * idf_dhaka * tf_dhaka_d0 + idf_bd * tf_bd_d0,
            idf_bd * tf_bd_d0,
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )
    query = "ঢাকা ঢাকা বাংলাদেশের"
    dense = index.score_query(query)
    np.testing.assert_allclose(dense, expected, rtol=1e-5, atol=1e-6)

    # Reusable output buffer matches fresh allocation.
    buf = np.full(len(docs), 99.0, dtype=np.float32)
    np.testing.assert_allclose(index.score_query(query, out=buf), expected, rtol=1e-5, atol=1e-6)

    # Sparse scoring matches dense scoring for both multi-term and single-term queries.
    for q in (query, "ঢাকা", "wooden table", "unknown term"):
        full_scores = index.score_query(q)
        nz_ids, nz_vals, max_val = index.score_query_sparse(q, buf=buf)
        reconstructed = np.zeros(len(docs), dtype=np.float32)
        reconstructed[nz_ids] = nz_vals
        np.testing.assert_allclose(reconstructed, full_scores, rtol=1e-6, atol=1e-6)
        assert max_val == pytest.approx(float(full_scores.max()))

    # Candidate scoring matches dense indexing for small (searchsorted) and large subsets,
    # including unsorted and duplicate indices.
    for cand in (
        np.array([], dtype=np.intp),
        np.array([0], dtype=np.intp),
        np.array([3, 1, 0, 1], dtype=np.intp),
        np.array([0, 1, 2, 3], dtype=np.intp),
    ):
        np.testing.assert_allclose(
            index.score_candidates(query, cand), dense[cand], rtol=1e-6, atol=1e-6
        )

    with pytest.raises(IndexError):
        index.score_candidates(query, np.array([4], dtype=np.intp))
    with pytest.raises(IndexError):
        index.score_candidates(query, np.array([-1], dtype=np.intp))

    # k1=0 gives pure binary IDF weighting; b=0 removes length normalization penalty.
    len_docs = ["apple", "apple " + "filler " * 20]
    idx_b0 = BM25Index(len_docs, k1=1.5, b=0.0)
    idx_b1 = BM25Index(len_docs, k1=1.5, b=1.0)
    s_b0 = idx_b0.score_query("apple")
    s_b1 = idx_b1.score_query("apple")
    assert s_b0[0] == pytest.approx(s_b0[1])
    assert s_b1[0] > s_b1[1]

    idx_k0 = BM25Index(["apple", "apple apple apple"], k1=0.0, b=0.75)
    s_k0 = idx_k0.score_query("apple")
    assert s_k0[0] == pytest.approx(s_k0[1]) == pytest.approx(idx_k0.idf("apple"))


def test_bm25_empty_corpora_and_parameter_validation() -> None:
    empty_idx = BM25Index([])
    assert empty_idx.num_docs == 0
    assert empty_idx.corpus_has_bengali is False
    assert empty_idx.score_query("anything").shape == (0,)
    ids, vals, peak = empty_idx.score_query_sparse("anything")
    assert ids.size == vals.size == 0 and peak == 0.0

    blank_idx = BM25Index(["", "   ", "।?!"])
    assert blank_idx.num_docs == 3
    assert blank_idx.vocab_size == 0
    np.testing.assert_array_equal(blank_idx.score_query("hello"), np.zeros(3, dtype=np.float32))

    for bad in (-0.1, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            validate_bm25_params(weight=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            validate_bm25_params(k1=bad)  # type: ignore[arg-type]
    for bad_b in (-0.01, 1.01, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            validate_bm25_params(b=bad_b)  # type: ignore[arg-type]


def test_fuse_scores_linear_max_normalized() -> None:
    dense = np.array([0.8, 0.7, 0.6], dtype=np.float32)
    bm25 = np.array([0.0, 2.0, 4.0], dtype=np.float32)

    fused = fuse_scores(dense, bm25, bm25_weight=0.5)
    # Linear max-normalized formula: dense + 0.5 * (bm25 / 4.0)
    expected = np.array([0.8, 0.7 + 0.25, 0.6 + 0.5], dtype=np.float32)
    np.testing.assert_allclose(fused, expected, rtol=1e-6, atol=1e-6)

    # Gated, zero weight, or zero max_bm25 all leave dense scores untouched.
    np.testing.assert_array_equal(fuse_scores(dense, bm25, bm25_weight=0.5, gated=True), dense)
    np.testing.assert_array_equal(fuse_scores(dense, bm25, bm25_weight=0.0), dense)
    np.testing.assert_array_equal(
        fuse_scores(dense, np.zeros_like(bm25), bm25_weight=0.5), dense
    )

    with pytest.raises(ValueError):
        fuse_scores(dense, bm25[:2], bm25_weight=0.5)
    with pytest.raises(ValueError):
        fuse_scores(dense, bm25, bm25_weight=0.5, max_bm25=float("nan"))


def test_chunked_hybrid_top_k_matches_full_materialized_matrix() -> None:
    rng = np.random.default_rng(42)
    vocab_bn = ["ঢাকা", "বাংলাদেশ", "নদী", "শিক্ষা", "বিজ্ঞান", "ইতিহাস", "কবিতা", "খেলা"]
    vocab_en = ["model", "2025", "python"]
    num_docs = 37
    doc_texts = [
        " ".join(
            [
                *rng.choice(vocab_bn, size=int(rng.integers(2, 6))).tolist(),
                *(rng.choice(vocab_en, size=1).tolist() if i % 4 == 0 else []),
            ]
        )
        for i in range(num_docs)
    ]
    # Include an empty document to test zero-length handling.
    doc_texts[5] = ""

    query_texts = [
        "ঢাকা বাংলাদেশ",
        "বিজ্ঞান",
        "ঢাকা ঢাকা নদী",
        "dhaka bangladesh 2025",  # cross-script Banglish (contains '2025' present in some docs)
        "অজানাশব্দ",  # OOV Bengali query (max BM25 == 0)
        "python বিজ্ঞান",  # code-mixed Bengali + English (NOT gated)
        "",  # empty query
    ]
    num_queries = len(query_texts)

    # Quantize embeddings to create intentional exact ties and test deterministic tie-breaking.
    doc_vecs = np.round(rng.normal(size=(num_docs, 6)), 1).astype(np.float32)
    query_vecs = np.round(rng.normal(size=(num_queries, 6)), 1).astype(np.float32)
    # Duplicate one document vector to force exact dense ties.
    doc_vecs[10] = doc_vecs[2]

    bm25 = BM25Index(doc_texts)
    assert bm25.corpus_has_bengali is True

    for script_gate in (True, False):
        for bm25_weight in (0.0, 0.25, 0.8):
            dense_matrix = query_vecs @ doc_vecs.T
            full_fused = np.empty_like(dense_matrix)
            for qi, q_text in enumerate(query_texts):
                gated = script_gate and is_cross_script_banglish(q_text, bm25.corpus_has_bengali)
                bm25_row = bm25.score_query(q_text)
                full_fused[qi] = fuse_scores(
                    dense_matrix[qi], bm25_row, bm25_weight=bm25_weight, gated=gated
                )
            expected_order = np.argsort(-full_fused, axis=1, kind="stable")

            for k in (1, 3, 10, 50):
                for chunk_size in (1, 4, 13, 64):
                    for q_chunk in (1, 2, 10):
                        actual = chunked_hybrid_top_k(
                            query_vecs,
                            doc_vecs,
                            query_texts,
                            bm25,
                            bm25_weight=bm25_weight,
                            k=k,
                            script_gate=script_gate,
                            chunk_size=chunk_size,
                            query_chunk_size=q_chunk,
                        )
                        np.testing.assert_array_equal(actual, expected_order[:, : min(k, num_docs)])

    # Empty corpus edge case.
    empty_bm25 = BM25Index([])
    assert chunked_hybrid_top_k(
        query_vecs, doc_vecs[:0], query_texts, empty_bm25, bm25_weight=0.3
    ).shape == (num_queries, 0)


def test_zero_weight_skips_bm25_and_matches_pure_dense(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = RetrievalDataset(
        documents={"d1": "বাংলাদেশের রাজধানী ঢাকা", "d2": "বাংলাদেশের বন্দর চট্টগ্রাম"},
        queries={"q1": "ঢাকা"},
        qrels={"q1": {"d1": 1, "d2": 0}},
        provenance={"source": "toy"},
    )
    vecs = {
        "Q:ঢাকা": [1.0, 0.0],
        "P:বাংলাদেশের রাজধানী ঢাকা": [0.6, 0.8],
        "P:বাংলাদেশের বন্দর চট্টগ্রাম": [0.9, 0.43589],
    }

    def embed(texts: list[str]) -> np.ndarray:
        return np.array([vecs[text] for text in texts], dtype=np.float32)

    def forbid_bm25(*args, **kwargs):
        raise AssertionError("BM25Index must not be built when bm25_weight == 0.0")

    monkeypatch.setattr(eval_retrieval, "BM25Index", forbid_bm25)
    for mode in ("full", "judged"):
        report = evaluate_dataset(
            dataset,
            embed,
            candidate_mode=mode,
            query_prefix="Q:",
            passage_prefix="P:",
            bm25_weight=0.0,
        )
        assert report["ndcg@10"] == pytest.approx(1 / math.log2(3))
        assert report["bm25_weight"] == 0.0
        assert report["bm25_k1"] == 1.5
        assert report["bm25_b"] == 0.75
        assert report["bm25_script_gate"] is True
        assert report["bm25_gated_queries"] == 0


def test_linear_fusion_lifts_native_and_english_while_gating_banglish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Native Bengali query on Bengali corpus: distractor has slightly higher dense cosine
    #    (0.85 vs 0.75), but gold has exact lexical overlap -> BM25 weight 0.3 lifts gold to #1.
    bn_dataset = RetrievalDataset(
        documents={
            "gold": "পদ্মা সেতু বাংলাদেশের দীর্ঘতম সেতু",
            "distractor": "যমুনা নদীর উপর নির্মিত রেলপথ",
            "other1": "ক্রিকেট বিশ্বকাপ খেলা",
            "other2": "কবিতা ও সাহিত্য",
        },
        queries={"q1": "পদ্মা সেতু"},
        qrels={"q1": {"gold": 1, "distractor": 0}},
        provenance={"source": "bn-native"},
    )
    bn_vecs = {
        "Q:পদ্মা সেতু": [1.0, 0.0],
        "P:পদ্মা সেতু বাংলাদেশের দীর্ঘতম সেতু": [0.75, 0.66],
        "P:যমুনা নদীর উপর নির্মিত রেলপথ": [0.85, 0.52],
        "P:ক্রিকেট বিশ্বকাপ খেলা": [0.1, 0.99],
        "P:কবিতা ও সাহিত্য": [0.0, 1.0],
    }

    def embed_bn(texts: list[str]) -> np.ndarray:
        return np.array([bn_vecs[text] for text in texts], dtype=np.float32)

    for mode in ("full", "judged"):
        dense_only = evaluate_dataset(
            bn_dataset,
            embed_bn,
            candidate_mode=mode,
            query_prefix="Q:",
            passage_prefix="P:",
            chunk_size=2,
            bm25_weight=0.0,
        )
        hybrid = evaluate_dataset(
            bn_dataset,
            embed_bn,
            candidate_mode=mode,
            query_prefix="Q:",
            passage_prefix="P:",
            chunk_size=2,
            bm25_weight=0.3,
        )
        assert dense_only["ndcg@10"] == pytest.approx(1 / math.log2(3))
        assert hybrid["ndcg@10"] == 1.0
        assert hybrid["mrr@10"] == 1.0
        assert hybrid["bm25_gated_queries"] == 0

    # 2) English query on English corpus (WANDS-like): corpus has no Bengali -> NOT gated, lifted.
    en_dataset = RetrievalDataset(
        documents={
            "gold": "walnut mid century coffee table 42 inch",
            "distractor": "modern oak sofa lounge furniture",
        },
        queries={"q1": "coffee table"},
        qrels={"q1": {"gold": 1, "distractor": 0}},
        provenance={"source": "wands-en"},
    )
    en_vecs = {
        "Q:coffee table": [1.0, 0.0],
        "P:walnut mid century coffee table 42 inch": [0.75, 0.66],
        "P:modern oak sofa lounge furniture": [0.85, 0.52],
    }
    en_hybrid = evaluate_dataset(
        en_dataset,
        lambda texts: np.array([en_vecs[t] for t in texts], dtype=np.float32),
        query_prefix="Q:",
        passage_prefix="P:",
        bm25_weight=0.3,
    )
    assert en_hybrid["ndcg@10"] == 1.0
    assert en_hybrid["bm25_gated_queries"] == 0

    # 3) Banglish query on Bengali corpus where distractor contains a stray Latin token ("2025"):
    #    - With script gate ON: query is gated, dense #1 is preserved, and BM25Index is skipped.
    #    - With script gate OFF: stray Latin token boosts distractor over gold!
    banglish_dataset = RetrievalDataset(
        documents={
            "gold": "ঢাকার আবহাওয়া খুব সুন্দর",
            "distractor": "নির্বাচন রিপোর্ট 2025 সালে প্রকাশিত",
        },
        queries={"q1": "dhaka abohawa 2025"},
        qrels={"q1": {"gold": 1, "distractor": 0}},
        provenance={"source": "banglish"},
    )
    bl_vecs = {
        "Q:dhaka abohawa 2025": [1.0, 0.0],
        "P:ঢাকার আবহাওয়া খুব সুন্দর": [0.90, 0.43],
        "P:নির্বাচন রিপোর্ট 2025 সালে প্রকাশিত": [0.70, 0.71],
    }

    def embed_bl(texts: list[str]) -> np.ndarray:
        return np.array([bl_vecs[t] for t in texts], dtype=np.float32)

    built = []
    real_bm25 = eval_retrieval.BM25Index

    def spy_bm25(*args, **kwargs):
        built.append(True)
        return real_bm25(*args, **kwargs)

    monkeypatch.setattr(eval_retrieval, "BM25Index", spy_bm25)
    gated_report = evaluate_dataset(
        banglish_dataset,
        embed_bl,
        query_prefix="Q:",
        passage_prefix="P:",
        bm25_weight=0.5,
        bm25_script_gate=True,
    )
    assert gated_report["ndcg@10"] == 1.0
    assert gated_report["bm25_gated_queries"] == 1
    assert built == []

    ungated_report = evaluate_dataset(
        banglish_dataset,
        embed_bl,
        query_prefix="Q:",
        passage_prefix="P:",
        bm25_weight=0.5,
        bm25_script_gate=False,
    )
    assert ungated_report["ndcg@10"] == pytest.approx(1 / math.log2(3))
    assert ungated_report["bm25_gated_queries"] == 0
    assert len(built) == 1

    # 4) Mixed Bengali + Banglish queries on the same Bengali corpus.
    mixed_dataset = RetrievalDataset(
        documents={
            "gold_bn": "পদ্মা সেতু বাংলাদেশের দীর্ঘতম সেতু",
            "distractor_bn": "যমুনা নদীর সেতু 2025",
        },
        queries={"q_bn": "পদ্মা সেতু", "q_bl": "padma setu 2025"},
        qrels={"q_bn": {"gold_bn": 1}, "q_bl": {"gold_bn": 1}},
        provenance={"source": "mixed"},
    )
    mixed_vecs = {
        "Q:পদ্মা সেতু": [1.0, 0.0],
        "Q:padma setu 2025": [0.0, 1.0],
        "P:পদ্মা সেতু বাংলাদেশের দীর্ঘতম সেতু": [0.75, 0.90],
        "P:যমুনা নদীর সেতু 2025": [0.85, 0.70],
    }
    mixed_report = evaluate_dataset(
        mixed_dataset,
        lambda texts: np.array([mixed_vecs[t] for t in texts], dtype=np.float32),
        query_prefix="Q:",
        passage_prefix="P:",
        bm25_weight=0.5,
        bm25_script_gate=True,
    )
    assert mixed_report["ndcg@10"] == 1.0
    assert mixed_report["bm25_gated_queries"] == 1


def test_single_query_latency_includes_bm25_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = RetrievalDataset(
        documents={
            "d0": "বাংলাদেশ ক্রিকেট দল",
            "d1": "ঢাকা শহরের ইতিহাস",
            "d2": "পদ্মা নদীর পাড়",
        },
        queries={"q0": "বাংলাদেশ ক্রিকেট", "q1": "ঢাকা ইতিহাস", "q2": "পদ্মা নদী"},
        qrels={"q0": {"d0": 1}, "q1": {"d1": 1}, "q2": {"d2": 1}},
        provenance={"source": "latency"},
    )

    def embed(texts: list[str]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    sparse_calls = 0
    cand_calls = 0
    orig_sparse = BM25Index.score_query_sparse
    orig_cand = BM25Index.score_candidates

    def counting_sparse(self, query: str, *, buf=None):
        nonlocal sparse_calls
        sparse_calls += 1
        return orig_sparse(self, query, buf=buf)

    def counting_cand(self, query: str, candidate_indices):
        nonlocal cand_calls
        cand_calls += 1
        return orig_cand(self, query, candidate_indices)

    monkeypatch.setattr(BM25Index, "score_query_sparse", counting_sparse)
    monkeypatch.setattr(BM25Index, "score_candidates", counting_cand)

    # Full mode: 3 batch queries + 1 warmup + 3 timed single-query passes = 7 BM25 calls.
    evaluate_dataset(dataset, embed, candidate_mode="full", bm25_weight=0.25)
    assert sparse_calls == 3 + 1 + 3

    # Judged mode: 3 batch queries + 1 warmup + 3 timed single-query passes = 7 BM25 calls.
    evaluate_dataset(dataset, embed, candidate_mode="judged", bm25_weight=0.25)
    assert cand_calls == 3 + 1 + 3


def test_eval_retrieval_cli_hybrid_flags_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "sources" / "mini"
    files = {
        "documents.jsonl": write_jsonl(
            source / "documents.jsonl",
            [
                {"id": "gold", "text": "পদ্মা সেতু বাংলাদেশ"},
                {"id": "dist", "text": "যমুনা নদী"},
            ],
        ),
        "queries.jsonl": write_jsonl(source / "queries.jsonl", [{"id": "q1", "text": "পদ্মা সেতু"}]),
        "qrels.jsonl": write_jsonl(
            source / "qrels.jsonl", [{"query_id": "q1", "document_id": "gold", "grade": 1}]
        ),
    }
    write_manifest(source / "manifest.json", {"files": files})

    out_dir = tmp_path / "out"
    real_load_dataset = eval_retrieval.load_dataset
    monkeypatch.setattr(eval_retrieval, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(
        eval_retrieval,
        "load_dataset",
        lambda src, qf=None: real_load_dataset(src, qf, sources_root=tmp_path / "sources"),
    )

    vecs = {
        "পদ্মা সেতু": [1.0, 0.0],
        "পদ্মা সেতু বাংলাদেশ": [0.7, 0.71],
        "যমুনা নদী": [0.85, 0.52],
    }
    monkeypatch.setattr(
        eval_retrieval,
        "load_encoder",
        lambda *args, **kwargs: (
            lambda texts: np.array([vecs[t] for t in texts], dtype=np.float32),
            _encoder_stats(),
        ),
    )

    eval_retrieval.main(
        [
            "--source",
            "mini",
            "--model",
            "toy-model",
            "--query-prefix",
            "",
            "--passage-prefix",
            "",
            "--bm25-weight",
            "0.4",
            "--bm25-k1",
            "1.2",
            "--bm25-b",
            "0.6",
        ]
    )
    hybrid_path = out_dir / "toy-model__mini__queries__full__bm25w0.4.json"
    assert hybrid_path.is_file()
    report = json.loads(hybrid_path.read_text(encoding="utf-8"))
    assert report["ndcg@10"] == 1.0
    assert report["bm25_weight"] == 0.4
    assert report["bm25_k1"] == 1.2
    assert report["bm25_b"] == 0.6
    assert report["bm25_script_gate"] is True
    assert report["bm25_gated_queries"] == 0
    assert "BM25" in capsys.readouterr().out

    # With --no-bm25-script-gate, filename suffix and provenance reflect gate=False.
    eval_retrieval.main(
        [
            "--source",
            "mini",
            "--model",
            "toy-model",
            "--query-prefix",
            "",
            "--passage-prefix",
            "",
            "--bm25-weight",
            "0.4",
            "--no-bm25-script-gate",
        ]
    )
    nogate_path = out_dir / "toy-model__mini__queries__full__bm25w0.4_nogate.json"
    assert nogate_path.is_file()
    nogate_report = json.loads(nogate_path.read_text(encoding="utf-8"))
    assert nogate_report["bm25_script_gate"] is False
    assert "off" in capsys.readouterr().out

    # Default pure-dense run keeps the original filename without any BM25 suffix.
    eval_retrieval.main(
        [
            "--source",
            "mini",
            "--model",
            "toy-model",
            "--query-prefix",
            "",
            "--passage-prefix",
            "",
        ]
    )
    dense_path = out_dir / "toy-model__mini__queries__full.json"
    assert dense_path.is_file()
    dense_report = json.loads(dense_path.read_text(encoding="utf-8"))
    assert dense_report["bm25_weight"] == 0.0
    assert dense_report["bm25_gated_queries"] == 0
    assert "BM25" not in capsys.readouterr().out

    # Invalid CLI arguments are rejected with SystemExit(2).
    for bad_args in (
        ["--source", "mini", "--bm25-weight", "-0.1"],
        ["--source", "mini", "--bm25-weight", "nan"],
        ["--source", "mini", "--bm25-weight", "inf"],
        ["--source", "mini", "--bm25-k1", "-1"],
        ["--source", "mini", "--bm25-b", "1.5"],
        ["--source", "mini", "--bm25-b", "-0.1"],
    ):
        with pytest.raises(SystemExit) as exc:
            eval_retrieval.main(bad_args)
        assert exc.value.code == 2


@pytest.mark.usefixtures("block_wandb_import")
def test_benchmark_suite_cli_hybrid_gating_caching_and_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def load(source: str, query_file: str | Path | None = None) -> RetrievalDataset:
        filename = Path(query_file or "queries.jsonl")
        if source == "wands-en":
            docs = {"gold": "wooden coffee table", "distractor": "plastic lamp shade"}
            queries = {"q": "coffee table"}
        elif source in {"banglatlit-bn-test", "dakshina-bn-test"} or (
            source == "belebele-bn" and filename.name == "queries_latn.jsonl"
        ):
            docs = {"gold": "বাংলা বই পড়া", "distractor": "নতুন গল্প 2025"}
            queries = {"q": "bangla boi 2025"}
        else:
            docs = {"gold": "বাংলা বই পড়া", "distractor": "নতুন গল্প 2025"}
            queries = {"q": "বাংলা বই"}
        return RetrievalDataset(
            docs,
            queries,
            {"q": {"gold": 1}},
            {"source": source, "query_file": str(filename)},
        )

    vecs = {
        "coffee table": [1.0, 0.0],
        "wooden coffee table": [0.75, 0.66],
        "plastic lamp shade": [0.85, 0.52],
        "বাংলা বই": [1.0, 0.0],
        "bangla boi 2025": [0.0, 1.0],
        "বাংলা বই পড়া": [0.75, 0.90],
        "নতুন গল্প 2025": [0.85, 0.70],
    }

    def load_encoder_stub(model, *, device, dtype, max_length, pooling):
        return (
            lambda texts: np.array([vecs[t] for t in texts], dtype=np.float32),
            _encoder_stats(),
        )

    bm25_builds: list[int] = []
    real_bm25_suite = benchmark_suite.BM25Index
    real_bm25_eval = eval_retrieval.BM25Index

    def counting_suite_bm25(docs, **kwargs):
        bm25_builds.append(len(docs))
        return real_bm25_suite(docs, **kwargs)

    def counting_eval_bm25(docs, **kwargs):
        bm25_builds.append(len(docs))
        return real_bm25_eval(docs, **kwargs)

    monkeypatch.setattr(benchmark_suite, "load_dataset", load)
    monkeypatch.setattr(benchmark_suite, "load_encoder", load_encoder_stub)
    monkeypatch.setattr(benchmark_suite, "BM25Index", counting_suite_bm25)
    monkeypatch.setattr(eval_retrieval, "BM25Index", counting_eval_bm25)

    common = [
        "--model",
        "toy-model",
        "--query-prefix",
        "",
        "--passage-prefix",
        "",
        "--suite",
        "fast",
        "--output-dir",
        str(tmp_path),
    ]

    # 1) Pure dense (w=0.0): zero BM25 indexes built.
    benchmark_suite.main([*common, "--tag", "dense"])
    assert bm25_builds == []
    dense_path = tmp_path / "dense.json"
    dense = json.loads(dense_path.read_text(encoding="utf-8"))
    rank2 = 1 / math.log2(3)
    assert dense["summary"]["banglish_human_mean_ndcg10"] == 1.0
    assert dense["summary"]["bangla_native_mean_ndcg10"] == pytest.approx(rank2)
    assert dense["summary"]["wands_en_ndcg10"] == pytest.approx(rank2)
    assert dense["bm25_weight"] == 0.0
    assert dense["bm25_gated_queries"] == 0

    # 2) Script-gated hybrid (w=0.5):
    #    - Banglish benchmarks (banglatlit, dakshina, belebele-bn-latn) are gated -> stay 1.0.
    #    - Native Bangla (belebele-bn, indicqa-bn-eval) and WANDS-EN are lifted -> 1.0.
    #    - Only 3 BM25 builds: belebele-bn (cached), indicqa-bn-eval, wands-en.
    benchmark_suite.main(
        [*common, "--bm25-weight", "0.5", "--bm25-k1", "1.4", "--bm25-b", "0.7", "--tag", "hybrid"]
    )
    assert len(bm25_builds) == 3
    hybrid_path = tmp_path / "hybrid.json"
    hybrid = json.loads(hybrid_path.read_text(encoding="utf-8"))
    assert hybrid["summary"]["banglish_human_mean_ndcg10"] == 1.0
    assert hybrid["summary"]["bangla_native_mean_ndcg10"] == 1.0
    assert hybrid["summary"]["wands_en_ndcg10"] == 1.0
    assert hybrid["benchmarks"]["belebele-bn-latn"]["ndcg@10"] == 1.0
    assert hybrid["bm25_weight"] == 0.5
    assert hybrid["bm25_k1"] == 1.4
    assert hybrid["bm25_b"] == 0.7
    assert hybrid["bm25_script_gate"] is True
    assert hybrid["bm25_gated_queries"] == 3
    assert hybrid["hybrid"] == {
        "bm25_weight": 0.5,
        "bm25_k1": 1.4,
        "bm25_b": 0.7,
        "bm25_script_gate": True,
        "bm25_gated_queries": 3,
    }

    # 3) Ungated hybrid (--no-bm25-script-gate):
    #    - Shared belebele-bn corpus STILL builds BM25Index only once across belebele-bn + latn
    #      (5 unique corpora across 6 fast specs: banglatlit, dakshina, belebele, indicqa, wands).
    #    - Stray Latin token "2025" degrades Banglish benchmarks, confirming script gating value.
    bm25_builds.clear()
    benchmark_suite.main(
        [*common, "--bm25-weight", "0.5", "--no-bm25-script-gate", "--tag", "hybrid-nogate"]
    )
    assert len(bm25_builds) == 5
    nogate = json.loads((tmp_path / "hybrid-nogate.json").read_text(encoding="utf-8"))
    assert nogate["bm25_script_gate"] is False
    assert nogate["bm25_gated_queries"] == 0
    assert nogate["summary"]["banglish_human_mean_ndcg10"] == pytest.approx(rank2)
    assert nogate["benchmarks"]["belebele-bn-latn"]["ndcg@10"] == pytest.approx(rank2)

    # 4) Compare markdown renders hybrid provenance cleanly.
    capsys.readouterr()
    benchmark_suite.main(["--compare", str(dense_path), str(hybrid_path)])
    table = capsys.readouterr().out
    assert "bm25_weight" in table
    assert "0.5000" in table
    assert "bm25_gated_queries" in table

    # Invalid CLI values fail cleanly.
    for bad in ("-0.5", "nan", "inf"):
        with pytest.raises(SystemExit) as exc:
            benchmark_suite.main([*common, "--bm25-weight", bad])
        assert exc.value.code == 2

    # Default tag distinguishes hybrid from pure dense when --tag is omitted.
    benchmark_suite.main([*common, "--bm25-weight", "0.25"])
    assert (tmp_path / "toy-model__fast__bm25w0.25.json").is_file()


def test_precomputed_bm25_validation() -> None:
    dataset = RetrievalDataset(
        documents={"d0": "বাংলা বই", "d1": "নতুন গল্প"},
        queries={"q0": "বাংলা বই"},
        qrels={"q0": {"d0": 1}},
        provenance={"source": "check"},
    )
    def embed(texts: list[str]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    with pytest.raises(ValueError, match="docs, expected"):
        evaluate_dataset(
            dataset,
            embed,
            bm25_weight=0.3,
            precomputed_bm25=BM25Index(["বাংলা বই"]),
        )
    with pytest.raises(ValueError, match="do not match requested"):
        evaluate_dataset(
            dataset,
            embed,
            bm25_weight=0.3,
            bm25_k1=1.2,
            precomputed_bm25=BM25Index(["বাংলা বই", "নতুন গল্প"], k1=1.5),
        )
