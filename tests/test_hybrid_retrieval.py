from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from banglatok_embed.hybrid import (
    BM25Index,
    chunked_hybrid_top_k,
    corpus_has_bengali_script,
    fuse_scores,
    has_bengali_script,
    is_cross_script_banglish,
    tokenize,
    top_indices,
    validate_bm25_params,
)
from scripts import benchmark_suite, eval_retrieval
from scripts.eval_retrieval import RetrievalDataset, evaluate_dataset
from tests.conftest import (
    cli_args,
    dict_embedder,
    encoder_stats,
    install_fake_wandb,
    read_json,
    stage_retrieval,
)


def test_tokenize_script_gating_and_top_indices() -> None:
    assert tokenize("বাংলাদেশের রাজধানী ঢাকা।") == ["বাংলাদেশের", "রাজধানী", "ঢাকা"]
    assert tokenize("Python 3.12 দিয়ে কোডিং!") == ["python", "3", "12", "দিয়ে", "কোডিং"]
    assert tokenize("ড\u09bcা") == tokenize("ড়া") and tokenize("") == [] and tokenize("।?! , -") == []
    assert has_bengali_script("Python কী?") and not has_bengali_script("tumi kemon acho")
    assert corpus_has_bengali_script(["hello", "বাংলা খবর"]) and not corpus_has_bengali_script(
        ["desk lamp"]
    )
    assert is_cross_script_banglish("tumi kemon acho", corpus_has_bengali=True)
    assert not is_cross_script_banglish("তুমি কেমন আছো", corpus_has_bengali=True)
    assert not is_cross_script_banglish("wooden table", corpus_has_bengali=False)
    assert top_indices(np.array([1.0, 2.0]), 0).size == 0


def test_bm25_formula_scoring_paths_and_validation() -> None:
    allclose = np.testing.assert_allclose
    docs = [
        "ঢাকা বাংলাদেশের রাজধানী ঢাকা",
        "চট্টগ্রাম বাংলাদেশের বন্দর নগরী",
        "coffee table Python modern",
        "wooden dining table chair",
    ]
    k1, b = 1.5, 0.75
    index = BM25Index(docs, k1=k1, b=b)
    assert index.num_docs == 4 and index.corpus_has_bengali and index.avgdl == pytest.approx(4.0)
    assert index.idf("ঢাকা") > index.idf("বাংলাদেশের") > 0.0 and index.idf("nonexistent") == 0.0
    assert index.idf("Python") == index.idf("python") > 0.0

    idf_dhaka, idf_bd = math.log1p(3.5 / 1.5), math.log1p(2.5 / 2.5)
    expected = np.array(
        [
            2 * idf_dhaka * (2 * (k1 + 1)) / (2 + k1) + idf_bd * (k1 + 1) / (1 + k1),
            idf_bd * (k1 + 1) / (1 + k1),
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )
    query = "ঢাকা ঢাকা বাংলাদেশের"
    dense = index.score_query(query)
    buf = np.full(len(docs), 99.0, dtype=np.float32)
    allclose(dense, expected, rtol=1e-5, atol=1e-6)
    allclose(index.score_query(query, out=buf), expected, rtol=1e-5, atol=1e-6)

    for q in (query, "ঢাকা", "wooden table", "unknown term"):
        full_scores = index.score_query(q)
        nz_ids, nz_vals, max_val = index.score_query_sparse(q, buf=buf)
        rec = np.zeros(len(docs), dtype=np.float32)
        rec[nz_ids] = nz_vals
        allclose(rec, full_scores, rtol=1e-6, atol=1e-6)
        assert max_val == pytest.approx(float(full_scores.max()))

    for cand in ([], [0], [3, 1, 0, 1]):
        arr = np.array(cand, dtype=np.intp)
        allclose(index.score_candidates(query, arr), dense[arr], rtol=1e-6, atol=1e-6)
    for bad_idx in ([4], [-1]):
        with pytest.raises(IndexError):
            index.score_candidates(query, np.array(bad_idx, dtype=np.intp))

    len_docs = ["apple", "apple " + "filler " * 20]
    s_b0 = BM25Index(len_docs, b=0.0).score_query("apple")
    s_b1 = BM25Index(len_docs, b=1.0).score_query("apple")
    assert s_b0[0] == pytest.approx(s_b0[1]) and s_b1[0] > s_b1[1]
    idx_k0 = BM25Index(["apple", "apple apple apple"], k1=0.0)
    s_k0 = idx_k0.score_query("apple")
    assert s_k0[0] == pytest.approx(s_k0[1]) == pytest.approx(idx_k0.idf("apple"))

    empty = BM25Index([])
    assert (
        empty.num_docs == 0
        and not empty.corpus_has_bengali
        and empty.score_query("x").shape == (0,)
    )
    assert BM25Index(["", "।?!"]).vocab_size == 0
    for bad in (-0.1, float("nan"), float("inf"), True):
        for kw in ({"weight": bad}, {"k1": bad}):
            with pytest.raises(ValueError):
                validate_bm25_params(**kw)
    for bad_b in (-0.01, 1.01, float("nan"), False):
        with pytest.raises(ValueError):
            validate_bm25_params(b=bad_b)


def test_fuse_scores_and_chunked_hybrid_top_k_parity() -> None:
    dense = np.array([0.8, 0.7, 0.6], dtype=np.float32)
    bm25 = np.array([0.0, 2.0, 4.0], dtype=np.float32)
    np.testing.assert_allclose(
        fuse_scores(dense, bm25, bm25_weight=0.5), [0.8, 0.95, 1.1], rtol=1e-6
    )
    np.testing.assert_array_equal(fuse_scores(dense, bm25, bm25_weight=0.5, gated=True), dense)
    np.testing.assert_array_equal(fuse_scores(dense, np.zeros_like(bm25), bm25_weight=0.5), dense)
    with pytest.raises(ValueError):
        fuse_scores(dense, bm25[:2], bm25_weight=0.5)

    rng = np.random.default_rng(42)
    vocab_bn = ["ঢাকা", "বাংলাদেশ", "নদী", "শিক্ষা", "বিজ্ঞান", "ইতিহাস"]
    vocab_en = ["model", "2025", "python"]
    num_docs = 37
    doc_texts = [
        " ".join(
            [
                *rng.choice(vocab_bn, size=int(rng.integers(2, 6))),
                *(rng.choice(vocab_en, size=1) if i % 4 == 0 else []),
            ]
        )
        for i in range(num_docs)
    ]
    doc_texts[5] = ""
    query_texts = [
        "ঢাকা বাংলাদেশ",
        "বিজ্ঞান",
        "ঢাকা ঢাকা নদী",
        "dhaka bangladesh 2025",
        "অজানাশব্দ",
        "python বিজ্ঞান",
        "",
    ]
    doc_vecs = np.round(rng.normal(size=(num_docs, 6)), 1).astype(np.float32)
    query_vecs = np.round(rng.normal(size=(len(query_texts), 6)), 1).astype(np.float32)
    doc_vecs[10] = doc_vecs[2]
    bm25_idx = BM25Index(doc_texts)

    for script_gate in (True, False):
        for w in (0.0, 0.25, 0.8):
            dense_mat = query_vecs @ doc_vecs.T
            full_fused = np.vstack(
                [
                    fuse_scores(
                        dense_mat[qi],
                        bm25_idx.score_query(qt),
                        bm25_weight=w,
                        gated=script_gate
                        and is_cross_script_banglish(qt, bm25_idx.corpus_has_bengali),
                    )
                    for qi, qt in enumerate(query_texts)
                ]
            )
            expected = np.argsort(-full_fused, axis=1, kind="stable")
            for k in (1, 3, 10, 50):
                for cs in (1, 13, 64):
                    actual = chunked_hybrid_top_k(
                        query_vecs,
                        doc_vecs,
                        query_texts,
                        bm25_idx,
                        bm25_weight=w,
                        k=k,
                        script_gate=script_gate,
                        chunk_size=cs,
                        query_chunk_size=2,
                    )
                    np.testing.assert_array_equal(actual, expected[:, : min(k, num_docs)])
    assert chunked_hybrid_top_k(
        query_vecs, doc_vecs[:0], query_texts, BM25Index([]), bm25_weight=0.3
    ).shape == (len(query_texts), 0)


def test_evaluate_dataset_hybrid_gating_and_precomputed_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ev(ds, emb, **kw):
        return evaluate_dataset(ds, emb, query_prefix="Q:", passage_prefix="P:", **kw)

    bn_ds = RetrievalDataset(
        {
            "gold": "পদ্মা সেতু বাংলাদেশের দীর্ঘতম সেতু",
            "dist": "যমুনা নদীর উপর নির্মিত রেলপথ",
            "o1": "ক্রিকেট বিশ্বকাপ",
        },
        {"q1": "পদ্মা সেতু"},
        {"q1": {"gold": 1, "dist": 0}},
        {"source": "bn"},
    )
    bn_embed = dict_embedder(
        {
            "Q:পদ্মা সেতু": [1, 0],
            "P:পদ্মা সেতু বাংলাদেশের দীর্ঘতম সেতু": [0.75, 0.66],
            "P:যমুনা নদীর উপর নির্মিত রেলপথ": [0.85, 0.52],
            "P:ক্রিকেট বিশ্বকাপ": [0.1, 0.99],
        }
    )
    for mode in ("full", "judged"):
        assert ev(bn_ds, bn_embed, candidate_mode=mode)["ndcg@10"] == pytest.approx(
            1 / math.log2(3)
        )
        hyb = ev(bn_ds, bn_embed, candidate_mode=mode, bm25_weight=0.3)
        assert hyb["ndcg@10"] == 1.0 and hyb["bm25_gated_queries"] == 0

    bl_ds = RetrievalDataset(
        {"gold": "ঢাকার আবহাওয়া খুব সুন্দর", "dist": "নির্বাচন রিপোর্ট 2025 সালে প্রকাশিত"},
        {"q1": "dhaka abohawa 2025"},
        {"q1": {"gold": 1, "dist": 0}},
        {"source": "bl"},
    )
    bl_embed = dict_embedder(
        {
            "Q:dhaka abohawa 2025": [1, 0],
            "P:ঢাকার আবহাওয়া খুব সুন্দর": [0.9, 0.43],
            "P:নির্বাচন রিপোর্ট 2025 সালে প্রকাশিত": [0.7, 0.71],
        }
    )
    built: list[Any] = []
    real_bm25 = eval_retrieval.BM25Index
    monkeypatch.setattr(
        eval_retrieval, "BM25Index", lambda *a, **k: (built.append(1), real_bm25(*a, **k))[1]
    )
    assert ev(bl_ds, bl_embed)["ndcg@10"] == 1.0 and built == []
    gated = ev(bl_ds, bl_embed, bm25_weight=0.5, bm25_script_gate=True)
    assert gated["ndcg@10"] == 1.0 and gated["bm25_gated_queries"] == 1 and built == []
    ungated = ev(bl_ds, bl_embed, bm25_weight=0.5, bm25_script_gate=False)
    assert ungated["ndcg@10"] == pytest.approx(1 / math.log2(3)) and len(built) == 1

    with pytest.raises(ValueError, match="docs, expected"):
        ev(bl_ds, bl_embed, bm25_weight=0.3, precomputed_bm25=real_bm25(["only one"]))
    with pytest.raises(ValueError, match="do not match requested"):
        ev(
            bl_ds,
            bl_embed,
            bm25_weight=0.3,
            bm25_k1=1.2,
            precomputed_bm25=real_bm25(["a", "b"], k1=1.5),
        )
    nan_embed = dict_embedder(
        {
            "Q:dhaka abohawa 2025": [float("nan"), 0.0],
            "P:ঢাকার আবহাওয়া খুব সুন্দর": [0.9, 0.43],
            "P:নির্বাচন রিপোর্ট 2025 সালে প্রকাশিত": [0.7, 0.71],
        }
    )
    assert ev(bl_ds, nan_embed)["errors"] == 1


def test_eval_and_benchmark_suite_cli_hybrid_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stage_retrieval(
        tmp_path / "sources" / "mini",
        docs=[("gold", "পদ্মা সেতু বাংলাদেশ"), ("dist", "যমুনা নদী")],
        queries=[("q1", "পদ্মা সেতু")],
        qrels=[("q1", "gold", 1)],
    )
    out_dir, real_load = tmp_path / "out", eval_retrieval.load_dataset
    emb_mini = dict_embedder(
        {"পদ্মা সেতু": [1, 0], "পদ্মা সেতু বাংলাদেশ": [0.7, 0.71], "যমুনা নদী": [0.85, 0.52]}
    )
    for mod, attr, val in (
        (eval_retrieval, "OUTPUT_DIR", out_dir),
        (
            eval_retrieval,
            "load_dataset",
            lambda s, qf=None: real_load(s, qf, sources_root=tmp_path / "sources"),
        ),
        (eval_retrieval, "load_encoder", lambda *a, **k: (emb_mini, encoder_stats())),
    ):
        monkeypatch.setattr(mod, attr, val)

    base = dict(source="mini", model="toy-model", query_prefix="", passage_prefix="")
    eval_retrieval.main(cli_args(**base, bm25_weight=0.4, bm25_k1=1.2, bm25_b=0.6))
    rep = read_json(out_dir / "toy-model__mini__queries__full__bm25w0.4_k11.2_b0.6.json")
    assert rep["ndcg@10"] == 1.0 and (
        rep["bm25_weight"],
        rep["bm25_k1"],
        rep["bm25_b"],
        rep["bm25_script_gate"],
    ) == (0.4, 1.2, 0.6, True)
    assert rep["query_file_sha256"] and rep["documents_file_sha256"] and rep["qrels_file_sha256"]
    eval_retrieval.main(cli_args(**base, bm25_weight=0.4, no_bm25_script_gate=True))
    assert not read_json(out_dir / "toy-model__mini__queries__full__bm25w0.4_nogate.json")[
        "bm25_script_gate"
    ]
    eval_retrieval.main(cli_args(**base))
    assert read_json(out_dir / "toy-model__mini__queries__full.json")["bm25_weight"] == 0.0
    for bad in ({"bm25_weight": -0.1}, {"bm25_weight": "nan"}, {"bm25_k1": -1}, {"bm25_b": 1.5}):
        with pytest.raises(SystemExit) as exc:
            eval_retrieval.main(cli_args(source="mini", **bad))
        assert exc.value.code == 2

    def suite_load(source: str, query_file=None) -> RetrievalDataset:
        fn = Path(query_file or "queries.jsonl")
        if source == "wands-en":
            docs, qs = (
                {"gold": "wooden coffee table", "dist": "plastic lamp shade"},
                {"q": "coffee table"},
            )
        elif source in {"banglatlit-bn-test", "dakshina-bn-test"} or (
            source == "belebele-bn" and fn.name == "queries_latn.jsonl"
        ):
            docs, qs = {"gold": "বাংলা বই পড়া", "dist": "নতুন গল্প 2025"}, {"q": "bangla boi 2025"}
        else:
            docs, qs = {"gold": "বাংলা বই পড়া", "dist": "নতুন গল্প 2025"}, {"q": "বাংলা বই"}
        return RetrievalDataset(
            docs, qs, {"q": {"gold": 1}}, {"source": source, "query_file": str(fn)}
        )

    s_vecs = {
        "coffee table": [1, 0],
        "wooden coffee table": [0.75, 0.66],
        "plastic lamp shade": [0.85, 0.52],
        "বাংলা বই": [1, 0],
        "bangla boi 2025": [0, 1],
        "বাংলা বই পড়া": [0.75, 0.9],
        "নতুন গল্প 2025": [0.85, 0.7],
    }
    builds: list[int] = []
    real_s, real_e = benchmark_suite.BM25Index, eval_retrieval.BM25Index
    for mod, attr, val in (
        (benchmark_suite, "load_dataset", suite_load),
        (benchmark_suite, "load_encoder", lambda *a, **k: (dict_embedder(s_vecs), encoder_stats())),
        (
            benchmark_suite,
            "BM25Index",
            lambda docs, **k: (builds.append(len(docs)), real_s(docs, **k))[1],
        ),
        (
            eval_retrieval,
            "BM25Index",
            lambda docs, **k: (builds.append(len(docs)), real_e(docs, **k))[1],
        ),
    ):
        monkeypatch.setattr(mod, attr, val)

    common = dict(
        model="toy-model", query_prefix="", passage_prefix="", suite="fast", output_dir=tmp_path
    )
    benchmark_suite.main(cli_args(**common, tag="dense"))
    assert builds == []
    benchmark_suite.main(cli_args(**common, bm25_weight=0.5, bm25_k1=1.4, bm25_b=0.7, tag="hybrid"))
    assert len(builds) == 3
    hyb = read_json(tmp_path / "hybrid.json")
    assert (
        hyb["summary"]["bangla_native_mean_ndcg10"] == 1.0
        and hyb["summary"]["wands_en_ndcg10"] == 1.0
        and hyb["bm25_weight"] == 0.5
        and hyb["bm25_gated_queries"] == 3
    )
    assert hyb["hybrid"] == {
        "bm25_weight": 0.5,
        "bm25_k1": 1.4,
        "bm25_b": 0.7,
        "bm25_script_gate": True,
        "bm25_gated_queries": 3,
    }

    benchmark_suite.main(
        cli_args(**common, bm25_weight=0.5, no_bm25_script_gate=True, tag="hybrid-nogate")
    )
    nogate = read_json(tmp_path / "hybrid-nogate.json")
    assert nogate["bm25_script_gate"] is False and nogate["bm25_gated_queries"] == 0

    runs = install_fake_wandb(monkeypatch)
    benchmark_suite.main(
        cli_args(
            **{**common, "suite": "full"},
            tag="full-logged",
            wandb_project="proj",
            wandb_group="exp",
        )
    )
    full = read_json(tmp_path / "full-logged.json")
    synthetic = "miracl-bn-dev-synthetic-banglish-v2"
    assert synthetic not in hyb["benchmarks"] and full["benchmarks"][synthetic]["synthetic"] is True
    # First shared-corpus benchmark counts encoded docs; second reuses them (0).
    assert (
        full["benchmarks"]["belebele-bn"]["num_encoded_documents"] == 2
        and full["benchmarks"]["belebele-bn-latn"]["num_encoded_documents"] == 0
        and full["benchmarks"]["miracl-bn-dev"]["num_encoded_documents"] == 2
        and full["benchmarks"][synthetic]["num_encoded_documents"] == 0
    )
    assert full["work_items"] == 12 + 8 * 3
    (run,) = runs
    assert (
        run.init["project"] == "proj"
        and run.init["job_type"] == "eval"
        and run.finished
        and run.logs[0][1]["summary/num_benchmarks"] == 8
    )

    capsys.readouterr()
    benchmark_suite.main(
        [
            "--compare",
            str(tmp_path / "dense.json"),
            str(tmp_path / "hybrid.json"),
            str(tmp_path / "full-logged.json"),
        ]
    )
    out = capsys.readouterr().out
    assert (
        "bm25_weight" in out
        and "0.5000" in out
        and "bm25_gated_queries" in out
        and synthetic in out
    )
    # Warn when comparing two reports whose provenance hashes differ or are missing.
    altered = read_json(tmp_path / "dense.json")
    altered["benchmarks"]["belebele-bn"]["query_file_sha256"] = "a" * 64
    hyb["benchmarks"]["belebele-bn"]["query_file_sha256"] = "b" * 64
    altered["benchmarks"]["belebele-bn"]["documents_file_sha256"] = "c" * 64
    hyb["benchmarks"]["belebele-bn"]["documents_file_sha256"] = "d" * 64
    altered["benchmarks"]["belebele-bn"]["qrels_file_sha256"] = "e" * 64
    md = benchmark_suite.render_markdown([altered, hyb])
    assert (
        "query_file_sha256 differs" in md
        and "documents_file_sha256 differs" in md
        and "qrels_file_sha256 unknown" in md
        and "query_file_sha256 unknown" in md
    )
    # Verify pairs.jsonl sources also populate query_file_sha256.
    pairs_dir = tmp_path / "sources" / "pairs-mini"
    pairs_dir.mkdir(parents=True)
    (pairs_dir / "pairs.jsonl").write_text(
        '{"id":"1","bn":"বাংলা","banglish":"bangla"}\n', encoding="utf-8"
    )
    (pairs_dir / "manifest.json").write_text('{"files":{"pairs.jsonl":{}}}', encoding="utf-8")
    assert real_load("pairs-mini", sources_root=tmp_path / "sources").provenance[
        "query_file_sha256"
    ]
    benchmark_suite.main(cli_args(**common, bm25_weight=0.25))
    assert (tmp_path / "toy-model__fast__bm25w0.25.json").is_file()
    benchmark_suite.main(cli_args(**common, bm25_weight=0.25, bm25_k1=1.2, bm25_b=0.6))
    assert (tmp_path / "toy-model__fast__bm25w0.25_k11.2_b0.6.json").is_file()
