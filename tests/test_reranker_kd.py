"""Stored cross-encoder scores: negative selection, score_pairs, and listwise/MarginMSE KD."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.check_leakage import EvalDenyIndex
from scripts.common import write_jsonl
from scripts.sanitize_training_inputs import clean_rows
from scripts.score_reranker import score_pairs, select_negatives
from tests.conftest import c_row, cli_args, read_json, read_jsonl, save_tiny_roberta

VECTORS = {
    "q0": [1.0, 0.0],
    "p0": [0.8, 0.6],
    "n0": [0.6, 0.8],
    "n1": [0.0, 1.0],
    "q1": [0.0, 1.0],
    "p1": [0.6, 0.8],
}


def _rows(neg_scores: list[float]) -> list[dict]:
    return [
        c_row("0", "q0", "p0", ["n0", "n1"], teacher_pos_score=10.0, teacher_neg_scores=neg_scores),
        c_row("1", "q1", "p1"),
    ]


def test_select_negatives_and_real_score_pairs_batching() -> None:
    torch = pytest.importorskip("torch")
    assert select_negatives(
        5.0,
        {"near-dup": 4.8, "hard": 3.0, "mid": 1.0, "easy": -5.0, "above": 6.0},
        keep=2,
        margin=0.5,
    ) == (["hard", "mid"], [3.0, 1.0], 2)

    class Batch(dict):
        def to(self, _dev):
            return self

    class DummyTok:
        def __call__(self, qs, ps, **kwargs):
            return Batch(
                lens=torch.tensor(
                    [len(q) + len(p) for q, p in zip(qs, ps, strict=True)], dtype=torch.float32
                )
            )

    class DummyModel:
        def __call__(self, lens):
            return SimpleNamespace(logits=torch.where(lens > 10, torch.tensor(float("nan")), lens))

    scored, errors, _ = score_pairs(
        DummyModel(),
        DummyTok(),
        [("a", "bb"), ("long query", "long passage"), ("x", "y")],
        max_length=32,
        batch_size=2,
        device="cpu",
    )
    assert (
        errors == 1
        and scored[0] == pytest.approx(3.0)
        and math.isnan(scored[1])
        and scored[2] == pytest.approx(2.0)
    )


def test_stored_margin_mse_listwise_kd_and_padding_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from banglatok_embed.losses import listwise_kd_loss
    from scripts import train_teacher

    monkeypatch.setattr(
        train_teacher,
        "encode_texts",
        lambda m, tok, texts, **k: torch.tensor([VECTORS[t] for t in texts], requires_grad=True),
    )
    kw = dict(device="cpu", max_length=16, temperature=0.05, max_negatives=7)
    plain = train_teacher.contrastive_batch_loss(None, None, _rows([6.0, -6.0]), **kw).item()

    def stored_mse(negs: list[float]) -> float:
        return (
            train_teacher.contrastive_batch_loss(
                None, None, _rows(negs), margin_mse_weight=1.0, teacher_score_scale=0.05, **kw
            ).item()
            - plain
        )

    assert stored_mse([6.0, -6.0]) == pytest.approx(0.0, abs=1e-6)
    assert stored_mse([6.0, -2.0]) == pytest.approx(0.02, abs=1e-6)

    def lkd_loss(pos: float, negs: list[float], **extra) -> float:
        rows = _rows(negs)
        rows[0]["teacher_pos_score"] = pos
        return train_teacher.contrastive_batch_loss(
            None, None, rows, teacher_score_scale=0.05, **kw, **extra
        ).item()

    lkd = dict(listwise_kd_weight=1.0, kd_temperature=0.05)
    assert lkd_loss(0.8, [0.6, 0.0], **lkd) - lkd_loss(0.8, [0.6, 0.0]) == pytest.approx(
        0.0, abs=1e-6
    )
    t_log = torch.log_softmax(torch.tensor([0.0, 0.6, 0.8]) / 0.05, 0)
    s_log = torch.log_softmax(torch.tensor([0.8, 0.6, 0.0]) / 0.05, 0)
    assert lkd_loss(0.0, [0.6, 0.8], **lkd) - lkd_loss(0.8, [0.6, 0.0]) == pytest.approx(
        (t_log.exp() * (t_log - s_log)).sum().item(), rel=1e-5
    )

    off, half, full = (lkd_loss(0.8, [0.6, 0.0], info_nce_weight=w) for w in (0.0, 0.5, 1.0))
    assert 0 < off < full and half == pytest.approx((off + full) / 2, rel=1e-6)

    student = torch.tensor([[2.0, 1.0, 0.0], [3.0, -1.0, 99.0]], requires_grad=True)
    teacher = torch.tensor([[2.0, 1.0, 0.0], [3.0, -1.0, -99.0]])
    loss = listwise_kd_loss(
        student, teacher, torch.tensor([[True, True, True], [True, True, False]])
    )
    loss.backward()
    assert (
        loss.item() == pytest.approx(0.0, abs=1e-6)
        and torch.isfinite(student.grad).all()
        and student.grad[1, 2] == 0
    )
    with pytest.raises(ValueError, match="2D"):
        listwise_kd_loss(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]), torch.tensor([1, 1]))


def test_sanitize_keeps_aligned_grades_and_teacher_scores(tmp_path: Path) -> None:
    index = EvalDenyIndex()
    index.add("eval-x", "doc", "d1", "bad leaked negative passage text")
    src = tmp_path / "contrastive.jsonl"
    write_jsonl(
        src,
        [
            c_row(
                "r1",
                "clean query",
                "clean positive",
                ["good neg 1", "bad leaked negative passage text", "good neg 2"],
                lang="en",
                source="esci-graded",
                grades=[2, 1, 0],
                teacher_neg_scores=[1.5, 0.5, -2.0],
            )
        ],
    )
    removed: Counter[str] = Counter()
    kept = list(clean_rows(src, "contrastive", index, removed))
    assert removed["negatives"] == 1 and kept[0]["negatives"] == ["good neg 1", "good neg 2"]
    assert kept[0]["grades"] == [2, 0] and kept[0]["teacher_neg_scores"] == [1.5, -2.0]


def test_stored_mode_trains_tiny_student_and_handles_null_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    single_thread_torch,
) -> None:
    torch = single_thread_torch
    pytest.importorskip("transformers")
    from banglatok_embed.student import STUDENT_PRESETS, StudentConfig
    from scripts import train_student_contrastive, train_teacher

    monkeypatch.setitem(STUDENT_PRESETS, "tiny", StudentConfig(1, 16, 4))
    student_dir = tmp_path / "student"
    torch.manual_seed(0)
    model, tok = save_tiny_roberta(student_dir, hidden=16, heads=4)
    model.config.student_preset = "tiny"
    model.save_pretrained(student_dir)

    unscored = [c_row("1", "বাংলা ১", "উত্তর ১", ["ভুল ১"]), c_row("2", "বাংলা ২", "উত্তর ২")]
    scored = c_row(
        "3",
        "বাংলা ৩",
        "উত্তর ৩",
        ["ভুল ২", "ভুল ৩"],
        teacher_pos_score=7.0,
        teacher_neg_scores=[1.0, -4.0],
    )
    kw = dict(device="cpu", max_length=16, temperature=0.05, max_negatives=7)
    stored = dict(margin_mse_weight=1.0, teacher_score_scale=0.05)

    def run_grad(rows, **extra):
        model.eval()
        model.zero_grad()
        loss = train_teacher.contrastive_batch_loss(model, tok, rows, **kw, **extra)
        loss.backward()
        return loss.item(), model.embeddings.word_embeddings.weight.grad.detach().clone()

    p_loss, p_grad = run_grad(unscored)
    s_loss, s_grad = run_grad(unscored, **stored)
    assert (
        s_loss == pytest.approx(p_loss)
        and torch.allclose(s_grad, p_grad)
        and p_grad.abs().sum() > 0
    )
    m_plain, _ = run_grad([*unscored, scored])
    m_stored, m_grad = run_grad([*unscored, scored], **stored)
    assert m_stored > m_plain and torch.isfinite(m_grad).all()

    train_path, out_dir = tmp_path / "train.jsonl", tmp_path / "out"
    write_jsonl(
        train_path,
        [
            c_row(
                "r1",
                "বাংলা প্রশ্ন",
                "সঠিক উত্তর",
                ["ভুল ১", "ভুল ২"],
                source="miracl-bn-train",
                teacher_pos_score=6.0,
                teacher_neg_scores=[1.0, -3.0],
            ),
            c_row(
                "r2",
                "দ্বিতীয় প্রশ্ন",
                "দ্বিতীয় উত্তর",
                ["অন্য ভুল"],
                source="miracl-bn-train",
                teacher_pos_score=None,
                teacher_neg_scores=None,
            ),
        ],
    )
    train_student_contrastive.main(
        cli_args(
            output_dir=out_dir,
            train_data=train_path,
            student=student_dir,
            teacher_scores="stored",
            listwise_kd_weight=1.0,
            info_nce_weight=0.5,
            max_negatives=2,
            batch_size=2,
            grad_accum_steps=1,
            epochs=2,
            max_steps=1,
            max_length=16,
            device="cpu",
            precision="fp32",
        )
    )
    assert "stored teacher scores: 1/2 eligible rows (50.0%)" in capsys.readouterr().out
    assert read_json(out_dir / "training_manifest.json")["models"]["teacher"] == {
        "scores": "stored",
        "margin_mse_weight": 0.0,
        "score_scale": 0.05,
        "listwise_kd_weight": 1.0,
        "kd_temperature": 1.0,
        "info_nce_weight": 0.5,
        "skip_banglish": False,
    }

    # Stored mode must fail fast before loading the student when no eligible rows exist.
    monkeypatch.setattr(
        train_student_contrastive,
        "load_student_checkpoint",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must fail before loading student")),
    )
    no_scores = tmp_path / "unscored.jsonl"
    write_jsonl(no_scores, [c_row("u1", "বাংলা প্রশ্ন", "সঠিক উত্তর", ["ভুল ১"])])
    banglish_only = tmp_path / "banglish_only.jsonl"
    write_jsonl(
        banglish_only,
        [
            c_row(
                "b1",
                "bangla proshno",
                "sothik uttor",
                ["bhul 1"],
                lang="banglish",
                teacher_pos_score=4.0,
                teacher_neg_scores=[1.0],
            )
        ],
    )
    for bad_path, extra in ((no_scores, {}), (banglish_only, {"teacher_skip_banglish": True})):
        with pytest.raises(ValueError, match="0 eligible scored rows"):
            train_student_contrastive.main(
                cli_args(
                    output_dir=tmp_path / "out-empty",
                    train_data=bad_path,
                    student=student_dir,
                    teacher_scores="stored",
                    listwise_kd_weight=1.0,
                    max_negatives=2,
                    batch_size=1,
                    grad_accum_steps=1,
                    epochs=1,
                    max_steps=1,
                    max_length=16,
                    device="cpu",
                    precision="fp32",
                    **extra,
                )
            )


def test_teacher_calls_disable_autocast_while_student_stays_under_autocast() -> None:
    torch = pytest.importorskip("torch")
    from scripts.distill_student import Teacher, distillation_batch_loss
    from scripts.train_teacher import contrastive_batch_loss

    class StubTok:
        model_max_length = 16

        def __call__(self, texts, **_kwargs):
            ids = torch.tensor([[len(t), idx + 1] for idx, t in enumerate(texts)], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    class StubEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            self.calls: list[tuple[bool, torch.dtype]] = []

        def forward(self, input_ids, attention_mask):
            x = input_ids.float().unsqueeze(-1).expand(-1, -1, 4)
            out = self.proj(x)
            self.calls.append((torch.is_autocast_enabled("cpu"), out.dtype))
            return SimpleNamespace(last_hidden_state=out)

    torch.manual_seed(0)
    student, teacher = StubEncoder(), StubEncoder().requires_grad_(False).eval()
    tok = StubTok()

    def assert_isolated(run_loss) -> None:
        student.calls.clear()
        teacher.calls.clear()
        student.zero_grad()
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss = run_loss()
        loss.backward()
        assert student.calls and all(
            enabled and dtype == torch.bfloat16 for enabled, dtype in student.calls
        )
        assert teacher.calls and all(
            not enabled and dtype == torch.float32 for enabled, dtype in teacher.calls
        )
        assert (
            student.proj.weight.grad is not None and torch.isfinite(student.proj.weight.grad).all()
        )

    c_rows = [c_row("0", "q0", "p0", ["n0"]), c_row("1", "q1", "p1", ["n1"])]
    assert_isolated(
        lambda: contrastive_batch_loss(
            student,
            tok,
            c_rows,
            device="cpu",
            max_length=16,
            temperature=0.05,
            max_negatives=2,
            teacher=(teacher, tok),
            margin_mse_weight=1.0,
        )
    )
    assert_isolated(
        lambda: distillation_batch_loss(
            student,
            tok,
            [Teacher(teacher, tok, "mean", 1.0, "none")],
            [{"text": "বাংলা প্রশ্ন"}, {"text": "দ্বিতীয় প্রশ্ন"}],
            [0, 1],
            device="cpu",
            max_length=16,
            projection=None,
            prefix_mode="none",
            mse_weight=1.0,
            cos_weight=0.0,
            sim_weight=0.0,
        )
    )


@pytest.mark.parametrize(
    ("extra", "expected_error"),
    [
        ("--teacher-scores stored", "--margin-mse-weight or --listwise-kd-weight"),
        (
            "--teacher-scores stored --info-nce-weight 0.5",
            "--margin-mse-weight or --listwise-kd-weight",
        ),
        (
            "--teacher-scores stored --listwise-kd-weight 1.0 --max-negatives 0",
            "--max-negatives > 0",
        ),
        ("--teacher m --margin-mse-weight 0.5 --max-negatives 0", "--max-negatives > 0"),
        (
            "--teacher-scores stored --listwise-kd-weight 1.0 --teacher-revision a",
            "--teacher-revision",
        ),
        (
            "--teacher-scores stored --listwise-kd-weight 1.0 --teacher-dtype bf16",
            "--teacher-dtype",
        ),
        ("--teacher-scores stored --listwise-kd-weight 1.0 --teacher m", "drop --teacher"),
    ],
)
def test_train_student_contrastive_rejects_invalid_teacher_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: str, expected_error: str
) -> None:
    from scripts.train_student_contrastive import main as student_main

    base = cli_args(
        output_dir=tmp_path / "out", train_data=tmp_path / "t.jsonl", student=tmp_path / "s"
    )
    with pytest.raises(SystemExit) as exc:
        student_main([*base, *extra.split()])
    assert exc.value.code == 2 and expected_error in capsys.readouterr().err


def test_jsonl_data_validates_teacher_score_fields_symmetrically(tmp_path: Path) -> None:
    from scripts.train_teacher import open_jsonl

    base = c_row("1", "q", "p", ["n1", "n2"])
    valid = tmp_path / "valid.jsonl"
    write_jsonl(
        valid,
        [
            base,
            {**base, "id": "2", "teacher_pos_score": None, "teacher_neg_scores": None},
            {**base, "id": "3", "teacher_pos_score": 4.5, "teacher_neg_scores": [1.0, -2.0]},
            {
                **base,
                "id": "4",
                "negatives": [],
                "teacher_pos_score": 2.0,
                "teacher_neg_scores": [],
            },
            {
                **base,
                "id": "5",
                "lang": "banglish",
                "teacher_pos_score": 3.0,
                "teacher_neg_scores": [0.5, -1.0],
            },
        ],
    )
    with open_jsonl(valid, schema="contrastive") as data:
        assert len(data) == 5 and data.scored_rows == 2 and data.scored_non_banglish_rows == 1

    for idx, (extra, match) in enumerate(
        [
            ({"teacher_pos_score": 5.0, "teacher_neg_scores": [1.0]}, "teacher_neg_scores"),
            ({"teacher_neg_scores": [1.0, 2.0]}, "requires teacher_neg_scores"),
            ({"teacher_pos_score": 5.0}, "requires teacher_neg_scores"),
            ({"teacher_pos_score": True, "teacher_neg_scores": [1.0, 2.0]}, "teacher_pos_score"),
            ({"teacher_pos_score": 5.0, "teacher_neg_scores": [1.0, False]}, "teacher_neg_scores"),
            ({"teacher_pos_score": 5.0, "teacher_neg_scores": "bad"}, "teacher_neg_scores"),
        ]
    ):
        bad = tmp_path / f"bad_{idx}.jsonl"
        write_jsonl(bad, [{**base, **extra}])
        with pytest.raises(ValueError, match=match):
            open_jsonl(bad, schema="contrastive")


def test_score_reranker_drops_failed_and_low_best_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from scripts import score_reranker

    inp, out = tmp_path / "contrastive.jsonl", tmp_path / "scored.jsonl"
    write_jsonl(
        inp,
        [
            c_row(
                "r-ok",
                "q-ok",
                "p-ok",
                ["n-i", "n-s", "n-c", "p-known"],
                source="miracl-bn-train",
                grades=[0, 2, 1, 0],
            ),
            c_row("r-known", "q-ok", "p-known", [], source="miracl-bn-train"),
            c_row("r-low", "q-low", "p-low", ["n-low"], source="miracl-bn-train"),
            c_row("r-nan", "q-nan", "p-nan", ["n-nan"], source="miracl-bn-train"),
            c_row("r-pass", "q-pass", "p-pass", ["n-pass"], lang="en", source="esci-en"),
        ],
    )
    dummy = SimpleNamespace(eval=lambda: None)
    dummy.to = lambda **k: dummy
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: object())
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: dummy),
    )
    score_map = {
        ("q-ok", "p-ok"): 4.0,
        ("q-ok", "n-i"): 1.0,
        ("q-ok", "n-s"): 3.8,  # false negative (>= 4.0 - 0.5)
        ("q-ok", "n-c"): 2.0,
        ("q-ok", "p-known"): 5.0,
        ("q-low", "p-low"): -5.0,
        ("q-low", "n-low"): -6.0,
        ("q-nan", "p-nan"): math.nan,
        ("q-nan", "n-nan"): 1.0,
    }
    monkeypatch.setattr(
        score_reranker,
        "score_pairs",
        lambda m, tok, pairs, **k: (
            [score_map[p] for p in pairs],
            sum(math.isnan(score_map[p]) for p in pairs),
            0.01,
        ),
    )

    score_reranker.main(
        cli_args(
            input=inp,
            output=out,
            sources="miracl-bn-train",
            langs="bn",
            min_best_score=0.0,
            device="cpu",
        )
    )
    written = read_jsonl(out)
    assert [r["id"] for r in written] == ["r-ok", "r-known", "r-pass"]
    assert written[0]["negatives"] == ["n-c", "n-i"] and written[0]["grades"] == [1, 0]
    assert (
        written[0]["teacher_pos_score"] == pytest.approx(4.0)
        and "teacher_pos_score" not in written[2]
    )
    manifest = read_json(tmp_path / "scored.manifest.json")
    c = manifest["counts"]
    assert not manifest["filters"]["scored_only"] and manifest["filters"]["max_rows"] is None
    assert manifest["output"]["records"] == 3
    assert (
        c["rows_scored"],
        c["rows_passthrough"],
        c["excluded_known_positives"],
        c["low_best_score_rows_dropped"],
        c["error_rows_dropped"],
    ) == (2, 1, 1, 1, 1)

    # Verify load_mining_pool excludes held-out articles and eval-deny matches.
    from tests.test_split_builder import _make_sources

    sources, exact = _make_sources(tmp_path / "mine")
    c_path = sources / "miracl-bn-corpus" / "documents.jsonl"
    long_clean = "একটি দীর্ঘ পরিষ্কার বাংলা অনুচ্ছেদ যা খনন করার জন্য সম্পূর্ণ উপযুক্ত এবং নিরাপদ।"
    write_jsonl(
        c_path,
        [
            *read_jsonl(c_path),
            {"id": "hold-page#9", "text": long_clean + " হেল্ড আর্টিকেল।"},
            {
                "id": "999#0",
                "text": "amber birch cedar dogwood elm fir gum hazel ivy juniper kapok larch",
            },
            {"id": "998#0", "text": long_clean},
        ],
    )
    pool, _, p_stats = score_reranker.load_mining_pool(sources)
    assert pool == [long_clean] and p_stats["held_out_article"] == 1 and p_stats["deny_match"] == 2

    # Verify --mine-k > 0 mines from the pool, drops grades on mined negs, and records max_rows.
    torch = pytest.importorskip("torch")
    from scripts import train_teacher

    miner_stub = SimpleNamespace(config=SimpleNamespace(hidden_size=2), eval=lambda: None)
    monkeypatch.setattr(
        train_teacher, "load_hf", lambda *a, **k: (miner_stub, object(), {"model_id": "m"})
    )
    monkeypatch.setattr(
        score_reranker,
        "encode",
        lambda m, tok, texts, **k: torch.ones((len(texts), 2), dtype=torch.float32),
    )
    score_map[("q-ok", long_clean)] = 3.0
    mined_out = tmp_path / "mined.jsonl"
    score_reranker.main(
        cli_args(
            input=inp,
            output=mined_out,
            sources="miracl-bn-train",
            langs="bn",
            mine_k=1,
            max_rows=1,
            sources_dir=sources,
            device="cpu",
        )
    )
    mined_rows = read_jsonl(mined_out)
    assert mined_rows[0]["negatives"][0] == long_clean and "grades" not in mined_rows[0]
    mined_m = read_json(tmp_path / "mined.manifest.json")
    assert mined_m["counts"]["mined_candidates_added"] == 1 and mined_m["filters"]["max_rows"] == 1

    # Empty mining pool exits before loading the miner model.
    monkeypatch.setattr(
        train_teacher,
        "load_hf",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("miner must not load on empty pool")),
    )
    write_jsonl(c_path, [{"id": "hold-page#9", "text": long_clean}])
    with pytest.raises(SystemExit, match="mining pool is empty"):
        score_reranker.main(
            cli_args(
                input=inp,
                output=tmp_path / "empty-mine.jsonl",
                sources="miracl-bn-train",
                langs="bn",
                mine_k=1,
                max_rows=1,
                sources_dir=sources,
                device="cpu",
            )
        )
