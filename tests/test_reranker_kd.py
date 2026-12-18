"""Stored cross-encoder scores: negative selection and MarginMSE in the contrastive loss."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.score_reranker import select_negatives


def test_select_negatives_drops_false_negatives_and_keeps_hardest() -> None:
    candidates = {"near-dup": 4.8, "hard": 3.0, "mid": 1.0, "easy": -5.0, "above": 6.0}
    negatives, scores, dropped = select_negatives(5.0, candidates, keep=2, margin=0.5)
    assert negatives == ["hard", "mid"]
    assert scores == [3.0, 1.0]
    assert dropped == 2


VECTORS = {
    "q0": [1.0, 0.0],
    "p0": [0.8, 0.6],
    "n0": [0.6, 0.8],
    "n1": [0.0, 1.0],
    "q1": [0.0, 1.0],
    "p1": [0.6, 0.8],
}


def _rows(neg_scores: list[float]) -> list[dict]:
    # Student cosine margins for q0: pos-n0 = 0.2, pos-n1 = 0.8.
    return [
        {
            "query": "q0",
            "positive": "p0",
            "negatives": ["n0", "n1"],
            "lang": "bn",
            "teacher_pos_score": 10.0,
            "teacher_neg_scores": neg_scores,
        },
        {"query": "q1", "positive": "p1", "negatives": [], "lang": "bn"},
    ]


def test_stored_margin_mse_is_zero_only_when_scaled_teacher_margins_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts import train_teacher

    def encode(model, tokenizer, texts, **kwargs):
        return torch.tensor([VECTORS[t] for t in texts], requires_grad=True)

    monkeypatch.setattr(train_teacher, "encode_texts", encode)
    kwargs = {"device": "cpu", "max_length": 16, "temperature": 0.05, "max_negatives": 7}
    plain = train_teacher.contrastive_batch_loss(None, None, _rows([6.0, -6.0]), **kwargs).item()

    def stored(neg_scores: list[float]) -> float:
        loss = train_teacher.contrastive_batch_loss(
            None,
            None,
            _rows(neg_scores),
            margin_mse_weight=1.0,
            teacher_score_scale=0.05,
            **kwargs,
        )
        return loss.item() - plain

    # 0.05 * (10 - 6) = 0.2 and 0.05 * (10 + 6) = 0.8 match the student margins.
    assert stored([6.0, -6.0]) == pytest.approx(0.0, abs=1e-6)
    # Teacher margins 0.2 and 0.6 against student 0.2 and 0.8: MSE = 0.04 / 2.
    assert stored([6.0, -2.0]) == pytest.approx(0.02, abs=1e-6)


def test_listwise_kd_matches_kl_and_weights_only_scored_rows_info_nce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts import train_teacher

    monkeypatch.setattr(
        train_teacher,
        "encode_texts",
        lambda model, tokenizer, texts, **kwargs: torch.tensor([VECTORS[t] for t in texts]),
    )
    kwargs = {"device": "cpu", "max_length": 16, "temperature": 0.05, "max_negatives": 7}

    def loss(pos: float, negs: list[float], **extra) -> float:
        rows = _rows(negs)
        rows[0]["teacher_pos_score"] = pos
        return train_teacher.contrastive_batch_loss(
            None, None, rows, teacher_score_scale=0.05, **kwargs, **extra
        ).item()

    plain = loss(0.8, [0.6, 0.0])
    # Student cosines for q0 are p0 0.8, n0 0.6, n1 0.0; at kd temperature 0.05 equal to the
    # InfoNCE temperature, identical teacher scores give zero KL.
    lkd = {"listwise_kd_weight": 1.0, "kd_temperature": 0.05}
    assert loss(0.8, [0.6, 0.0], **lkd) - plain == pytest.approx(0.0, abs=1e-6)
    teacher = torch.log_softmax(torch.tensor([0.0, 0.6, 0.8]) / 0.05, 0)
    student = torch.log_softmax(torch.tensor([0.8, 0.6, 0.0]) / 0.05, 0)
    expected = (teacher.exp() * (teacher - student)).sum().item()
    assert loss(0.0, [0.6, 0.8], **lkd) - plain == pytest.approx(expected, rel=1e-5)

    # Only the scored row q0 is down-weighted; unscored q1 keeps its InfoNCE term.
    off, half, full = (loss(0.8, [0.6, 0.0], info_nce_weight=w) for w in (0.0, 0.5, 1.0))
    assert 0 < off < full
    assert half == pytest.approx((off + full) / 2, rel=1e-6)


def test_listwise_kd_loss_ignores_padding_and_keeps_gradients_finite() -> None:
    torch = pytest.importorskip("torch")
    from src.bangla_embeddings.losses import listwise_kd_loss

    student = torch.tensor([[2.0, 1.0, 0.0], [3.0, -1.0, 99.0]], requires_grad=True)
    teacher = torch.tensor([[2.0, 1.0, 0.0], [3.0, -1.0, -99.0]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    loss = listwise_kd_loss(student, teacher, valid)
    loss.backward()
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert torch.isfinite(student.grad).all()
    assert student.grad[1, 2] == 0

    with pytest.raises(ValueError, match="2D"):
        listwise_kd_loss(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]), torch.tensor([1, 1]))


def test_sanitize_keeps_aligned_grades_and_teacher_scores(tmp_path: Path) -> None:
    import json
    from collections import Counter

    from scripts.check_leakage import EvalDenyIndex
    from scripts.sanitize_training_inputs import clean_rows

    index = EvalDenyIndex()
    index.add("eval-x", "doc", "d1", "bad leaked negative passage text")
    src = tmp_path / "contrastive.jsonl"
    row = {
        "id": "r1",
        "query": "clean query",
        "positive": "clean positive",
        "negatives": ["good neg 1", "bad leaked negative passage text", "good neg 2"],
        "grades": [2, 1, 0],
        "teacher_neg_scores": [1.5, 0.5, -2.0],
        "lang": "en",
        "source": "esci-graded",
    }
    src.write_text(json.dumps(row) + "\n", encoding="utf-8")
    removed: Counter[str] = Counter()
    kept = list(clean_rows(src, "contrastive", index, removed))
    assert len(kept) == 1
    assert removed["negatives"] == 1
    assert kept[0]["negatives"] == ["good neg 1", "good neg 2"]
    assert kept[0]["grades"] == [2, 0]
    assert kept[0]["teacher_neg_scores"] == [1.5, -2.0]


def test_stored_mode_trains_tiny_student_on_rows_without_scores(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from scripts import train_teacher
    from src.bangla_embeddings.student import build_student_encoder, export_student_hf_tokenizer

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        export_student_hf_tokenizer(tmp_path / "tok")
        tokenizer = transformers.AutoTokenizer.from_pretrained(tmp_path / "tok")
        torch.manual_seed(0)
        model = build_student_encoder("tiny").eval()
        unscored = [
            {"query": "বাংলা ১", "positive": "উত্তর ১", "negatives": ["ভুল ১"], "lang": "bn"},
            {"query": "বাংলা ২", "positive": "উত্তর ২", "negatives": [], "lang": "bn"},
        ]
        scored = {
            "query": "বাংলা ৩",
            "positive": "উত্তর ৩",
            "negatives": ["ভুল ২", "ভুল ৩"],
            "lang": "bn",
            "teacher_pos_score": 7.0,
            "teacher_neg_scores": [1.0, -4.0],
        }
        kwargs = {"device": "cpu", "max_length": 16, "temperature": 0.05, "max_negatives": 7}
        stored = {"margin_mse_weight": 1.0, "teacher_score_scale": 0.05}

        def loss_and_grad(rows, **extra):
            model.zero_grad()
            loss = train_teacher.contrastive_batch_loss(model, tokenizer, rows, **kwargs, **extra)
            loss.backward()
            grad = model.embeddings.word_embeddings.weight.grad.detach().clone()
            return loss.item(), grad

        plain_loss, plain_grad = loss_and_grad(unscored)
        stored_loss, stored_grad = loss_and_grad(unscored, **stored)
        assert stored_loss == pytest.approx(plain_loss)
        assert torch.allclose(stored_grad, plain_grad)
        assert plain_grad.abs().sum() > 0

        mixed_plain, _ = loss_and_grad([*unscored, scored])
        mixed_stored, mixed_grad = loss_and_grad([*unscored, scored], **stored)
        assert mixed_stored > mixed_plain
        assert torch.isfinite(mixed_grad).all() and mixed_grad.abs().sum() > 0
    finally:
        torch.set_num_threads(old_threads)
