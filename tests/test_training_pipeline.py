from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from banglatok_embed.student import STUDENT_PRESETS, export_student_hf_tokenizer
from scripts.common import sha256_file, write_jsonl
from scripts.verify_tokenizer import EXPECTED_SHA256, LEGACY_SOURCE_SHA256, MODEL_NAME
from tests.conftest import c_row, cli_args, install_fake_wandb, read_json, save_tiny_roberta


def _train_args(**overrides: Any) -> SimpleNamespace:
    base = dict(
        epochs=2,
        batch_size=1,
        grad_accum_steps=2,
        lr=0.01,
        weight_decay=0.0,
        warmup_steps=0,
        seed=42,
        max_steps=2,
        log_every=1,
        wandb_project=None,
    )
    return SimpleNamespace(**(base | overrides))


def _assert_finite_manifest(path: Path, stage: str) -> dict[str, Any]:
    manifest = read_json(path / "training_manifest.json")
    assert (
        manifest["stage"] == stage
        and manifest["optimizer_steps"] == 1
        and math.isfinite(manifest["final_loss"])
    )
    return manifest


def test_presets_and_pinned_tokenizer_export_and_parity(tmp_path: Path) -> None:
    import banglatok

    expected = {
        "tiny": (4, 384, 6),
        "small": (6, 512, 8),
        "compact": (6, 768, 12),
        "base": (12, 768, 12),
    }
    assert set(STUDENT_PRESETS) == set(expected)
    for name, dims in expected.items():
        c = STUDENT_PRESETS[name]
        assert (c.num_hidden_layers, c.hidden_size, c.num_attention_heads) == dims
        assert (c.base_vocab_size, c.mask_token_id, c.vocab_size) == (27_760, 27_760, 27_776)
        assert (c.pad_token_id, c.bos_token_id, c.eos_token_id, c.max_position_embeddings) == (
            0,
            2,
            3,
            514,
        )

    manifest = export_student_hf_tokenizer(tmp_path)
    tok_data, cfg_data = (
        read_json(tmp_path / "tokenizer.json"),
        read_json(tmp_path / "tokenizer_config.json"),
    )
    with banglatok.Tokenizer.from_pretrained(MODEL_NAME) as native:
        base_vocab = native.get_vocab()
    vocab = dict(tok_data["model"]["vocab"])
    assert {t: i for t, i in vocab.items() if i < 27_760} == base_vocab and vocab[
        "<mask>"
    ] == 27_760
    assert cfg_data["mask_token"] == "<mask>" and manifest["source_sha256"] == EXPECTED_SHA256
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        assert manifest["export_sha256"][fn] == sha256_file(tmp_path / fn)

    from scripts.train_teacher import verify_pinned_student_tokenizer

    parser = argparse.ArgumentParser()
    assert verify_pinned_student_tokenizer(tmp_path, parser)[0]["source_sha256"] == EXPECTED_SHA256
    mpath = tmp_path / "tokenizer_manifest.json"
    mpath.write_text(
        json.dumps({**manifest, "source_sha256": dict(LEGACY_SOURCE_SHA256)}), encoding="utf-8"
    )
    assert (
        verify_pinned_student_tokenizer(tmp_path, parser)[0]["source_sha256"]
        == LEGACY_SOURCE_SHA256
    )
    mpath.write_text(
        json.dumps({**manifest, "source_sha256": {"bn-bpe-28k.bntok": "0" * 64}}), encoding="utf-8"
    )
    with pytest.raises(SystemExit) as exc:
        verify_pinned_student_tokenizer(tmp_path, parser)
    assert exc.value.code == 2

    tokenizers = pytest.importorskip("tokenizers")
    hf = tokenizers.Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    assert hf.token_to_id("<mask>") == 27_760
    hf.encode_special_tokens = True
    with banglatok.Tokenizer.from_pretrained(MODEL_NAME) as native:
        for sample in (
            "  আমি বাংলায়\tগান গাই।  ",
            "  Ami banglay\n gaan gai.  ",
            "meetingটা\t১০টায়, don't be late 🙂",
            "  <s>literal</s> <mask>🙂  ",
        ):
            assert hf.encode(sample, add_special_tokens=False).ids == native.encode(sample)
            assert hf.encode(sample).ids == native(sample)["input_ids"]
    hf.encode_special_tokens = False
    hf.post_processor = None
    assert hf.encode("<mask>").ids == [27_760]
    assert (
        export_student_hf_tokenizer(tmp_path / "unmasked", add_mask_token=False)["mask_token_id"]
        is None
    )


def test_core_losses_math_detachment_and_validation() -> None:
    torch = pytest.importorskip("torch")
    T, F = torch.tensor, torch.nn.functional
    from banglatok_embed.losses import (
        distillation_loss,
        english_retention_loss,
        info_nce_loss,
        margin_mse_loss,
        relational_distillation_loss,
    )

    q, p = T([[1.0, 0.0], [0.0, 1.0]], requires_grad=True), T([[1.0, 0.0], [0.0, 1.0]])
    loss = info_nce_loss(q, p, temperature=0.5)
    assert torch.allclose(loss, F.cross_entropy(q @ p.T / 0.5, torch.arange(2)))
    assert torch.allclose(loss, info_nce_loss(q, p, torch.empty((0, 2)), temperature=0.5))
    assert info_nce_loss(q, p, p[:1], temperature=0.5) > loss
    per_q = T([[[0.0, 1.0]], [[1.0, 0.0]]])
    logits = torch.cat((q @ p.T, (q[:, None, :] @ per_q.transpose(1, 2)).squeeze(1)), dim=1)
    assert torch.allclose(
        info_nce_loss(q, p, per_q, 0.5), F.cross_entropy(logits / 0.5, torch.arange(2))
    )
    mask = torch.ones((2, 2), dtype=torch.bool)
    assert (
        info_nce_loss(q, p, temperature=1e10, false_negative_mask=mask).item() == 0 and mask.all()
    )
    loss.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
    for bad_t in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            info_nce_loss(q.detach(), p, temperature=bad_t)

    unit, ortho = T([[1.0, 0.0], [0.0, 1.0]]), T([[0.0, 1.0], [1.0, 0.0]])
    assert distillation_loss(unit, unit).item() == pytest.approx(0)
    assert english_retention_loss(unit, ortho).item() == pytest.approx(1)
    assert distillation_loss(unit, ortho, 1, 0.5).item() == pytest.approx(1.5)
    pred, targ = T([[0.8, 0.6]], requires_grad=True), T([[1.0, 0.0]], requires_grad=True)
    (distillation_loss(pred, targ) + english_retention_loss(pred, targ)).backward()
    assert pred.grad.abs().sum() > 0 and targ.grad is None
    for w in ((-1, 1), (1, float("inf")), (float("nan"), 0)):
        with pytest.raises(ValueError):
            distillation_loss(unit, unit, *w)

    teacher = T([[3.0, 0, 0], [0, 5.0, 0]], requires_grad=True)
    assert relational_distillation_loss(
        T([[0.0, 7.0], [-4.0, 0.0]]), teacher
    ).item() == pytest.approx(0)
    student = T([[2.0, 0.0], [1.0, math.sqrt(3)]], requires_grad=True)
    rel_loss = relational_distillation_loss(student, teacher, temperature=0.5)
    t_s, s_s = 1 / (1 + math.exp(-2)), 1 / (1 + math.exp(-1))
    kl = t_s * math.log(t_s / s_s) + (1 - t_s) * math.log((1 - t_s) / (1 - s_s))
    assert rel_loss.item() == pytest.approx(0.125 + kl)
    rel_loss.backward()
    assert student.grad.abs().sum() > 0 and teacher.grad is None

    pos, neg = T([0.5, 0.0], requires_grad=True), T([0.0, 0.5], requires_grad=True)
    t_pos, t_neg = T([1.0, 0.5], requires_grad=True), T([0.0, 0.0], requires_grad=True)
    assert margin_mse_loss(pos + 0.25, neg + 0.25, pos, neg).item() == pytest.approx(0)
    m_loss = margin_mse_loss(pos, neg, t_pos, t_neg)
    assert m_loss.item() == pytest.approx((0.5**2 + 1.0**2) / 2)
    m_loss.backward()
    assert (
        torch.equal(pos.grad, T([-0.5, -1.0]))
        and torch.equal(neg.grad, -pos.grad)
        and t_pos.grad is None
    )


@pytest.mark.parametrize(
    ("mode", "p_pre", "m_pre"),
    [("e5_mixed", "passage: ", "query: "), ("passage", "passage: ", "passage: "), ("none", "", "")],
)
def test_parallel_distillation_trains_both_sides_against_target(
    monkeypatch: pytest.MonkeyPatch, mode: str, p_pre: str, m_pre: str
) -> None:
    torch = pytest.importorskip("torch")
    from scripts import distill_student

    t_targ = torch.tensor([1.0, 0.0], requires_grad=True)
    t_mono = torch.tensor([0.0, 1.0], requires_grad=True)
    s_src = torch.tensor([0.6, 0.8], requires_grad=True)
    s_targ = torch.tensor([0.8, 0.6], requires_grad=True)
    emb = {
        "teacher": {p_pre + "বাংলা": t_targ, m_pre + "একক": t_mono},
        "student": {
            p_pre + "bangla": s_src,
            p_pre + "বাংলা": s_targ,
            m_pre + "একক": torch.tensor([0.0, 1.0]),
        },
    }
    monkeypatch.setattr(
        distill_student,
        "encode_texts",
        lambda m, tok, texts, **k: torch.stack([emb[m][t] for t in texts]),
    )
    rows = [{"source_text": "bangla", "target_text": "বাংলা"}, {"text": "একক"}]
    kw = dict(
        device=torch.device("cpu"),
        max_length=16,
        projection=None,
        prefix_mode=mode,
        mse_weight=1.0,
        cos_weight=0.5,
    )
    teachers = [distill_student.Teacher("teacher", None, "mean", 1.0)]
    direct = distill_student.distillation_batch_loss(
        "student", None, teachers, rows, [1, 2], sim_weight=0, **kw
    )
    assert direct.item() == pytest.approx(0.3)
    direct.backward()
    assert s_src.grad.abs().sum() > 0 and s_targ.grad.abs().sum() > 0 and t_targ.grad is None
    assert (
        distill_student.distillation_batch_loss(
            "student", None, teachers, rows, [1, 2], sim_weight=1, **kw
        ).item()
        > direct.item()
    )


def test_pca_procrustes_masked_pooling_and_soup_fp32_interpolation(
    tmp_path: Path, single_thread_torch
) -> None:
    torch = single_thread_torch
    transformers = pytest.importorskip("transformers")
    from banglatok_embed.student import build_student_encoder, mean_pool_and_normalize
    from scripts.distill_student import pca_procrustes_projection
    from scripts.soup_checkpoints import interpolate

    gen = torch.Generator().manual_seed(0)
    subspace = torch.linalg.qr(torch.randn(12, 8, generator=gen)).Q.T
    rotation = torch.linalg.qr(torch.randn(8, 8, generator=gen)).Q
    latent = torch.nn.functional.normalize(torch.randn(64, 8, generator=gen), dim=-1)
    teacher, student = latent @ subspace, latent @ rotation
    proj, energy = pca_procrustes_projection(teacher, student)
    assert energy == pytest.approx(1.0) and torch.allclose(teacher @ proj, student, atol=1e-5)
    narrow = teacher[:, :4]
    lifted, energy = pca_procrustes_projection(narrow, student)
    assert energy == pytest.approx(1.0) and torch.allclose(
        (narrow @ lifted) @ (narrow @ lifted).T, narrow @ narrow.T, atol=1e-5
    )

    states = torch.tensor(
        [
            [[3.0, 0.0], [0.0, 4.0], [float("nan"), float("inf")]],
            [[float("nan"), 2.0], [float("inf"), 3.0], [float("nan"), 0.0]],
        ]
    )
    pooled = mean_pool_and_normalize(states, torch.tensor([[1, 1, 0], [0, 0, 0]]))
    assert pooled.dtype == torch.float32 and torch.isfinite(pooled).all()
    assert torch.allclose(pooled, torch.tensor([[0.6, 0.8], [0.0, 0.0]]))

    a = {"w": torch.tensor([1.0, 2.0], dtype=torch.bfloat16), "i": torch.tensor([3])}
    b = {"w": torch.tensor([3.0, 6.0], dtype=torch.bfloat16), "i": torch.tensor([3])}
    merged = interpolate(a, b, 0.25)
    assert merged["w"].dtype == torch.bfloat16 and torch.allclose(
        merged["w"].float(), torch.tensor([1.5, 3.0]), atol=1e-2
    )

    export_student_hf_tokenizer(tmp_path / "tok")
    tok = transformers.AutoTokenizer.from_pretrained(tmp_path / "tok")
    batch = tok(["বাংলা", "Ami বাংলা🙂"], padding=True, return_tensors="pt")
    model = build_student_encoder("tiny")
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    row = batch["input_ids"][0, 1].item()
    before = model.embeddings.word_embeddings.weight[row].detach().clone()
    out = mean_pool_and_normalize(
        model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).last_hidden_state,
        batch["attention_mask"],
    )
    assert out.shape == (2, 384) and torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)
    out.sum().backward()
    opt.step()
    assert not torch.equal(before, model.embeddings.word_embeddings.weight[row].detach())


def test_balanced_sources_max_steps_wandb_and_mine_negatives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts.distill_student import ConcatData
    from scripts.train_teacher import (
        balanced_source_order,
        mine_negatives,
        open_jsonl,
        prepare_training,
        run_training,
    )

    sources = [0] * 9 + [1]
    order = balanced_source_order(sources, random.Random(42), len(sources))
    assert order == balanced_source_order(sources, random.Random(42), len(sources))
    assert [i for i in order if sources[i] == 1] == [9] * 5

    negs, edges = mine_negatives(
        [
            {"positive": "p0", "negatives": ["n0", "n1"]},
            {"positive": "p1", "negatives": ["n0", "n1", "n2", "n3"]},
        ],
        max_negatives=2,
    )
    assert len([e for e in edges if e[0] == 1]) == 2 and negs == ["n0", "n1"]

    mono_p, para_p = tmp_path / "mono.jsonl", tmp_path / "para.jsonl"
    write_jsonl(
        mono_p,
        [
            {"id": "m1", "text": "alpha", "source": "s1"},
            {"id": "m2", "text": "beta", "source": "s2"},
        ],
    )
    write_jsonl(
        para_p,
        [
            {"id": "p1", "source_text": "a", "target_text": "b", "source": "s3"},
            {"id": "p2", "source_text": "c", "target_text": "d", "source": "s1"},
        ],
    )
    with open_jsonl(mono_p, schema="text") as mono, open_jsonl(para_p, schema="parallel") as para:
        concat = ConcatData(mono, para)
        assert Counter(
            r["source"]
            for r in concat.get(balanced_source_order(concat.row_sources, random.Random(42), 6))
        ) == {"s1": 2, "s2": 2, "s3": 2}

    for role in (None, "document"):
        ap = tmp_path / f"anc_{role}.jsonl"
        write_jsonl(ap, [{"id": "a", "text": "anchor", "role": role}])
        with pytest.raises(ValueError, match="role must be query or passage"):
            open_jsonl(ap, schema="anchor")

    rows_p, manifest = tmp_path / "rows.jsonl", tmp_path / "manifest.json"
    write_jsonl(rows_p, [{"id": i, "text": str(i + 1), "source": "test"} for i in range(5)])
    manifest.write_text('{"files": {}}', encoding="utf-8")
    runs = install_fake_wandb(monkeypatch)
    args = _train_args(
        epochs=3,
        batch_size=2,
        grad_accum_steps=1,
        lr=0.001,
        max_steps=1,
        data_manifest=manifest,
        wandb_project="proj",
        wandb_group="exp",
        wandb_name="run",
    )
    model, seen = torch.nn.Linear(1, 1), []

    def loss_fn(rows, _idx):
        vals = [int(r["text"]) for r in rows]
        seen.extend(vals)
        return model.weight.sum() * 0 + sum(vals) / len(vals)

    with open_jsonl(rows_p, schema="text") as data:
        steps, loss = run_training(model, data, args, prepare_training("cpu", "fp32", 42), loss_fn)
    assert steps == 1 and len(seen) == 2 and loss == pytest.approx(sum(seen) / len(seen))
    (run,) = runs
    assert (
        run.init["config"]["data_manifest_sha256"] == sha256_file(manifest)
        and run.summary == {"optimizer_steps": 1, "final_loss": loss}
        and run.finished
    )


@pytest.mark.parametrize(
    ("overflow_windows", "expected_loss"), [(1, 5.5), (2, 6.5), (3, 7.5), (4, None)]
)
def test_fp16_overflow_does_not_spend_update_or_scheduler_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overflow_windows: int,
    expected_loss: float | None,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts.train_teacher import open_jsonl, run_training

    path = tmp_path / "overflow.jsonl"
    write_jsonl(path, [{"id": i, "text": str(i), "source": "test"} for i in range(4)])
    args = _train_args()
    scaler = torch.amp.GradScaler("cpu")
    monkeypatch.setattr(torch.amp, "GradScaler", lambda _: scaler)
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    before, cpu_to, calls = model.weight.item(), model.to, 0
    monkeypatch.setattr(model, "to", lambda *, device, dtype: cpu_to(device="cpu", dtype=dtype))

    def loss_fn(rows, _idx):
        nonlocal calls
        calls += 1
        w = model.weight.sum()
        return (
            w * float("inf")
            if (calls % 2 == 1 and calls <= 2 * overflow_windows)
            else w - w.detach() + calls
        )

    with open_jsonl(path, schema="text") as data:
        if overflow_windows == 4:
            with pytest.raises(ValueError, match="without a successful optimizer update"):
                run_training(
                    model, data, args, (torch.device("cuda"), "fp16", nullcontext), loss_fn
                )
            assert calls == 8 and model.weight.item() == before
            return
        steps, loss = run_training(
            model, data, args, (torch.device("cuda"), "fp16", nullcontext), loss_fn
        )
    assert steps == min(2, 4 - overflow_windows) and loss == pytest.approx(expected_loss)
    assert model.weight.item() == pytest.approx(before - 0.01 - 0.005 * (steps == 2))


def test_pooling_ensembles_prefix_modes_and_skip_banglish(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    F, T = torch.nn.functional, torch.tensor
    from scripts import distill_student, train_teacher

    Teacher, cbl = distill_student.Teacher, train_teacher.contrastive_batch_loss
    hidden, mask = T([[[3.0, 4.0], [1.0, 0.0], [100.0, 100.0]]]), T([[1, 1, 0]])
    tok_fn = type(
        "Tok",
        (),
        {
            "model_max_length": 8,
            "__call__": lambda s, tx, **k: {
                "input_ids": torch.zeros_like(mask),
                "attention_mask": mask,
            },
        },
    )()

    def fake_model(**inputs):
        return SimpleNamespace(last_hidden_state=hidden)

    enc = train_teacher.encode_texts
    assert enc(fake_model, tok_fn, ["x"], device="cpu", max_length=8, pooling="cls")[
        0
    ].tolist() == pytest.approx([0.6, 0.8])
    assert enc(fake_model, tok_fn, ["x"], device="cpu", max_length=8, pooling="mean")[
        0
    ].tolist() == pytest.approx([2.0 / math.sqrt(8.0)] * 2)

    gen = torch.Generator().manual_seed(0)
    embs = {
        n: F.normalize(torch.randn(5, w, generator=gen), dim=-1) for n, w in (("e5", 6), ("bge", 9))
    }
    monkeypatch.setattr(distill_student, "encode_texts", lambda m, _t, tx, **k: embs[m])
    joint = distill_student.encode_teachers(
        [Teacher("e5", None, "mean", 0.25), Teacher("bge", None, "cls", 0.75)],
        ["t"] * 5,
        device="cpu",
        max_length=8,
        indexes=list(range(5)),
        default_prefix_mode="none",
    )
    assert torch.allclose(
        joint @ joint.T,
        0.25 * (embs["e5"] @ embs["e5"].T) + 0.75 * (embs["bge"] @ embs["bge"].T),
        atol=1e-6,
    )

    seen, poolings = {}, {}

    def rec_encode(m, _tok, texts, *, pooling="mean", **k):
        seen.setdefault(m, []).extend(texts)
        poolings[m] = pooling
        return F.normalize(torch.ones((len(texts), 4), requires_grad=(m == "student")), dim=-1)

    monkeypatch.setattr(distill_student, "encode_texts", rec_encode)
    distill_student.distillation_batch_loss(
        "student",
        None,
        [Teacher("e5", None, "mean", 0.5, "e5_mixed"), Teacher("bge", None, "cls", 0.5, "none")],
        [{"text": "hello"}, {"text": "world"}],
        [0, 1],
        device="cpu",
        max_length=16,
        projection=torch.eye(8, 4),
        prefix_mode="e5_mixed",
        mse_weight=1.0,
        cos_weight=0.0,
        sim_weight=0.0,
    )
    assert (seen["student"], seen["e5"], seen["bge"], poolings) == (
        ["query: hello", "passage: world"],
        ["query: hello", "passage: world"],
        ["hello", "world"],
        {"e5": "mean", "bge": "cls", "student": "mean"},
    )

    monkeypatch.setattr(
        train_teacher,
        "encode_texts",
        lambda m, tok, tx, **k: T([[1.0, 0.0]] * len(tx), requires_grad=True),
    )
    dup = [
        c_row("1", "a", "x", ["z", "n"]),
        c_row("2", "a", "y"),
        c_row("3", "b", "y"),
        c_row("4", "c", "z"),
    ]
    assert cbl(
        None, None, dup, device="cpu", max_length=16, temperature=0.5, max_negatives=2
    ).item() == pytest.approx((2 * math.log(3) + math.log(4) + math.log(5)) / 4)

    t_calls: list[tuple[list[str], str]] = []

    def skip_encode(m, _tok, texts, *, pooling="mean", **k):
        if m == "teacher":
            t_calls.append((list(texts), pooling))
            return F.normalize(
                T([[1.0, 0.0] if "ami" not in t else [0.0, 1.0] for t in texts]), dim=-1
            )
        return F.normalize(
            torch.arange(len(texts) * 2, dtype=torch.float32).reshape(len(texts), 2) + 1.0, dim=-1
        ).requires_grad_(True)

    monkeypatch.setattr(train_teacher, "encode_texts", skip_encode)
    bl, en = (
        c_row("bl", "ami", "আমি", ["তুমি"], lang="banglish"),
        c_row("en", "who", "ans", ["bad"], lang="en"),
    )
    tk = dict(
        device="cpu",
        max_length=16,
        temperature=0.05,
        max_negatives=1,
        teacher=("teacher", None),
        teacher_pooling="cls",
        teacher_prefixes=("", ""),
        margin_mse_weight=0.5,
    )
    cbl("student", None, [bl], teacher_skip_banglish=True, **tk)
    assert t_calls == []
    loss_skip = cbl("student", None, [bl, en], teacher_skip_banglish=True, **tk)
    loss_noskip = cbl("student", None, [bl, en], teacher_skip_banglish=False, **tk)
    assert t_calls[0] == (["ami", "who"], "cls") and not math.isclose(
        loss_skip.item(), loss_noskip.item()
    )


def test_cpu_training_stages_resume_and_init_from(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    single_thread_torch,
) -> None:
    torch = single_thread_torch
    transformers = pytest.importorskip("transformers")
    from banglatok_embed.student import StudentConfig, build_student_encoder
    from scripts import distill_student, train_teacher
    from scripts.train_student_contrastive import main as student_main

    device, precision = (
        ("cuda", "bf16") if os.environ.get("BANGLA_TRAIN_TEST_CUDA") == "1" else ("cpu", "fp32")
    )
    teacher_dir = tmp_path / "teacher"
    save_tiny_roberta(teacher_dir, hidden=32, heads=4)

    contrast, text_p, para_p, anchor = (
        tmp_path / n for n in ("contrast.jsonl", "text.jsonl", "parallel.jsonl", "anchor.jsonl")
    )
    write_jsonl(
        contrast,
        [
            c_row("c1", "বাংলা ১", "উত্তর ১", source="primary"),
            c_row("c2", "বাংলা ২", "উত্তর ২", ["ভুল ১"], source="secondary"),
            c_row("c3", "বাংলা ৩", "উত্তর ৩", ["ভুল ২", "ভুল ৩"], source="primary"),
        ],
    )
    write_jsonl(
        text_p, [{"id": f"t{i}", "source": "synthetic", "text": f"শিক্ষা পাঠ {i}"} for i in range(3)]
    )
    write_jsonl(
        para_p,
        [
            {"id": f"p{i}", "source": "parallel", "source_text": s, "target_text": t}
            for i, (s, t) in enumerate(
                [
                    ("ami banglay likhi", "আমি বাংলায় লিখি"),
                    ("amar boi kothay", "আমার বই কোথায়"),
                    ("aj brishti hobe", "আজ বৃষ্টি হবে"),
                ]
            )
        ],
    )
    write_jsonl(
        anchor,
        [
            {"id": "a1", "text": "Explicit question anchor", "role": "query"},
            {
                "id": "a2",
                "text": "Explicit passage anchor",
                "role": "passage",
                "source": "wands_train",
            },
            {"id": "a3", "text": "Legacy query anchor", "source": "wands_train"},
            {"id": "a4", "text": "Generic anchor"},
        ],
    )
    expected_anchors = [
        "query: Explicit question anchor",
        "passage: Explicit passage anchor",
        "query: Legacy query anchor",
        "passage: Generic anchor",
    ]
    seen_anchors: list[str] = []
    orig_encode = train_teacher.encode_texts
    monkeypatch.setattr(
        train_teacher,
        "encode_texts",
        lambda m, t, texts, **k: (
            seen_anchors.extend(x for x in texts if x.endswith(" anchor")),
            orig_encode(m, t, texts, **k),
        )[1],
    )

    common = dict(
        device=device,
        precision=precision,
        epochs=3,
        max_steps=1,
        log_every=1,
        batch_size=2,
        grad_accum_steps=4,
        max_length=16,
    )

    def run_distill(out: Path, **extra: Any) -> dict[str, Any]:
        distill_student.main(
            cli_args(output_dir=out, distill_data=text_p, preset="tiny", **(common | extra))
        )
        return _assert_finite_manifest(out, "distill")

    def run_stu(out: Path, stu: Path, **extra: Any) -> dict[str, Any]:
        student_main(cli_args(output_dir=out, train_data=contrast, student=stu, **(common | extra)))
        return _assert_finite_manifest(out, "student_contrastive")

    def load_w(path: Path):
        return (
            transformers.RobertaModel.from_pretrained(path, add_pooling_layer=False)
            .embeddings.word_embeddings.weight.detach()
            .clone()
        )

    bad_fit_dir = tmp_path / "bad-fit"
    with pytest.raises(SystemExit) as bad_fit:
        run_distill(bad_fit_dir, teacher=teacher_dir, projection_fit_rows=0)
    assert bad_fit.value.code == 2 and not bad_fit_dir.exists()

    student_out = tmp_path / "distilled"
    d_m = run_distill(student_out, parallel_data=para_p, teacher=teacher_dir)
    assert (d_m["teacher_projection"]["teacher_dim"], d_m["teacher_projection"]["student_dim"]) == (
        32,
        384,
    )
    r_m = run_distill(tmp_path / "distilled-s2", teacher=teacher_dir, resume_from=student_out)
    assert r_m["teacher_projection"]["init"] == "parent" and r_m["teacher_projection"][
        "sha256"
    ] == sha256_file(student_out / distill_student.PROJECTION_FILE)

    with pytest.raises(SystemExit) as mismatch:
        run_distill(
            tmp_path / "bad-proj", teacher=[teacher_dir, teacher_dir], resume_from=student_out
        )
    assert mismatch.value.code == 2

    refit = run_distill(
        tmp_path / "refit",
        teacher=[teacher_dir, teacher_dir],
        teacher_prefix_mode=["e5_mixed", "none"],
        resume_from=student_out,
        refit_projection=True,
    )
    assert (refit["teacher_projection"]["init"], refit["teacher_projection"]["teacher_dim"]) == (
        "pca_procrustes",
        64,
    )
    assert [t["prefix_mode"] for t in refit["models"]["teachers"]] == ["e5_mixed", "none"]

    w_before, final_out = load_w(student_out), tmp_path / "student-final"
    final_m = run_stu(
        final_out,
        student_out,
        balance_sources=True,
        english_anchor=anchor,
        teacher=teacher_dir,
        margin_mse_weight=0.25,
        prefix_mode="e5",
    )
    assert seen_anchors == expected_anchors + expected_anchors[:3]
    assert final_m["inputs"]["student"]["files"]["model.safetensors"] == sha256_file(
        student_out / "model.safetensors"
    )
    assert capsys.readouterr().out.count("step 1/1") == 4 and not torch.equal(
        w_before, load_w(final_out)
    )

    tampered = tmp_path / "tampered"
    shutil.copytree(student_out, tampered)
    with (tampered / "tokenizer.json").open("ab") as s:
        s.write(b" ")
    with pytest.raises(SystemExit) as err:
        run_stu(tmp_path / "tamper-out", tampered)
    assert err.value.code == 2

    monkeypatch.setitem(STUDENT_PRESETS, "tiny", StudentConfig(1, 16, 4))
    parent = tmp_path / "parent-check"
    t_manifest = export_student_hf_tokenizer(parent)
    build_student_encoder("tiny").save_pretrained(parent)
    expected_w = sha256_file(parent / "model.safetensors")
    cfg_p = parent / "config.json"
    valid_cfg = cfg_p.read_text(encoding="utf-8")
    cfg_p.write_text(
        json.dumps(json.loads(valid_cfg) | {"max_position_embeddings": 128}), encoding="utf-8"
    )
    r_args = cli_args(
        resume_from=parent,
        teacher=parent,
        distill_data=text_p,
        output_dir=tmp_path / "res-ok",
        device="cpu",
        preset="tiny",
        max_steps=1,
        max_length=16,
    )
    with pytest.raises(SystemExit) as bad_cfg:
        distill_student.main(r_args)
    assert bad_cfg.value.code == 2 and "inconsistent with preset tiny" in capsys.readouterr().err
    cfg_p.write_text(valid_cfg, encoding="utf-8")

    tcfg_p = parent / "tokenizer_config.json"
    tcfg_p.write_text(json.dumps(read_json(tcfg_p) | {"model_max_length": 7}), encoding="utf-8")
    with pytest.raises(SystemExit) as bad_tok:
        distill_student.main(r_args)
    assert (
        bad_tok.value.code == 2
        and "tokenizer_config.json: SHA-256 mismatch" in capsys.readouterr().err
    )
    t_manifest["export_sha256"]["tokenizer_config.json"] = sha256_file(tcfg_p)
    (parent / "tokenizer_manifest.json").write_text(json.dumps(t_manifest), encoding="utf-8")
    seen_lens: list[int] = []
    real_enc = distill_student.encode_texts
    monkeypatch.setattr(
        distill_student,
        "encode_texts",
        lambda m, t, tx, **k: (
            seen_lens.append(t.model_max_length) if m.training else None,
            real_enc(m, t, tx, **k),
        )[1],
    )
    distill_student.main(r_args)
    assert (
        seen_lens == [7]
        and _assert_finite_manifest(tmp_path / "res-ok", "distill")["models"]["student"][
            "resume_from"
        ]["files"]["model.safetensors"]
        == expected_w
    )

    init_m = run_distill(
        tmp_path / "init-out",
        teacher=parent,
        init_from=parent,
        epochs=2,
        batch_size=1,
        grad_accum_steps=1,
        device="cpu",
        precision="fp32",
    )
    assert init_m["models"]["student"]["init_from"]["strategy"] == "mean_subtoken_vocab_transplant"

    # Verify restored train_teacher.main CLI and soup_checkpoints config/tokenizer guard.
    teacher_ft = tmp_path / "teacher-ft"
    train_teacher.main(
        cli_args(
            output_dir=teacher_ft,
            train_data=contrast,
            english_anchor=anchor,
            model=teacher_dir,
            **common,
        )
    )
    assert _assert_finite_manifest(teacher_ft, "teacher")["models"]["teacher"]["path"] == str(
        teacher_dir.resolve()
    )
    from scripts import soup_checkpoints

    with pytest.raises(SystemExit) as soup_err:
        soup_checkpoints.main(
            cli_args(first=student_out, second=parent, alpha=0.5, output_dir=tmp_path / "soup-bad")
        )
    assert soup_err.value.code == 2 and "config.json differs" in capsys.readouterr().err
