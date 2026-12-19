from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.verify_tokenizer import EXPECTED_SHA256, LEGACY_SOURCE_SHA256, MODEL_NAME


def _student():
    from banglatok_embed.student import STUDENT_PRESETS

    return STUDENT_PRESETS


def _export(path: Path, *, mask: bool = True) -> dict[str, Any]:
    from banglatok_embed.student import export_student_hf_tokenizer

    return export_student_hf_tokenizer(path, add_mask_token=mask)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_presets_have_pinned_dimensions_and_token_ids() -> None:
    presets = _student()
    expected = {
        "tiny": (4, 384, 6),
        "small": (6, 512, 8),
        "compact": (6, 768, 12),
        "base": (12, 768, 12),
    }
    assert set(presets) == set(expected)
    for name, (layers, width, heads) in expected.items():
        config = presets[name]
        assert (config.num_hidden_layers, config.hidden_size, config.num_attention_heads) == (
            layers,
            width,
            heads,
        )
        assert (config.base_vocab_size, config.mask_token_id, config.vocab_size) == (
            27_760,
            27_760,
            27_776,
        )
        assert (config.pad_token_id, config.bos_token_id, config.eos_token_id) == (0, 2, 3)
        assert config.max_position_embeddings == 514


def test_tokenizer_export_pins_base_vocab_and_mask(tmp_path: Path) -> None:
    import banglatok

    manifest = _export(tmp_path)
    tokenizer_path = tmp_path / "tokenizer.json"
    config_path = tmp_path / "tokenizer_config.json"
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    with banglatok.Tokenizer.from_pretrained(MODEL_NAME) as native:
        base_vocab = native.get_vocab()
    exported_vocab = dict(tokenizer["model"]["vocab"])
    assert {
        token: token_id for token, token_id in exported_vocab.items() if token_id < 27_760
    } == base_vocab
    assert len(base_vocab) == 27_760
    assert exported_vocab.get("<mask>") == 27_760
    added = [item for item in tokenizer.get("added_tokens", []) if item.get("content") == "<mask>"]
    assert added == [
        {
            "id": 27_760,
            "content": "<mask>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    ]
    assert sum(token_id == 27_760 for token_id in exported_vocab.values()) == 1
    assert config["mask_token"] == "<mask>"
    assert all(token_id < 27_761 for token_id in exported_vocab.values())
    assert manifest["model"] == MODEL_NAME
    assert manifest["base_vocab_size"] == 27_760 and manifest["vocab_size"] == 27_776
    assert manifest["mask_token_id"] == 27_760
    assert manifest["source_sha256"] == EXPECTED_SHA256
    for name in ("tokenizer.json", "tokenizer_config.json"):
        assert manifest["export_sha256"][name] == _sha(tmp_path / name)
    unmasked_manifest = _export(tmp_path, mask=False)
    assert unmasked_manifest["mask_token_id"] is None
    with banglatok.Tokenizer.from_pretrained(MODEL_NAME) as native:
        clean = tmp_path / "clean"
        clean.mkdir()
        native.save_huggingface(str(clean))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        assert (tmp_path / name).read_bytes() == (clean / name).read_bytes()


def test_verify_pinned_student_tokenizer_accepts_current_and_legacy_source_hashes(
    tmp_path: Path,
) -> None:
    import argparse

    from scripts.train_teacher import verify_pinned_student_tokenizer

    manifest = _export(tmp_path)
    parser = argparse.ArgumentParser()
    verified, _ = verify_pinned_student_tokenizer(tmp_path, parser)
    assert verified["source_sha256"] == EXPECTED_SHA256

    legacy_manifest = {**manifest, "source_sha256": dict(LEGACY_SOURCE_SHA256)}
    (tmp_path / "tokenizer_manifest.json").write_text(
        json.dumps(legacy_manifest, indent=2) + "\n", encoding="utf-8"
    )
    verified_legacy, _ = verify_pinned_student_tokenizer(tmp_path, parser)
    assert verified_legacy["source_sha256"] == LEGACY_SOURCE_SHA256

    tampered = {**manifest, "source_sha256": {"bn-bpe-28k.bntok": "0" * 64}}
    (tmp_path / "tokenizer_manifest.json").write_text(
        json.dumps(tampered, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit) as exc:
        verify_pinned_student_tokenizer(tmp_path, parser)
    assert exc.value.code == 2


def test_huggingface_tokenizer_execution_parity(tmp_path: Path) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    import banglatok

    _export(tmp_path)
    hf = tokenizers.Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    assert hf.token_to_id("<mask>") == 27_760
    hf.encode_special_tokens = True
    examples = [
        "  আমি বাংলায়\tগান গাই।  ",
        "  Ami banglay\n gaan gai.  ",
        "meetingটা\t১০টায়, don't be late 🙂",
        "  <s>literal</s> <mask>🙂  ",
    ]
    with banglatok.Tokenizer.from_pretrained(MODEL_NAME) as native:
        for text in examples:
            assert hf.encode(text, add_special_tokens=False).ids == native.encode(text)
            assert hf.encode(text).ids == native(text)["input_ids"]
    hf.encode_special_tokens = False
    hf.post_processor = None
    assert hf.encode("<mask>").ids == [27_760]


def test_info_nce_loss_logits_validation_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    from banglatok_embed.losses import info_nce_loss

    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    p = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    expected = torch.nn.functional.cross_entropy(q @ p.T / 0.5, torch.arange(2))
    loss = info_nce_loss(q, p, temperature=0.5)
    assert torch.allclose(loss, expected)
    assert torch.allclose(loss, info_nce_loss(q, p, torch.empty((0, 2)), temperature=0.5))
    hard = info_nce_loss(q, p, p[:1], temperature=0.5)
    assert hard > loss
    per_query = torch.tensor([[[0.0, 1.0]], [[1.0, 0.0]]])
    expected_per_query = torch.cat(
        (q @ p.T, (q[:, None, :] @ per_query.transpose(1, 2)).squeeze(1)), dim=1
    )
    expected_per_query = torch.nn.functional.cross_entropy(
        expected_per_query / 0.5, torch.arange(2)
    )
    assert torch.allclose(info_nce_loss(q, p, per_query, temperature=0.5), expected_per_query)
    mask = torch.ones((2, 2), dtype=torch.bool)
    assert info_nce_loss(q, p, temperature=1e10, false_negative_mask=mask).item() == 0
    assert mask.all()
    loss.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
    assert math.isfinite(float(loss.detach()))
    for temperature in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            info_nce_loss(q.detach(), p, temperature=temperature)


def test_distillation_and_retention_losses_detach_targets() -> None:
    torch = pytest.importorskip("torch")
    from banglatok_embed.losses import distillation_loss, english_retention_loss

    unit = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert distillation_loss(unit, unit).item() == pytest.approx(0)
    assert english_retention_loss(unit, unit).item() == pytest.approx(0)
    orthogonal = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    assert english_retention_loss(unit, orthogonal).item() == pytest.approx(1)
    assert distillation_loss(
        unit, orthogonal, mse_weight=1, cos_weight=0.5
    ).item() == pytest.approx(1.5)
    prediction = torch.tensor([[0.8, 0.6]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0]], requires_grad=True)
    (distillation_loss(prediction, target) + english_retention_loss(prediction, target)).backward()
    assert prediction.grad is not None and prediction.grad.abs().sum() > 0
    assert target.grad is None
    for weights in ((-1, 1), (1, float("inf")), (float("nan"), 0)):
        with pytest.raises(ValueError):
            distillation_loss(unit, unit, mse_weight=weights[0], cos_weight=weights[1])


def test_relational_distillation_matches_cosine_geometry_across_widths() -> None:
    torch = pytest.importorskip("torch")
    from banglatok_embed.losses import relational_distillation_loss

    teacher = torch.tensor([[3.0, 0, 0], [0, 5.0, 0]], requires_grad=True)
    rotated = torch.tensor([[0.0, 7.0], [-4.0, 0.0]])
    assert relational_distillation_loss(rotated, teacher).item() == pytest.approx(0)
    student = torch.tensor([[2.0, 0.0], [1.0, math.sqrt(3)]], requires_grad=True)
    loss = relational_distillation_loss(student, teacher, temperature=0.5)
    teacher_self = 1 / (1 + math.exp(-2))
    student_self = 1 / (1 + math.exp(-1))
    kl = teacher_self * math.log(teacher_self / student_self) + (1 - teacher_self) * math.log(
        (1 - teacher_self) / (1 - student_self)
    )
    assert loss.item() == pytest.approx(0.125 + kl)
    loss.backward()
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert teacher.grad is None
    with pytest.raises(ValueError):
        relational_distillation_loss(student[:1], teacher)
    with pytest.raises(ValueError):
        relational_distillation_loss(student, teacher, temperature=0)


def test_margin_mse_matches_gaps_not_absolute_scores() -> None:
    torch = pytest.importorskip("torch")
    from banglatok_embed.losses import margin_mse_loss

    pos = torch.tensor([0.5, 0.0], requires_grad=True)
    neg = torch.tensor([0.0, 0.5], requires_grad=True)
    teacher_pos = torch.tensor([1.0, 0.5], requires_grad=True)
    teacher_neg = torch.tensor([0.0, 0.0], requires_grad=True)
    assert margin_mse_loss(pos + 0.25, neg + 0.25, pos, neg).item() == pytest.approx(0)
    loss = margin_mse_loss(pos, neg, teacher_pos, teacher_neg)
    assert loss.item() == pytest.approx((0.5**2 + 1.0**2) / 2)
    loss.backward()
    assert torch.equal(pos.grad, torch.tensor([-0.5, -1.0]))
    assert torch.equal(neg.grad, -pos.grad)
    assert teacher_pos.grad is None and teacher_neg.grad is None
    with pytest.raises(ValueError):
        margin_mse_loss(pos, neg[:1], teacher_pos, teacher_neg)


@pytest.mark.parametrize(
    ("mode", "parallel_prefix", "mono_prefix"),
    [
        ("e5_mixed", "passage: ", "query: "),
        ("passage", "passage: ", "passage: "),
        ("none", "", ""),
    ],
)
def test_parallel_distillation_trains_both_sides_against_target(
    monkeypatch: pytest.MonkeyPatch, mode: str, parallel_prefix: str, mono_prefix: str
) -> None:
    torch = pytest.importorskip("torch")
    from scripts import distill_student

    teacher_target = torch.tensor([1.0, 0.0], requires_grad=True)
    teacher_mono = torch.tensor([0.0, 1.0], requires_grad=True)
    student_source = torch.tensor([0.6, 0.8], requires_grad=True)
    student_target = torch.tensor([0.8, 0.6], requires_grad=True)
    embeddings = {
        "teacher": {
            parallel_prefix + "বাংলা": teacher_target,
            mono_prefix + "একক": teacher_mono,
        },
        "student": {
            parallel_prefix + "bangla": student_source,
            parallel_prefix + "বাংলা": student_target,
            mono_prefix + "একক": torch.tensor([0.0, 1.0]),
        },
    }

    def encode_texts(model, tokenizer, texts, **kwargs):
        return torch.stack([embeddings[model][text] for text in texts])

    monkeypatch.setattr(distill_student, "encode_texts", encode_texts)
    rows = [{"source_text": "bangla", "target_text": "বাংলা"}, {"text": "একক"}]
    kwargs = {
        "device": torch.device("cpu"),
        "max_length": 16,
        "projection": None,
        "prefix_mode": mode,
        "mse_weight": 1.0,
        "cos_weight": 0.5,
    }
    objective = distill_student.distillation_batch_loss
    teachers = [distill_student.Teacher("teacher", None, "mean", 1.0)]
    direct = objective("student", None, teachers, rows, [1, 2], sim_weight=0, **kwargs)
    assert direct.item() == pytest.approx(0.3)
    direct.backward()
    assert student_source.grad is not None and student_source.grad.abs().sum() > 0
    assert student_target.grad is not None and student_target.grad.abs().sum() > 0
    assert teacher_target.grad is None and teacher_mono.grad is None
    with_relation = objective("student", None, teachers, rows, [1, 2], sim_weight=1, **kwargs)
    assert with_relation.item() > direct.item()


def test_pca_procrustes_projection_recovers_rotated_student_and_keeps_teacher_geometry() -> None:
    torch = pytest.importorskip("torch")
    from scripts.distill_student import pca_procrustes_projection

    generator = torch.Generator().manual_seed(0)
    subspace = torch.linalg.qr(torch.randn(12, 8, generator=generator)).Q.T
    rotation = torch.linalg.qr(torch.randn(8, 8, generator=generator)).Q
    latent = torch.nn.functional.normalize(torch.randn(64, 8, generator=generator), dim=-1)
    teacher = latent @ subspace
    student = latent @ rotation
    projection, energy = pca_procrustes_projection(teacher, student)
    assert energy == pytest.approx(1.0)
    assert torch.allclose(teacher @ projection, student, atol=1e-5)
    narrow = teacher[:, :4]
    lifted, energy = pca_procrustes_projection(narrow, student)
    assert energy == pytest.approx(1.0)
    assert torch.allclose((narrow @ lifted) @ (narrow @ lifted).T, narrow @ narrow.T, atol=1e-5)


def test_masked_pooling_handles_padding_nonfinite_and_empty_rows() -> None:
    torch = pytest.importorskip("torch")
    from banglatok_embed.student import mean_pool_and_normalize

    states = torch.tensor(
        [
            [[3.0, 0.0], [0.0, 4.0], [float("nan"), float("inf")]],
            [[float("nan"), 2.0], [float("inf"), 3.0], [float("nan"), 0.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0], [0, 0, 0]])
    pooled = mean_pool_and_normalize(states, mask)
    expected = torch.tensor([[3.0, 4.0], [0.0, 0.0]]) / torch.tensor([[5.0], [1.0]])
    assert pooled.dtype == torch.float32
    assert torch.isfinite(pooled).all()
    assert torch.allclose(pooled, expected)


def test_tiny_student_cpu_optimizer_step(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from banglatok_embed.student import (
        build_student_encoder,
        export_student_hf_tokenizer,
        mean_pool_and_normalize,
    )

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        export_student_hf_tokenizer(tmp_path / "tok")
        tokenizer = transformers.AutoTokenizer.from_pretrained(tmp_path / "tok")
        batch = tokenizer(["বাংলা", "Ami বাংলা🙂"], padding=True, return_tensors="pt")
        model = build_student_encoder("tiny")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        ids = batch["input_ids"]
        row = ids[0, 1].item()
        before = model.embeddings.word_embeddings.weight[row].detach().clone()
        pooled = mean_pool_and_normalize(
            model(input_ids=ids, attention_mask=batch["attention_mask"]).last_hidden_state,
            batch["attention_mask"],
        )
        assert pooled.shape == (2, 384)
        assert torch.isfinite(pooled).all()
        assert torch.allclose(pooled.norm(dim=-1), torch.ones(2), atol=1e-5)
        pooled.sum().backward()
        optimizer.step()
        after = model.embeddings.word_embeddings.weight[row].detach()
        assert not torch.equal(before, after)
    finally:
        torch.set_num_threads(old_threads)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def _assert_finite_manifest(path: Path, stage: str) -> dict[str, Any]:
    manifest = json.loads((path / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stage"] == stage
    assert manifest["optimizer_steps"] == 1
    assert math.isfinite(manifest["final_loss"])
    return manifest


def test_balanced_sources_keep_epoch_size_under_skew() -> None:
    from scripts.train_teacher import balanced_source_order

    sources = [0] * 9 + [1]
    order = balanced_source_order(sources, random.Random(42), len(sources))
    assert order == balanced_source_order(sources, random.Random(42), len(sources))
    minority = [i for i in order if sources[i] == 1]
    majority = [i for i in order if sources[i] == 0]
    assert minority == [9] * 5
    assert len(majority) == len(set(majority)) == 5


def test_max_steps_reports_loss_over_processed_rows(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts.train_teacher import open_jsonl, prepare_training, run_training

    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [{"id": i, "text": str(i + 1), "source": "test"} for i in range(5)])
    args = SimpleNamespace(
        epochs=3,
        batch_size=2,
        grad_accum_steps=1,
        lr=0.001,
        weight_decay=0.0,
        warmup_steps=0,
        seed=42,
        max_steps=1,
        log_every=1,
        wandb_project=None,
    )
    model = torch.nn.Linear(1, 1)
    seen = []

    def loss_fn(rows, indexes):
        values = [int(row["text"]) for row in rows]
        seen.extend(values)
        return model.weight.sum() * 0 + sum(values) / len(values)

    with open_jsonl(path, schema="text") as data:
        steps, loss = run_training(model, data, args, prepare_training("cpu", "fp32", 42), loss_fn)
    assert steps == 1 and len(seen) == 2
    assert loss == pytest.approx(sum(seen) / len(seen))


@pytest.mark.parametrize(
    ("overflow_windows", "expected_loss"), [(1, 5.5), (2, 6.5), (3, 7.5), (4, None)]
)
def test_fp16_overflow_does_not_spend_update_or_scheduler_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    overflow_windows: int,
    expected_loss: float | None,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts.train_teacher import open_jsonl, run_training

    path = tmp_path / "overflow.jsonl"
    _write_jsonl(path, [{"id": i, "text": str(i), "source": "test"} for i in range(4)])
    args = SimpleNamespace(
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
    scaler = torch.amp.GradScaler("cpu")
    monkeypatch.setattr(torch.amp, "GradScaler", lambda _: scaler)
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    before = model.weight.item()
    cpu_to = model.to
    monkeypatch.setattr(model, "to", lambda *, device, dtype: cpu_to(device="cpu", dtype=dtype))
    runtime = torch.device("cuda"), "fp16", nullcontext
    calls = 0

    def loss_fn(rows, indexes):
        nonlocal calls
        calls += 1
        weight = model.weight.sum()
        if calls % 2 == 1 and calls <= 2 * overflow_windows:
            return weight * float("inf")
        return weight - weight.detach() + calls

    with open_jsonl(path, schema="text") as data:
        if overflow_windows == 4:
            with pytest.raises(ValueError, match="without a successful optimizer update"):
                run_training(model, data, args, runtime, loss_fn)
            assert calls == 8
            assert model.weight.item() == before
            assert not capsys.readouterr().out
            return
        steps, loss = run_training(model, data, args, runtime, loss_fn)

    assert steps == min(2, 4 - overflow_windows)
    assert calls == min(8, (overflow_windows + 2) * 2)
    assert loss == pytest.approx(expected_loss)
    assert model.weight.item() == pytest.approx(before - 0.01 - 0.005 * (steps == 2))
    step_logs = [line for line in capsys.readouterr().out.splitlines() if line.startswith("step ")]
    assert step_logs == [
        f"step {i + 1}/2: loss={2 * (overflow_windows + i) + 1.5:.6f} lr={lr:.3e}"
        for i, lr in enumerate((0.005, 0.0)[:steps])
    ]


def test_encode_texts_pools_cls_or_masked_mean() -> None:
    torch = pytest.importorskip("torch")
    from scripts.train_teacher import encode_texts

    hidden = torch.tensor([[[3.0, 4.0], [1.0, 0.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])

    class Tokenizer:
        model_max_length = 8

        def __call__(self, texts, **kwargs):
            return {"input_ids": torch.zeros_like(mask), "attention_mask": mask}

    def model(**inputs):
        return SimpleNamespace(last_hidden_state=hidden)

    def encode(pooling):
        pooled = encode_texts(
            model, Tokenizer(), ["x"], device="cpu", max_length=8, pooling=pooling
        )
        return pooled[0].tolist()

    assert encode("cls") == pytest.approx([0.6, 0.8])
    mean = [2.0 / math.sqrt(8.0), 2.0 / math.sqrt(8.0)]
    assert encode("mean") == pytest.approx(mean)


def test_distillation_pools_only_the_teacher_with_teacher_pooling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts import distill_student

    poolings = {}

    def encode_texts(model, tokenizer, texts, *, pooling="mean", **kwargs):
        poolings[model] = pooling
        return torch.nn.functional.normalize(torch.ones(len(texts), 2), dim=-1)

    monkeypatch.setattr(distill_student, "encode_texts", encode_texts)
    distill_student.distillation_batch_loss(
        "student",
        None,
        [distill_student.Teacher("teacher", None, "cls", 1.0)],
        [{"text": "একক"}],
        [0],
        device=torch.device("cpu"),
        max_length=16,
        projection=None,
        prefix_mode="none",
        mse_weight=1.0,
        cos_weight=0.5,
        sim_weight=0.0,
    )
    assert poolings == {"teacher": "cls", "student": "mean"}


def test_teacher_ensemble_cosines_are_the_weighted_teacher_cosines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts import distill_student

    generator = torch.Generator().manual_seed(0)
    embeddings = {
        name: torch.nn.functional.normalize(torch.randn(5, width, generator=generator), dim=-1)
        for name, width in (("e5", 6), ("bge", 9))
    }
    monkeypatch.setattr(
        distill_student, "encode_texts", lambda model, tokenizer, texts, **kwargs: embeddings[model]
    )
    teachers = [
        distill_student.Teacher("e5", None, "mean", 0.25),
        distill_student.Teacher("bge", None, "cls", 0.75),
    ]
    joint = distill_student.encode_teachers(
        teachers,
        ["t"] * 5,
        device="cpu",
        max_length=8,
        indexes=list(range(5)),
        default_prefix_mode="none",
    )
    expected = 0.25 * embeddings["e5"] @ embeddings["e5"].T + 0.75 * (
        embeddings["bge"] @ embeddings["bge"].T
    )
    assert torch.allclose(joint @ joint.T, expected, atol=1e-6)


def _wandb_training_args(**overrides):
    values = {
        "epochs": 1,
        "batch_size": 1,
        "grad_accum_steps": 1,
        "lr": 0.001,
        "weight_decay": 0.0,
        "warmup_steps": 0,
        "seed": 42,
        "max_steps": 2,
        "log_every": 1,
        "data_manifest": None,
        "wandb_project": None,
        "wandb_group": None,
        "wandb_name": None,
    }
    return SimpleNamespace(**(values | overrides))


def _train_two_steps(tmp_path: Path, args) -> tuple[int, float]:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts.train_teacher import open_jsonl, prepare_training, run_training

    path = tmp_path / "rows.jsonl"
    _write_jsonl(path, [{"id": i, "text": str(i + 1), "source": "test"} for i in range(2)])
    model = torch.nn.Linear(1, 1)

    def loss_fn(rows, indexes):
        return model.weight.sum() * 0 + float(rows[0]["text"])

    with open_jsonl(path, schema="text") as data:
        return run_training(model, data, args, prepare_training("cpu", "fp32", 42), loss_fn)


@pytest.mark.usefixtures("block_wandb_import")
def test_training_without_wandb_project_never_imports_wandb(tmp_path: Path) -> None:
    assert _train_two_steps(tmp_path, _wandb_training_args())[0] == 2


def test_training_logs_loss_and_lr_to_wandb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"files": {}}', encoding="utf-8")
    runs = []

    class Run:
        def __init__(self, **kwargs):
            self.init = kwargs
            self.logs = []
            self.summary = {}
            self.finished = False
            runs.append(self)

        def log(self, values, *, step):
            self.logs.append((step, values))

        def finish(self):
            self.finished = True

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=Run))
    args = _wandb_training_args(
        data_manifest=manifest, wandb_project="proj", wandb_group="exp", wandb_name="run"
    )
    steps, final = _train_two_steps(tmp_path, args)
    (run,) = runs
    assert run.init["project"] == "proj" and run.init["group"] == "exp"
    assert run.init["name"] == "run" and run.init["job_type"] == "train"
    assert run.init["config"]["data_manifest_sha256"] == _sha(manifest)
    assert run.init["config"]["lr"] == 0.001
    step_logs = [(step, v) for step, v in run.logs if "train/loss" in v]
    assert [step for step, _ in step_logs] == [1, 2]
    assert sorted(v["train/loss"] for _, v in step_logs) == [1.0, 2.0]
    assert all(v["train/lr"] >= 0 for _, v in step_logs)
    assert run.summary == {"optimizer_steps": steps, "final_loss": final}
    assert run.finished


def test_cpu_training_stages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from banglatok_embed.student import export_student_hf_tokenizer
    from scripts import distill_student, train_teacher
    from scripts.train_student_contrastive import main as student_main
    from scripts.train_teacher import main as teacher_main

    use_cuda = os.environ.get("BANGLA_TRAIN_TEST_CUDA") == "1"
    device, precision = ("cuda", "bf16") if use_cuda else ("cpu", "fp32")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        tokenizer_dir = tmp_path / "teacher-tokenizer"
        export_student_hf_tokenizer(tokenizer_dir)
        tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_dir)
        teacher = transformers.RobertaModel(
            transformers.RobertaConfig(
                vocab_size=27_776,
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=4,
                intermediate_size=128,
                max_position_embeddings=514,
                type_vocab_size=1,
                pad_token_id=0,
                bos_token_id=2,
                eos_token_id=3,
            ),
            add_pooling_layer=False,
        )
        teacher_dir = tmp_path / "teacher"
        teacher.save_pretrained(teacher_dir)
        tokenizer.save_pretrained(teacher_dir)
        contrast = tmp_path / "contrast.jsonl"
        _write_jsonl(
            contrast,
            [
                {
                    "id": "c1",
                    "source": "primary",
                    "lang": "bn",
                    "query": "বাংলা ১",
                    "positive": "উত্তর ১",
                    "negatives": [],
                },
                {
                    "id": "c2",
                    "source": "secondary",
                    "lang": "bn",
                    "query": "বাংলা ২",
                    "positive": "উত্তর ২",
                    "negatives": ["ভুল ১"],
                },
                {
                    "id": "c3",
                    "source": "primary",
                    "lang": "bn",
                    "query": "বাংলা ৩",
                    "positive": "উত্তর ৩",
                    "negatives": ["ভুল ২", "ভুল ৩"],
                },
            ],
        )
        text = tmp_path / "text.jsonl"
        _write_jsonl(
            text, [{"id": f"t{i}", "source": "synthetic", "text": f"শিক্ষা পাঠ {i}"} for i in range(3)]
        )
        parallel = tmp_path / "parallel.jsonl"
        parallel_texts = [
            ("ami banglay likhi", "আমি বাংলায় লিখি"),
            ("amar boi kothay", "আমার বই কোথায়"),
            ("aj brishti hobe", "আজ বৃষ্টি হবে"),
        ]
        _write_jsonl(
            parallel,
            [
                {"id": f"p{i}", "source": "parallel", "source_text": source, "target_text": target}
                for i, (source, target) in enumerate(parallel_texts)
            ],
        )
        anchor = tmp_path / "anchor.jsonl"
        expected_anchors = [
            "query: Explicit question anchor",
            "passage: Explicit passage anchor",
            "query: Legacy query anchor",
            "passage: Generic anchor",
        ]
        seen_anchors = []
        original_encode = train_teacher.encode_texts

        def record_anchors(model, tokenizer, texts, **kwargs):
            seen_anchors.extend(text for text in texts if text.endswith(" anchor"))
            return original_encode(model, tokenizer, texts, **kwargs)

        monkeypatch.setattr(train_teacher, "encode_texts", record_anchors)
        _write_jsonl(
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
        common = [
            "--device",
            device,
            "--precision",
            precision,
            "--epochs",
            "3",
            "--max-steps",
            "1",
            "--log-every",
            "1",
            "--batch-size",
            "2",
            "--grad-accum-steps",
            "4",
            "--max-length",
            "16",
        ]
        teacher_out = tmp_path / "teacher-out"
        teacher_main(
            [
                "--output-dir",
                str(teacher_out),
                "--train-data",
                str(contrast),
                "--english-anchor",
                str(anchor),
                "--model",
                str(teacher_dir),
                "--balance-sources",
                *common,
            ]
        )
        assert seen_anchors == expected_anchors + expected_anchors[:3]
        seen_anchors.clear()
        teacher_manifest = _assert_finite_manifest(teacher_out, "teacher")
        inputs = teacher_manifest["inputs"]
        assert inputs["train_data"]["records"] == 3
        assert inputs["english_anchor"]["records"] == 4
        assert inputs["train_data"]["sha256"] == _sha(contrast)
        assert inputs["english_anchor"]["sha256"] == _sha(anchor)
        student_out = tmp_path / "distilled"
        distill_student.main(
            [
                "--output-dir",
                str(student_out),
                "--distill-data",
                str(text),
                "--parallel-data",
                str(parallel),
                "--teacher",
                str(teacher_out),
                "--preset",
                "tiny",
                *common,
            ]
        )
        distill_manifest = _assert_finite_manifest(student_out, "distill")
        assert distill_manifest["inputs"]["parallel_data"]["sha256"] == _sha(parallel)
        projection = distill_manifest["teacher_projection"]
        assert (projection["teacher_dim"], projection["student_dim"]) == (32, 384)
        assert projection["init"] == "pca_procrustes"
        projection_file = student_out / distill_student.PROJECTION_FILE
        resumed = tmp_path / "distilled-s2"
        distill_student.main(
            [
                "--output-dir",
                str(resumed),
                "--distill-data",
                str(text),
                "--teacher",
                str(teacher_out),
                "--preset",
                "tiny",
                "--resume-from",
                str(student_out),
                *common,
            ]
        )
        resumed_projection = _assert_finite_manifest(resumed, "distill")["teacher_projection"]
        assert resumed_projection["init"] == "parent"
        assert resumed_projection["sha256"] == _sha(projection_file)
        assert (resumed / distill_student.PROJECTION_FILE).read_bytes() == (
            projection_file.read_bytes()
        )
        with pytest.raises(SystemExit) as mismatch_exc:
            distill_student.main(
                [
                    "--output-dir",
                    str(tmp_path / "distilled-bad-proj"),
                    "--distill-data",
                    str(text),
                    "--teacher",
                    str(teacher_out),
                    "--teacher",
                    str(teacher_out),
                    "--preset",
                    "tiny",
                    "--resume-from",
                    str(student_out),
                    *common,
                ]
            )
        assert mismatch_exc.value.code == 2
        refit_dir = tmp_path / "distilled-refit-proj"
        distill_student.main(
            [
                "--output-dir",
                str(refit_dir),
                "--distill-data",
                str(text),
                "--teacher",
                str(teacher_out),
                "--teacher",
                str(teacher_out),
                "--teacher-prefix-mode",
                "e5_mixed",
                "--teacher-prefix-mode",
                "none",
                "--preset",
                "tiny",
                "--resume-from",
                str(student_out),
                "--refit-projection",
                *common,
            ]
        )
        refit_manifest = _assert_finite_manifest(refit_dir, "distill")
        assert refit_manifest["teacher_projection"]["init"] == "pca_procrustes"
        assert refit_manifest["teacher_projection"]["teacher_dim"] == 64
        assert [t["dtype"] for t in refit_manifest["models"]["teachers"]] == ["fp32", "fp32"]
        assert [t["prefix_mode"] for t in refit_manifest["models"]["teachers"]] == [
            "e5_mixed",
            "none",
        ]
        weight_before = (
            transformers.RobertaModel.from_pretrained(student_out, add_pooling_layer=False)
            .embeddings.word_embeddings.weight.detach()
            .clone()
        )
        final_out = tmp_path / "student-final"
        student_main(
            [
                "--output-dir",
                str(final_out),
                "--train-data",
                str(contrast),
                "--student",
                str(student_out),
                "--balance-sources",
                "--english-anchor",
                str(anchor),
                "--teacher",
                str(teacher_out),
                "--margin-mse-weight",
                "0.25",
                "--prefix-mode",
                "e5",
                *common,
            ]
        )
        assert seen_anchors == expected_anchors + expected_anchors[:3]
        final_manifest = _assert_finite_manifest(final_out, "student_contrastive")
        assert final_manifest["inputs"]["english_anchor"]["sha256"] == _sha(anchor)
        assert final_manifest["inputs"]["student"]["files"]["model.safetensors"] == _sha(
            student_out / "model.safetensors"
        )
        assert "teacher" in final_manifest["models"]
        assert capsys.readouterr().out.count("step 1/1") == 5
        assert not torch.equal(
            weight_before,
            transformers.RobertaModel.from_pretrained(
                final_out, add_pooling_layer=False
            ).embeddings.word_embeddings.weight.detach(),
        )
        for filename in ("tokenizer.json", "tokenizer_config.json", "tokenizer_manifest.json"):
            assert (final_out / filename).read_bytes() == (student_out / filename).read_bytes()
            if filename in ("tokenizer.json", "tokenizer_config.json"):
                assert final_manifest["student_tokenizer"]["export_sha256"][filename] == _sha(
                    final_out / filename
                )
        tampered = tmp_path / "tampered"
        shutil.copytree(student_out, tampered)
        with (tampered / "tokenizer.json").open("ab") as stream:
            stream.write(b" ")
        with pytest.raises(SystemExit) as error:
            student_main(
                [
                    "--output-dir",
                    str(tmp_path / "tamper-out"),
                    "--train-data",
                    str(contrast),
                    "--student",
                    str(tampered),
                    *common,
                ]
            )
        assert error.value.code == 2
    finally:
        torch.set_num_threads(old_threads)


def test_distill_balances_shared_sources_across_monolingual_and_parallel(tmp_path: Path) -> None:
    from scripts.distill_student import ConcatData
    from scripts.train_teacher import balanced_source_order, open_jsonl

    mono_path = tmp_path / "mono.jsonl"
    para_path = tmp_path / "parallel.jsonl"
    _write_jsonl(
        mono_path,
        [
            {"id": "m1", "text": "alpha", "source": "s1"},
            {"id": "m2", "text": "beta", "source": "s2"},
        ],
    )
    _write_jsonl(
        para_path,
        [
            {"id": "p1", "source_text": "a", "target_text": "b", "source": "s3"},
            {"id": "p2", "source_text": "c", "target_text": "d", "source": "s1"},
        ],
    )
    with (
        open_jsonl(mono_path, schema="text") as mono,
        open_jsonl(para_path, schema="parallel") as parallel,
    ):
        concat = ConcatData(mono, parallel)
        indexes = balanced_source_order(concat.row_sources, random.Random(42), 6)
        assert Counter(row["source"] for row in concat.get(indexes)) == {"s1": 2, "s2": 2, "s3": 2}


@pytest.mark.parametrize("role", [None, "document"])
def test_anchor_role_rejects_invalid_explicit_values(tmp_path: Path, role: str | None) -> None:
    from scripts.train_teacher import open_jsonl

    path = tmp_path / "anchor.jsonl"
    _write_jsonl(path, [{"id": "a", "text": "anchor", "role": role}])
    with pytest.raises(ValueError, match="role must be query or passage"):
        open_jsonl(path, schema="anchor")


def test_contrastive_ignores_duplicate_and_alternate_positives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts import train_teacher

    def encode(model, tokenizer, texts, **kwargs):
        return torch.tensor([[1.0, 0.0]] * len(texts), requires_grad=True)

    monkeypatch.setattr(train_teacher, "encode_texts", encode)
    rows = [
        {"query": "a", "positive": "x", "negatives": ["z", "n"]},
        {"query": "a", "positive": "y", "negatives": []},
        {"query": "b", "positive": "y", "negatives": []},
        {"query": "c", "positive": "z", "negatives": []},
    ]
    kwargs = {"device": "cpu", "max_length": 16, "temperature": 0.5, "max_negatives": 2}
    loss = train_teacher.contrastive_batch_loss(None, None, rows, **kwargs)
    assert loss.item() == pytest.approx((2 * math.log(3) + math.log(4) + math.log(5)) / 4)
    ordinary_loss = train_teacher.contrastive_batch_loss(None, None, [rows[1], rows[3]], **kwargs)
    assert ordinary_loss.item() == pytest.approx(math.log(2))


def test_distill_resume_verifies_and_preserves_checkpoint_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from banglatok_embed.student import STUDENT_PRESETS, StudentConfig, build_student_encoder
    from scripts import distill_student

    monkeypatch.setitem(STUDENT_PRESETS, "tiny", StudentConfig(1, 16, 4))
    parent = tmp_path / "parent"
    tokenizer_manifest = _export(parent)
    build_student_encoder("tiny").save_pretrained(parent)
    weights = parent / "model.safetensors"
    expected_weight_digest = _sha(weights)
    model_config = parent / "config.json"
    valid_model_config = model_config.read_text()
    invalid_config = json.loads(valid_model_config)
    invalid_config["max_position_embeddings"] = 128
    model_config.write_text(json.dumps(invalid_config))
    data_path = tmp_path / "mono.jsonl"
    _write_jsonl(data_path, [{"id": "m", "text": "hello world", "source": "test"}])
    output = tmp_path / "resumed"
    args = [
        "--resume-from",
        str(parent),
        "--teacher",
        str(parent),
        "--distill-data",
        str(data_path),
        "--output-dir",
        str(output),
        "--device",
        "cpu",
        "--preset",
        "tiny",
        "--max-steps",
        "1",
        "--max-length",
        "16",
    ]
    with pytest.raises(SystemExit) as mismatch:
        distill_student.main(args)
    assert mismatch.value.code == 2
    assert "inconsistent with preset tiny" in capsys.readouterr().err
    assert not output.exists()
    model_config.write_text(valid_model_config)

    tokenizer_config = parent / "tokenizer_config.json"
    cfg = json.loads(tokenizer_config.read_text())
    cfg["model_max_length"] = 7
    tokenizer_config.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as mismatch:
        distill_student.main(args)
    assert mismatch.value.code == 2
    assert "tokenizer_config.json: SHA-256 mismatch" in capsys.readouterr().err
    assert not output.exists()
    tokenizer_manifest["export_sha256"]["tokenizer_config.json"] = _sha(tokenizer_config)
    (parent / "tokenizer_manifest.json").write_text(json.dumps(tokenizer_manifest))

    seen_student_lengths = []
    real_encode = distill_student.encode_texts
    real_run = distill_student.run_training

    def record_tokenizer(model, tokenizer, texts, **kwargs):
        if model.training:
            seen_student_lengths.append(tokenizer.model_max_length)
        return real_encode(model, tokenizer, texts, **kwargs)

    def replace_parent_after_loading(*args, **kwargs):
        weights.rename(tmp_path / "initial.safetensors")
        weights.write_bytes(b"replaced after loading")
        return real_run(*args, **kwargs)

    monkeypatch.setattr(distill_student, "encode_texts", record_tokenizer)
    monkeypatch.setattr(distill_student, "run_training", replace_parent_after_loading)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        distill_student.main(args)
    finally:
        torch.set_num_threads(old_threads)
    assert seen_student_lengths == [7]
    manifest = _assert_finite_manifest(output, "distill")
    assert manifest["models"]["student"]["resume_from"]["files"]["model.safetensors"] == (
        expected_weight_digest
    )
    for name in ("tokenizer.json", "tokenizer_config.json", "tokenizer_manifest.json"):
        assert (output / name).read_bytes() == (parent / name).read_bytes()


def test_vocab_transplant_and_distill_init_from(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import transformers
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from banglatok_embed.student import build_student_encoder, init_student_from_pretrained
    from scripts import distill_student

    src_dir = tmp_path / "xlmr-src"
    src_dir.mkdir()
    src_vocab = {
        "<s>": 0,
        "<pad>": 1,
        "</s>": 2,
        "<unk>": 3,
        "hello": 4,
        "world": 5,
        "bangla": 6,
        "<mask>": 7,
    }
    tok = HFTokenizer(WordLevel(vocab=src_vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    fast_tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        mask_token="<mask>",
    )
    fast_tok.save_pretrained(src_dir)
    src_cfg = transformers.XLMRobertaConfig(
        vocab_size=len(src_vocab),
        hidden_size=384,
        num_hidden_layers=4,
        num_attention_heads=6,
        intermediate_size=1536,
        max_position_embeddings=514,
        type_vocab_size=1,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        layer_norm_eps=1e-5,
    )
    src_model = transformers.XLMRobertaModel(src_cfg, add_pooling_layer=False)
    src_model.save_pretrained(src_dir)

    student = build_student_encoder("tiny")
    from banglatok_embed.student import export_student_hf_tokenizer

    tok_dir = tmp_path / "student-tok"
    export_student_hf_tokenizer(tok_dir, add_mask_token=True)
    student_tok = transformers.AutoTokenizer.from_pretrained(tok_dir)
    summary = init_student_from_pretrained(student, student_tok, src_model, fast_tok)
    assert summary["layer_indices"] == [0, 1, 2, 3]
    assert summary["layer_norm_eps"] == pytest.approx(1e-5)
    assert student.config.layer_norm_eps == pytest.approx(1e-5)
    assert torch.equal(
        student.embeddings.position_embeddings.weight[0],
        src_model.embeddings.position_embeddings.weight[1],
    )
    assert torch.equal(
        student.embeddings.position_embeddings.weight[1:513],
        src_model.embeddings.position_embeddings.weight[2:514],
    )
    assert torch.equal(
        student.embeddings.word_embeddings.weight[0],
        src_model.embeddings.word_embeddings.weight[1],
    )
    assert torch.equal(
        student.embeddings.word_embeddings.weight[27_760],
        src_model.embeddings.word_embeddings.weight[7],
    )

    mono_path = tmp_path / "mono.jsonl"
    mono_path.write_text(
        json.dumps({"id": "d1", "text": "hello world", "source": "s1"}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "distill-init-out"
    distill_student.main(
        [
            "--output-dir",
            str(out_dir),
            "--distill-data",
            str(mono_path),
            "--teacher",
            str(src_dir),
            "--init-from",
            str(src_dir),
            "--preset",
            "tiny",
            "--epochs",
            "2",
            "--max-steps",
            "1",
            "--warmup-steps",
            "0",
            "--batch-size",
            "1",
            "--grad-accum-steps",
            "1",
            "--max-length",
            "16",
            "--log-every",
            "1",
        ]
    )
    manifest = json.loads((out_dir / "training_manifest.json").read_text(encoding="utf-8"))
    assert math.isfinite(manifest["final_loss"])
    init_info = manifest["models"]["student"]["init_from"]
    assert init_info["strategy"] == "mean_subtoken_vocab_transplant"

    resumed_dir = tmp_path / "distill-resume-out"
    distill_student.main(
        [
            "--output-dir",
            str(resumed_dir),
            "--distill-data",
            str(mono_path),
            "--teacher",
            str(src_dir),
            "--resume-from",
            str(out_dir),
            "--preset",
            "tiny",
            "--epochs",
            "2",
            "--max-steps",
            "1",
            "--warmup-steps",
            "0",
            "--batch-size",
            "1",
            "--grad-accum-steps",
            "1",
            "--max-length",
            "16",
            "--log-every",
            "1",
        ]
    )
    resumed_manifest = json.loads(
        (resumed_dir / "training_manifest.json").read_text(encoding="utf-8")
    )
    assert math.isfinite(resumed_manifest["final_loss"])
    resume_info = resumed_manifest["models"]["student"]["resume_from"]
    assert resume_info["path"] == str(out_dir.resolve())
    assert "model.safetensors" in resume_info["files"]


def test_per_teacher_prefix_mode_and_contrastive_skip_banglish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from scripts import distill_student, train_teacher

    seen: dict[str, list[str]] = {}

    def fake_encode(model, _tok, texts, *, device, max_length, pooling="mean"):
        seen.setdefault(model, []).extend(texts)
        vec = torch.ones((len(texts), 4), dtype=torch.float32, requires_grad=(model == "student"))
        return torch.nn.functional.normalize(vec, dim=-1)

    monkeypatch.setattr(distill_student, "encode_texts", fake_encode)
    teachers = [
        distill_student.Teacher("e5", None, "mean", 0.5, "e5_mixed"),
        distill_student.Teacher("bge", None, "cls", 0.5, "none"),
    ]
    rows = [{"text": "hello", "source": "s"}, {"text": "world", "source": "s"}]
    distill_student.distillation_batch_loss(
        "student",
        None,
        teachers,
        rows,
        [0, 1],
        device="cpu",
        max_length=16,
        projection=torch.eye(8, 4),
        prefix_mode="e5_mixed",
        mse_weight=1.0,
        cos_weight=0.0,
        sim_weight=0.0,
    )
    assert seen["student"] == ["query: hello", "passage: world"]
    assert seen["e5"] == ["query: hello", "passage: world"]
    assert seen["bge"] == ["hello", "world"]

    teacher_calls: list[tuple[list[str], str]] = []

    def fake_contrastive_encode(model, _tok, texts, *, device, max_length, pooling="mean"):
        if model == "teacher":
            teacher_calls.append((list(texts), pooling))
        base = torch.arange(len(texts) * 4, dtype=torch.float32).reshape(len(texts), 4) + 1.0
        if model == "student":
            base = base.requires_grad_(True)
        return torch.nn.functional.normalize(base, dim=-1)

    monkeypatch.setattr(train_teacher, "encode_texts", fake_contrastive_encode)
    banglish_only = [
        {"query": "ami", "positive": "আমি", "negatives": ["তুমি"], "lang": "banglish", "source": "s"}
    ]
    train_teacher.contrastive_batch_loss(
        "student",
        None,
        banglish_only,
        device="cpu",
        max_length=16,
        temperature=0.05,
        max_negatives=1,
        prefixes=train_teacher.E5_PREFIXES,
        teacher=("teacher", None),
        teacher_pooling="cls",
        teacher_prefixes=("", ""),
        teacher_skip_banglish=True,
        margin_mse_weight=0.5,
    )
    assert teacher_calls == []

    mixed = [
        *banglish_only,
        {"query": "who", "positive": "ans", "negatives": ["bad"], "lang": "en", "source": "s"},
    ]
    train_teacher.contrastive_batch_loss(
        "student",
        None,
        mixed,
        device="cpu",
        max_length=16,
        temperature=0.05,
        max_negatives=1,
        prefixes=train_teacher.E5_PREFIXES,
        teacher=("teacher", None),
        teacher_pooling="cls",
        teacher_prefixes=("", ""),
        teacher_skip_banglish=True,
        margin_mse_weight=0.5,
    )
    assert len(teacher_calls) == 2
    assert teacher_calls[0] == (["ami", "who"], "cls")
