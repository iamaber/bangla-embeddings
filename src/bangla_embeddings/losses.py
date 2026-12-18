from __future__ import annotations

import math
from typing import Any


def _validate_pair(left: Any, right: Any, left_name: str, right_name: str) -> None:
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError(f"{left_name} and {right_name} must be rank-2 tensors")
    if left.shape != right.shape:
        raise ValueError(f"{left_name} and {right_name} must have matching shapes")
    if left.shape[0] == 0 or left.shape[1] == 0:
        raise ValueError(f"{left_name} and {right_name} must be nonempty")


def info_nce_loss(
    query_emb: Any,
    pos_emb: Any,
    neg_emb: Any | None = None,
    temperature: float = 0.05,
    false_negative_mask: Any | None = None,
    reduction: str = "mean",
) -> Any:
    """Compute diagonal-label InfoNCE, excluding masked off-diagonal positives."""
    import torch
    import torch.nn.functional as functional

    _validate_pair(query_emb, pos_emb, "query_emb", "pos_emb")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    batch_size, width = query_emb.shape
    if neg_emb is not None:
        if neg_emb.ndim == 2:
            if neg_emb.shape[1] != width:
                raise ValueError("negative embedding width must match query embeddings")
            if neg_emb.shape[0] == 0:
                neg_emb = None
        elif neg_emb.ndim == 3:
            if neg_emb.shape[0] != batch_size or neg_emb.shape[2] != width:
                raise ValueError("per-query negatives must have shape [B,N,D]")
            if neg_emb.shape[1] == 0:
                neg_emb = None
        else:
            raise ValueError("neg_emb must have shape [N,D] or [B,N,D]")

    with torch.autocast(device_type=query_emb.device.type, enabled=False):
        query = query_emb.float()
        positive = pos_emb.float()
        logits = query @ positive.T
        if false_negative_mask is not None:
            if false_negative_mask.shape != (batch_size, batch_size):
                raise ValueError("false_negative_mask must have shape [B, B]")
            mask = false_negative_mask.to(device=logits.device, dtype=torch.bool).clone()
            mask.fill_diagonal_(False)
            logits = logits.masked_fill(mask, -torch.inf)
        if neg_emb is not None:
            negative = neg_emb.float()
            if negative.ndim == 2:
                logits = torch.cat((logits, query @ negative.T), dim=1)
            else:
                logits = torch.cat(
                    (logits, torch.bmm(query.unsqueeze(1), negative.transpose(1, 2)).squeeze(1)),
                    dim=1,
                )
        logits = logits / temperature
        labels = torch.arange(batch_size, device=query.device)
        return functional.cross_entropy(logits, labels, reduction=reduction)


def distillation_loss(
    student_emb: Any,
    teacher_emb: Any,
    mse_weight: float = 1.0,
    cos_weight: float = 0.5,
) -> Any:
    """Combine fp32 mean-squared and cosine embedding errors."""
    import torch.nn.functional as functional

    _validate_pair(student_emb, teacher_emb, "student_emb", "teacher_emb")
    if not math.isfinite(mse_weight) or mse_weight < 0:
        raise ValueError("mse_weight must be finite and nonnegative")
    if not math.isfinite(cos_weight) or cos_weight < 0:
        raise ValueError("cos_weight must be finite and nonnegative")
    student = student_emb.float()
    teacher = teacher_emb.detach().float()
    return mse_weight * functional.mse_loss(student, teacher) + cos_weight * (
        1 - functional.cosine_similarity(student, teacher, dim=-1).mean()
    )


def relational_distillation_loss(
    student_emb: Any, teacher_emb: Any, temperature: float = 0.05
) -> Any:
    """Match cosine geometry between batches, allowing different embedding widths."""
    import torch
    import torch.nn.functional as functional

    if student_emb.ndim != 2 or teacher_emb.ndim != 2:
        raise ValueError("student_emb and teacher_emb must be rank-2 tensors")
    if student_emb.shape[0] != teacher_emb.shape[0]:
        raise ValueError("student_emb and teacher_emb must have matching batch sizes")
    if not student_emb.numel() or not teacher_emb.numel():
        raise ValueError("student_emb and teacher_emb must be nonempty")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    with torch.autocast(device_type=student_emb.device.type, enabled=False):
        student = functional.normalize(student_emb.float(), dim=-1)
        teacher = functional.normalize(teacher_emb.detach().float(), dim=-1)
        student_sim = student @ student.T
        teacher_sim = teacher @ teacher.T
        return functional.mse_loss(student_sim, teacher_sim) + functional.kl_div(
            (student_sim / temperature).log_softmax(dim=-1),
            (teacher_sim / temperature).log_softmax(dim=-1),
            reduction="batchmean",
            log_target=True,
        )


def margin_mse_loss(
    student_pos_sim: Any, student_neg_sim: Any, teacher_pos_sim: Any, teacher_neg_sim: Any
) -> Any:
    import torch.nn.functional as functional

    if not student_pos_sim.numel() or any(
        sim.shape != student_pos_sim.shape
        for sim in (student_neg_sim, teacher_pos_sim, teacher_neg_sim)
    ):
        raise ValueError("similarity tensors must have matching nonempty shapes")
    student_margin = student_pos_sim.float() - student_neg_sim.float()
    teacher_margin = teacher_pos_sim.detach().float() - teacher_neg_sim.detach().float()
    return functional.mse_loss(student_margin, teacher_margin)


def listwise_kd_loss(student_logits: Any, teacher_logits: Any, mask: Any) -> Any:
    """Mean KL(teacher || student) over each row's valid candidates (``mask`` true)."""
    import torch
    import torch.nn.functional as functional

    if student_logits.ndim != 2:
        raise ValueError("student_logits, teacher_logits and mask must be 2D tensors")
    if student_logits.shape != teacher_logits.shape or student_logits.shape != mask.shape:
        raise ValueError("student_logits, teacher_logits and mask must share one shape")
    mask = mask.to(device=student_logits.device, dtype=torch.bool)
    if not mask.numel() or not mask.any(dim=1).all():
        raise ValueError("every row needs at least one valid candidate")
    with torch.autocast(device_type=student_logits.device.type, enabled=False):
        student = functional.log_softmax(student_logits.float().masked_fill(~mask, -torch.inf), 1)
        teacher = functional.log_softmax(
            teacher_logits.detach().float().masked_fill(~mask, -torch.inf), 1
        )
        terms = teacher.exp() * (teacher - student)
        return terms.masked_fill(~mask, 0.0).sum(1).mean()


def english_retention_loss(current_emb: Any, anchor_emb: Any) -> Any:
    """Penalize cosine drift from detached English anchor embeddings."""
    import torch.nn.functional as functional

    _validate_pair(current_emb, anchor_emb, "current_emb", "anchor_emb")
    current = current_emb.float()
    anchor = anchor_emb.detach().float()
    return (1 - functional.cosine_similarity(current, anchor, dim=-1)).mean()
