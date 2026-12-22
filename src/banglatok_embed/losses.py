from __future__ import annotations

import math
from typing import Any


def _validate_pair(left: Any, right: Any, left_name: str, right_name: str) -> None:
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError(f"{left_name} and {right_name} must be rank-2 tensors")
    if left.shape != right.shape:
        raise ValueError(f"{left_name} and {right_name} must have matching shapes")
    if not left.shape[0] or not left.shape[1]:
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
    import torch.nn.functional as F

    _validate_pair(query_emb, pos_emb, "query_emb", "pos_emb")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    batch_size, width = query_emb.shape
    if neg_emb is not None:
        if neg_emb.ndim == 2:
            if neg_emb.shape[1] != width:
                raise ValueError("negative embedding width must match query embeddings")
            neg_emb = neg_emb if neg_emb.shape[0] else None
        elif neg_emb.ndim == 3:
            if neg_emb.shape[0] != batch_size or neg_emb.shape[2] != width:
                raise ValueError("per-query negatives must have shape [B,N,D]")
            neg_emb = neg_emb if neg_emb.shape[1] else None
        else:
            raise ValueError("neg_emb must have shape [N,D] or [B,N,D]")

    with torch.autocast(device_type=query_emb.device.type, enabled=False):
        query, positive = query_emb.float(), pos_emb.float()
        logits = query @ positive.T
        if false_negative_mask is not None:
            if false_negative_mask.shape != (batch_size, batch_size):
                raise ValueError("false_negative_mask must have shape [B, B]")
            mask = false_negative_mask.to(device=logits.device, dtype=torch.bool).clone()
            mask.fill_diagonal_(False)
            logits = logits.masked_fill(mask, -torch.inf)
        if neg_emb is not None:
            neg = neg_emb.float()
            neg_logits = (
                query @ neg.T
                if neg.ndim == 2
                else torch.bmm(query.unsqueeze(1), neg.transpose(1, 2)).squeeze(1)
            )
            logits = torch.cat((logits, neg_logits), dim=1)
        labels = torch.arange(batch_size, device=query.device)
        return F.cross_entropy(logits / temperature, labels, reduction=reduction)


def distillation_loss(
    student_emb: Any, teacher_emb: Any, mse_weight: float = 1.0, cos_weight: float = 0.5
) -> Any:
    """Combine fp32 mean-squared and cosine embedding errors."""
    import torch.nn.functional as F

    _validate_pair(student_emb, teacher_emb, "student_emb", "teacher_emb")
    if not math.isfinite(mse_weight) or mse_weight < 0:
        raise ValueError("mse_weight must be finite and nonnegative")
    if not math.isfinite(cos_weight) or cos_weight < 0:
        raise ValueError("cos_weight must be finite and nonnegative")
    student, teacher = student_emb.float(), teacher_emb.detach().float()
    return mse_weight * F.mse_loss(student, teacher) + cos_weight * (
        1 - F.cosine_similarity(student, teacher, dim=-1).mean()
    )


def relational_distillation_loss(
    student_emb: Any, teacher_emb: Any, temperature: float = 0.05
) -> Any:
    """Match cosine geometry between batches, allowing different embedding widths."""
    import torch
    import torch.nn.functional as F

    if student_emb.ndim != 2 or teacher_emb.ndim != 2:
        raise ValueError("student_emb and teacher_emb must be rank-2 tensors")
    if student_emb.shape[0] != teacher_emb.shape[0]:
        raise ValueError("student_emb and teacher_emb must have matching batch sizes")
    if not student_emb.numel() or not teacher_emb.numel():
        raise ValueError("student_emb and teacher_emb must be nonempty")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    with torch.autocast(device_type=student_emb.device.type, enabled=False):
        s_norm = F.normalize(student_emb.float(), dim=-1)
        t_norm = F.normalize(teacher_emb.detach().float(), dim=-1)
        s_sim, t_sim = s_norm @ s_norm.T, t_norm @ t_norm.T
        return F.mse_loss(s_sim, t_sim) + F.kl_div(
            (s_sim / temperature).log_softmax(dim=-1),
            (t_sim / temperature).log_softmax(dim=-1),
            reduction="batchmean",
            log_target=True,
        )


def margin_mse_loss(
    student_pos_sim: Any, student_neg_sim: Any, teacher_pos_sim: Any, teacher_neg_sim: Any
) -> Any:
    import torch.nn.functional as F

    if not student_pos_sim.numel() or any(
        sim.shape != student_pos_sim.shape
        for sim in (student_neg_sim, teacher_pos_sim, teacher_neg_sim)
    ):
        raise ValueError("similarity tensors must have matching nonempty shapes")
    return F.mse_loss(
        student_pos_sim.float() - student_neg_sim.float(),
        teacher_pos_sim.detach().float() - teacher_neg_sim.detach().float(),
    )


def listwise_kd_loss(student_logits: Any, teacher_logits: Any, mask: Any) -> Any:
    """Mean KL(teacher || student) over each row's valid candidates (``mask`` true)."""
    import torch
    import torch.nn.functional as F

    if student_logits.ndim != 2:
        raise ValueError("student_logits, teacher_logits and mask must be 2D tensors")
    if student_logits.shape != teacher_logits.shape or student_logits.shape != mask.shape:
        raise ValueError("student_logits, teacher_logits and mask must share one shape")
    mask = mask.to(device=student_logits.device, dtype=torch.bool)
    if not mask.numel() or not mask.any(dim=1).all():
        raise ValueError("every row needs at least one valid candidate")
    with torch.autocast(device_type=student_logits.device.type, enabled=False):
        student = F.log_softmax(student_logits.float().masked_fill(~mask, -torch.inf), 1)
        teacher = F.log_softmax(teacher_logits.detach().float().masked_fill(~mask, -torch.inf), 1)
        return (teacher.exp() * (teacher - student)).masked_fill(~mask, 0.0).sum(1).mean()


def english_retention_loss(current_emb: Any, anchor_emb: Any) -> Any:
    """Penalize cosine drift from detached English anchor embeddings."""
    import torch.nn.functional as F

    _validate_pair(current_emb, anchor_emb, "current_emb", "anchor_emb")
    return (
        1 - F.cosine_similarity(current_emb.float(), anchor_emb.detach().float(), dim=-1)
    ).mean()
