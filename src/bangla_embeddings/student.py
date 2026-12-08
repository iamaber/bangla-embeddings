"""Pinned bn-bpe-28k tokenizer and compact RoBERTa student helpers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class StudentConfig:
    """Dimensions and token IDs for one compact student preset."""

    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    base_vocab_size: int = 27_760
    mask_token_id: int = 27_760
    vocab_size: int = 27_776
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3
    max_position_embeddings: int = 514


STUDENT_PRESETS: dict[str, StudentConfig] = {
    "tiny": StudentConfig(4, 384, 6),
    "small": StudentConfig(6, 512, 8),
    "compact": StudentConfig(6, 768, 12),
}


def export_student_hf_tokenizer(out_dir: str | Path, add_mask_token: bool = True) -> dict[str, Any]:
    """Export the verified pinned tokenizer, optionally reserving its mask ID."""
    import banglatok

    from scripts.common import sha256_file, write_manifest
    from scripts.verify_tokenizer import EXPECTED_SHA256, MODEL_NAME, verify_tokenizer

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_tokenizer(out_dir)

    if add_mask_token:
        tokenizer_path = out_dir / "tokenizer.json"
        config_path = out_dir / "tokenizer_config.json"
        tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        model = tokenizer_data.get("model", {})
        vocab = model.get("vocab")
        if not isinstance(vocab, dict) or len(vocab) != 27_760:
            raise ValueError("tokenizer model must contain exactly 27,760 vocabulary entries")
        added_tokens = tokenizer_data.setdefault("added_tokens", [])
        if not isinstance(added_tokens, list):
            raise ValueError("tokenizer added_tokens must be a list")
        if (
            "<mask>" in vocab
            or 27_760 in vocab.values()
            or any(
                isinstance(entry, dict)
                and (entry.get("id") == 27_760 or entry.get("content") == "<mask>")
                for entry in added_tokens
            )
        ):
            raise ValueError("tokenizer already contains conflicting mask token or ID")
        vocab["<mask>"] = 27_760
        added_tokens.append(
            {
                "id": 27_760,
                "content": "<mask>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
        config_data["mask_token"] = "<mask>"
        tokenizer_path.write_text(
            json.dumps(tokenizer_data, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        config_path.write_text(
            json.dumps(config_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    version = getattr(banglatok, "__version__", None)
    if version is None:
        from importlib.metadata import PackageNotFoundError
        from importlib.metadata import version as package_version

        try:
            version = package_version("banglatok")
        except PackageNotFoundError:
            version = "unknown"
    manifest = {
        "model": MODEL_NAME,
        "banglatok_version": version,
        "base_vocab_size": 27_760,
        "vocab_size": 27_776,
        "mask_token_id": 27_760 if add_mask_token else None,
        "source_sha256": {name: EXPECTED_SHA256[name] for name in EXPECTED_SHA256},
        "export_sha256": {
            name: sha256_file(out_dir / name)
            for name in ("tokenizer.json", "tokenizer_config.json")
        },
    }
    write_manifest(out_dir / "tokenizer_manifest.json", manifest)
    return manifest


def build_student_encoder(preset: str, *, dropout: float = 0.1) -> Any:
    """Construct an unpooled Hugging Face RoBERTa student from a named preset."""
    try:
        dimensions = STUDENT_PRESETS[preset]
    except KeyError as exc:
        raise ValueError(
            f"unknown student preset {preset!r}; choose from {', '.join(STUDENT_PRESETS)}"
        ) from exc
    if not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("dropout must be finite and in [0, 1)")

    from transformers import RobertaConfig, RobertaModel

    config = RobertaConfig(
        vocab_size=dimensions.vocab_size,
        hidden_size=dimensions.hidden_size,
        num_hidden_layers=dimensions.num_hidden_layers,
        num_attention_heads=dimensions.num_attention_heads,
        intermediate_size=4 * dimensions.hidden_size,
        max_position_embeddings=dimensions.max_position_embeddings,
        type_vocab_size=1,
        pad_token_id=dimensions.pad_token_id,
        bos_token_id=dimensions.bos_token_id,
        eos_token_id=dimensions.eos_token_id,
        hidden_dropout_prob=dropout,
        attention_probs_dropout_prob=dropout,
    )
    config.mask_token_id = dimensions.mask_token_id
    config.student_preset = preset
    return RobertaModel(config, add_pooling_layer=False)


def mean_pool_and_normalize(hidden_states: Any, attention_mask: Any) -> Any:
    """Mean-pool non-padding states in fp32 and L2-normalize each row."""
    import torch
    import torch.nn.functional as functional

    mask = attention_mask.to(dtype=torch.bool).unsqueeze(-1)
    states = hidden_states.float().masked_fill(~mask, 0.0)
    pooled = states.sum(dim=1) / mask.sum(dim=1).clamp_min(1).float()
    pooled = functional.normalize(pooled, p=2, dim=-1)
    return pooled


def init_student_from_pretrained(
    student: Any,
    student_tokenizer: Any,
    source_model: Any,
    source_tokenizer: Any,
) -> dict[str, Any]:
    """Initialize a compact student via mean-subtoken vocab transplant and layer selection."""
    import torch

    src_cfg = source_model.config
    dst_cfg = student.config
    if (
        dst_cfg.hidden_size != src_cfg.hidden_size
        or dst_cfg.num_attention_heads != src_cfg.num_attention_heads
        or dst_cfg.intermediate_size != src_cfg.intermediate_size
    ):
        raise ValueError(
            "student and source_model must share hidden_size, heads, and intermediate_size"
        )

    dst_cfg.layer_norm_eps = src_cfg.layer_norm_eps
    for module in student.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.eps = src_cfg.layer_norm_eps

    with torch.no_grad():
        student.embeddings.LayerNorm.load_state_dict(source_model.embeddings.LayerNorm.state_dict())
        student.embeddings.token_type_embeddings.weight[0].copy_(
            source_model.embeddings.token_type_embeddings.weight[0]
        )

        src_pos = source_model.embeddings.position_embeddings.weight.detach()
        dst_pos = student.embeddings.position_embeddings.weight
        src_pad = int(src_cfg.pad_token_id)
        dst_pad = int(dst_cfg.pad_token_id)
        dst_pos[dst_pad].copy_(src_pos[src_pad])
        usable = min(dst_pos.shape[0] - (dst_pad + 1), src_pos.shape[0] - (src_pad + 1))
        if usable > 0:
            dst_pos[dst_pad + 1 : dst_pad + 1 + usable].copy_(
                src_pos[src_pad + 1 : src_pad + 1 + usable]
            )

        src_emb = source_model.embeddings.word_embeddings.weight.detach().float()
        src_mean = src_emb.mean(dim=0)
        dst_emb = student.embeddings.word_embeddings.weight
        dst_emb.copy_(src_mean.unsqueeze(0).expand_as(dst_emb))

        unk_id = student_tokenizer.unk_token_id if student_tokenizer.unk_token_id is not None else 1
        special_pairs = (
            (dst_cfg.pad_token_id, source_tokenizer.pad_token_id),
            (unk_id, source_tokenizer.unk_token_id),
            (dst_cfg.bos_token_id, source_tokenizer.bos_token_id),
            (dst_cfg.eos_token_id, source_tokenizer.eos_token_id),
            (getattr(dst_cfg, "mask_token_id", None), source_tokenizer.mask_token_id),
        )
        special_ids: set[int] = set()
        for dst_id, src_id in special_pairs:
            if (
                dst_id is not None
                and src_id is not None
                and 0 <= int(dst_id) < dst_emb.shape[0]
                and 0 <= int(src_id) < src_emb.shape[0]
            ):
                dst_emb[int(dst_id)].copy_(src_emb[int(src_id)])
                special_ids.add(int(dst_id))

        regular_limit = min(int(dst_cfg.vocab_size), int(student_tokenizer.vocab_size), 27_760)
        matched_tokens = 0
        total_regular = 0
        for tid in range(regular_limit):
            if tid in special_ids:
                continue
            total_regular += 1
            piece = student_tokenizer.decode([tid], skip_special_tokens=False)
            if not piece or all(ch == "\ufffd" for ch in piece):
                continue
            src_ids = [
                idx
                for idx in source_tokenizer.encode(piece, add_special_tokens=False)
                if 0 <= idx < src_emb.shape[0]
            ]
            if src_ids:
                dst_emb[tid].copy_(src_emb[src_ids].mean(dim=0))
                matched_tokens += 1

        n_src = len(source_model.encoder.layer)
        n_dst = len(student.encoder.layer)
        if n_dst == 1:
            layer_indices = [0]
        else:
            layer_indices = [round(i * (n_src - 1) / (n_dst - 1)) for i in range(n_dst)]
        for dst_i, src_i in enumerate(layer_indices):
            student.encoder.layer[dst_i].load_state_dict(source_model.encoder.layer[src_i].state_dict())

    return {
        "strategy": "mean_subtoken_vocab_transplant",
        "layer_indices": layer_indices,
        "matched_tokens": matched_tokens,
        "total_regular_tokens": total_regular,
        "layer_norm_eps": float(src_cfg.layer_norm_eps),
    }
