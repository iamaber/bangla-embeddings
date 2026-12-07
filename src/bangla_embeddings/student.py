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
