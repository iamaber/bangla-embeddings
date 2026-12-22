from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

_BYTE_FALLBACK_TOKEN = re.compile(r"<0x([0-9A-F]{2})>")

MODEL_NAME = "bn-bpe-28k"
VOCAB_SIZE = 27_760
EXPECTED_SHA256 = {
    "bn-bpe-28k.bntok": "508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd",
}
LEGACY_SOURCE_SHA256 = {
    "bn-bpe-28k.json": "d976c61f5a97256d97985e707648197e7af6824fa9a146f1ca4b83f70c4d6906",
    **EXPECTED_SHA256,
}
SAMPLES = {
    "Bangla": "  আমি বাংলায়\tগান গাই।  ",
    "Banglish": "  Ami banglay\n gaan gai.  ",
    "code-mixed": "meetingটা\t১০টায়, don't be late 🙂",
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Write a formatted manifest JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_tokenizer(export_hf: Path | None = None) -> dict[str, str]:
    """Check the installed banglatok artifacts, vocabulary, and round trips; return hashes."""
    import banglatok

    pretrained = Path(banglatok.__file__).resolve().parent / "pretrained"
    hashes: dict[str, str] = {}
    for filename, expected in EXPECTED_SHA256.items():
        path = pretrained / filename
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"{path}: SHA-256 mismatch (expected {expected}, got {actual})")
        hashes[filename] = actual

    with banglatok.Tokenizer.from_pretrained(MODEL_NAME) as tok:
        if tok.vocab_size != VOCAB_SIZE:
            raise ValueError(f"{MODEL_NAME}: expected {VOCAB_SIZE} tokens, got {tok.vocab_size}")
        for label, text in SAMPLES.items():
            if tok.decode(tok.encode(text)) != banglatok.normalize(text):
                raise ValueError(f"{MODEL_NAME}: {label} round trip failed")
        if export_hf is not None:
            tok.save_huggingface(str(export_hf))
            for filename in ("tokenizer.json", "tokenizer_config.json"):
                path = export_hf / filename
                hashes[str(path)] = sha256_file(path)
    return hashes


@dataclass(frozen=True, slots=True)
class StudentConfig:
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
    "base": StudentConfig(12, 768, 12),
}


def export_student_hf_tokenizer(out_dir: str | Path, add_mask_token: bool = True) -> dict[str, Any]:
    """Export the verified pinned tokenizer, optionally reserving its mask ID."""
    import banglatok

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_tokenizer(out_dir)

    if add_mask_token:
        tok_path, cfg_path = out_dir / "tokenizer.json", out_dir / "tokenizer_config.json"
        tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        vocab = tok_data.get("model", {}).get("vocab")
        if not isinstance(vocab, dict) or len(vocab) != VOCAB_SIZE:
            raise ValueError("tokenizer model must contain exactly 27,760 vocabulary entries")
        added = tok_data.setdefault("added_tokens", [])
        if not isinstance(added, list):
            raise ValueError("tokenizer added_tokens must be a list")
        if (
            "<mask>" in vocab
            or VOCAB_SIZE in vocab.values()
            or any(
                isinstance(e, dict) and (e.get("id") == VOCAB_SIZE or e.get("content") == "<mask>")
                for e in added
            )
        ):
            raise ValueError("tokenizer already contains conflicting mask token or ID")
        vocab["<mask>"] = VOCAB_SIZE
        added.append(
            {
                "id": VOCAB_SIZE,
                "content": "<mask>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
        cfg_data["mask_token"] = "<mask>"
        tok_path.write_text(
            json.dumps(tok_data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
        )
        write_manifest(cfg_path, cfg_data)

    try:
        version = getattr(banglatok, "__version__", None) or package_version("banglatok")
    except PackageNotFoundError:
        version = "unknown"
    manifest = {
        "model": MODEL_NAME,
        "banglatok_version": version,
        "base_vocab_size": VOCAB_SIZE,
        "vocab_size": 27_776,
        "mask_token_id": VOCAB_SIZE if add_mask_token else None,
        "source_sha256": dict(EXPECTED_SHA256),
        "export_sha256": {
            name: sha256_file(out_dir / name)
            for name in ("tokenizer.json", "tokenizer_config.json")
        },
    }
    write_manifest(out_dir / "tokenizer_manifest.json", manifest)
    return manifest


def build_student_encoder(preset: str, *, dropout: float = 0.1) -> Any:
    """Construct an unpooled Hugging Face RoBERTa student from a named preset."""
    if preset not in STUDENT_PRESETS:
        raise ValueError(
            f"unknown student preset {preset!r}; choose from {', '.join(STUDENT_PRESETS)}"
        )
    if not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("dropout must be finite and in [0, 1)")

    from transformers import RobertaConfig, RobertaModel

    dim = STUDENT_PRESETS[preset]
    config = RobertaConfig(
        vocab_size=dim.vocab_size,
        hidden_size=dim.hidden_size,
        num_hidden_layers=dim.num_hidden_layers,
        num_attention_heads=dim.num_attention_heads,
        intermediate_size=4 * dim.hidden_size,
        max_position_embeddings=dim.max_position_embeddings,
        type_vocab_size=1,
        pad_token_id=dim.pad_token_id,
        bos_token_id=dim.bos_token_id,
        eos_token_id=dim.eos_token_id,
        hidden_dropout_prob=dropout,
        attention_probs_dropout_prob=dropout,
    )
    config.mask_token_id = dim.mask_token_id
    config.student_preset = preset
    return RobertaModel(config, add_pooling_layer=False)


def mean_pool_and_normalize(hidden_states: Any, attention_mask: Any) -> Any:
    """Mean-pool non-padding states in fp32 and L2-normalize each row."""
    import torch
    import torch.nn.functional as functional

    mask = attention_mask.to(dtype=torch.bool).unsqueeze(-1)
    pooled = hidden_states.float().masked_fill(~mask, 0.0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return functional.normalize(pooled, p=2, dim=-1)


def _source_piece_encoder(source_tokenizer: Any) -> Callable[[str], list[int]]:
    from tokenizers.pre_tokenizers import Metaspace, Sequence, WhitespaceSplit

    backend = getattr(source_tokenizer, "backend_tokenizer", None)
    if backend is not None:
        pre = backend.pre_tokenizer
        if isinstance(pre, Sequence):
            parts = list(pre)
            if (
                len(parts) == 2
                and isinstance(parts[0], WhitespaceSplit)
                and isinstance(parts[1], Metaspace)
            ):
                pre = parts[1]
        if isinstance(pre, Metaspace):
            backend = copy(backend)
            backend.pre_tokenizer = Metaspace(
                replacement=pre.replacement, prepend_scheme="never", split=pre.split
            )
            return lambda piece: backend.encode(piece, add_special_tokens=False).ids
    return lambda piece: source_tokenizer.encode(piece, add_special_tokens=False)


def init_student_from_pretrained(
    student: Any, student_tokenizer: Any, source_model: Any, source_tokenizer: Any
) -> dict[str, Any]:
    """Initialize a compact student via mean-subtoken vocab transplant and layer selection."""
    import torch

    src_cfg, dst_cfg = source_model.config, student.config
    if (
        src_cfg.model_type not in {"roberta", "xlm-roberta"}
        or src_cfg.is_decoder
        or getattr(src_cfg, "position_embedding_type", "absolute") != "absolute"
    ):
        raise ValueError("source_model must be an absolute-position RoBERTa or XLM-RoBERTa encoder")
    if (
        dst_cfg.hidden_size != src_cfg.hidden_size
        or dst_cfg.num_attention_heads != src_cfg.num_attention_heads
        or dst_cfg.intermediate_size != src_cfg.intermediate_size
    ):
        raise ValueError(
            "student and source_model must share hidden_size, heads, and intermediate_size"
        )

    src_emb_mod, dst_emb_mod = source_model.embeddings, student.embeddings
    src_pad, dst_pad = src_cfg.pad_token_id, dst_cfg.pad_token_id
    for name, pad, tok, emb in (
        ("source", src_pad, source_tokenizer, src_emb_mod),
        ("student", dst_pad, student_tokenizer, dst_emb_mod),
    ):
        if pad is None or not (
            pad
            == tok.pad_token_id
            == emb.word_embeddings.padding_idx
            == emb.position_embeddings.padding_idx
        ):
            raise ValueError(f"{name} tokenizer and model must share the embedding padding ID")

    encode_piece = _source_piece_encoder(source_tokenizer)
    dst_cfg.layer_norm_eps = src_cfg.layer_norm_eps
    for module in student.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.eps = src_cfg.layer_norm_eps

    with torch.no_grad():
        dst_emb_mod.LayerNorm.load_state_dict(src_emb_mod.LayerNorm.state_dict())
        dst_emb_mod.token_type_embeddings.weight[0].copy_(
            src_emb_mod.token_type_embeddings.weight[0]
        )

        src_pos, dst_pos = (
            src_emb_mod.position_embeddings.weight.detach(),
            dst_emb_mod.position_embeddings.weight,
        )
        dst_pos[dst_pad].copy_(src_pos[src_pad])
        usable = min(dst_pos.shape[0] - dst_pad - 1, src_pos.shape[0] - src_pad - 1)
        if usable > 0:
            dst_pos[dst_pad + 1 : dst_pad + 1 + usable].copy_(
                src_pos[src_pad + 1 : src_pad + 1 + usable]
            )

        src_emb = src_emb_mod.word_embeddings.weight.detach().float()
        dst_emb = dst_emb_mod.word_embeddings.weight
        src_mean = src_emb.mean(dim=0)
        regular_limit = min(dst_emb.shape[0], student_tokenizer.vocab_size, VOCAB_SIZE)
        dst_emb[regular_limit:].copy_(src_mean)

        unk_id = student_tokenizer.unk_token_id if student_tokenizer.unk_token_id is not None else 1
        special_ids: set[int] = set()
        for dst_id, src_id in (
            (dst_pad, src_pad),
            (unk_id, source_tokenizer.unk_token_id),
            (dst_cfg.bos_token_id, source_tokenizer.bos_token_id),
            (dst_cfg.eos_token_id, source_tokenizer.eos_token_id),
            (getattr(dst_cfg, "mask_token_id", None), source_tokenizer.mask_token_id),
        ):
            if dst_id is not None and 0 <= dst_id < dst_emb.shape[0]:
                special_ids.add(dst_id)
                dst_emb[dst_id].copy_(
                    src_emb[src_id]
                    if src_id is not None and 0 <= src_id < src_emb.shape[0]
                    else src_mean
                )

        src_unk_id = source_tokenizer.unk_token_id
        matched_tokens = total_regular = 0
        for tid in range(regular_limit):
            if tid in special_ids:
                continue
            total_regular += 1
            piece = student_tokenizer.convert_ids_to_tokens(tid)
            if byte_token := _BYTE_FALLBACK_TOKEN.fullmatch(piece):
                byte = int(byte_token[1], 16)
                if byte >= 0x80:
                    continue
                piece = chr(byte)
            src_ids = [
                i for i in encode_piece(piece) if i != src_unk_id and 0 <= i < src_emb.shape[0]
            ]
            if src_ids:
                matched_tokens += 1
                dst_emb[tid].copy_(
                    src_emb[src_ids[0]] if len(src_ids) == 1 else src_emb[src_ids].mean(dim=0)
                )
            else:
                dst_emb[tid].copy_(src_mean)

        n_src, n_dst = len(source_model.encoder.layer), len(student.encoder.layer)
        layer_indices = (
            [0] if n_dst == 1 else [round(i * (n_src - 1) / (n_dst - 1)) for i in range(n_dst)]
        )
        for dst_i, src_i in enumerate(layer_indices):
            student.encoder.layer[dst_i].load_state_dict(
                source_model.encoder.layer[src_i].state_dict()
            )

    return {
        "strategy": "mean_subtoken_vocab_transplant",
        "layer_indices": layer_indices,
        "matched_tokens": matched_tokens,
        "total_regular_tokens": total_regular,
        "layer_norm_eps": float(src_cfg.layer_norm_eps),
    }
