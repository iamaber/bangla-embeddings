"""Contrastively fine-tune a validated distilled bn-bpe-28k student.

For Colab use ``uv sync --extra eval --extra dev``, audited local JSONL files,
and ignored/external checkpoint storage; limited VRAM: batch size 2, accumulation 8.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.common import sha256_file  # noqa: E402
from scripts.train_teacher import (  # noqa: E402
    E5_PREFIXES,
    _manifest,
    add_training_args,
    contrastive_batch_loss,
    hyperparameters,
    load_hf,
    make_anchor_retention,
    open_jsonl,
    prepare_training,
    run_training,
    save_checkpoint,
    validate_args,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser, lr=2e-5)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--max-negatives", type=int, default=2)
    parser.add_argument(
        "--balance-sources",
        action="store_true",
        help="sample sources uniformly (seeded) while keeping the epoch row count",
    )
    parser.add_argument(
        "--english-anchor",
        type=Path,
        help="text JSONL kept close to the initial student's own (unprefixed) embeddings",
    )
    parser.add_argument("--english-retention-weight", type=float, default=0.15)
    parser.add_argument(
        "--teacher",
        help="frozen E5-style teacher for margin MSE; it encodes with 'query: '/'passage: '",
    )
    parser.add_argument("--teacher-revision")
    parser.add_argument(
        "--margin-mse-weight",
        type=float,
        default=0.0,
        help="weight of teacher cosine-margin MSE on mined negatives; positive needs --teacher",
    )
    parser.add_argument(
        "--prefix-mode",
        choices=("none", "e5"),
        default="none",
        help="query/passage prefixes used by the student encoder (e5 uses 'query: '/'passage: ')",
    )
    args = parser.parse_args(argv)
    validate_args(parser, args)
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be positive and finite")
    if args.max_negatives < 0:
        parser.error("--max-negatives must be nonnegative")
    for name in ("english_retention_weight", "margin_mse_weight"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.margin_mse_weight and not args.teacher:
        parser.error("positive --margin-mse-weight requires --teacher")
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        from scripts.verify_tokenizer import EXPECTED_SHA256, MODEL_NAME, VOCAB_SIZE
        from src.bangla_embeddings.student import STUDENT_PRESETS
    except ImportError as exc:
        raise SystemExit(
            "Install training dependencies with `uv sync --extra eval --extra dev`."
        ) from exc
    directory = args.student.expanduser().resolve()
    required = ("tokenizer.json", "tokenizer_config.json", "tokenizer_manifest.json")
    for name in required:
        if not (directory / name).is_file():
            parser.error(f"missing {name}")
    try:
        manifest = json.loads((directory / "tokenizer_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"tokenizer_manifest.json: cannot read valid JSON ({exc})")
    if not isinstance(manifest, dict):
        parser.error("tokenizer_manifest.json: expected a JSON object")
    if (
        manifest.get("model") != MODEL_NAME
        or manifest.get("base_vocab_size") != VOCAB_SIZE
        or manifest.get("vocab_size") != 27_776
        or manifest.get("mask_token_id") != 27_760
    ):
        parser.error("tokenizer_manifest.json: incompatible pinned tokenizer metadata")
    if manifest.get("source_sha256") != EXPECTED_SHA256:
        parser.error("tokenizer_manifest.json: source digests do not match pinned artifacts")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if sha256_file(directory / name) != manifest.get("export_sha256", {}).get(name):
            parser.error(f"{name}: SHA-256 mismatch")
    model = AutoModel.from_pretrained(directory, add_pooling_layer=False)
    cfg = model.config
    preset = getattr(cfg, "student_preset", None)
    if preset not in STUDENT_PRESETS:
        parser.error("student config has missing or unknown student_preset")
    expect = STUDENT_PRESETS[preset]
    actual = (
        cfg.model_type,
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.vocab_size,
        cfg.pad_token_id,
        cfg.bos_token_id,
        cfg.eos_token_id,
        cfg.mask_token_id,
    )
    wanted = (
        "roberta",
        expect.hidden_size,
        expect.num_hidden_layers,
        expect.num_attention_heads,
        expect.vocab_size,
        expect.pad_token_id,
        expect.bos_token_id,
        expect.eos_token_id,
        expect.mask_token_id,
    )
    if actual != wanted:
        parser.error(f"student config is inconsistent with preset {preset}")
    tokenizer = AutoTokenizer.from_pretrained(directory)
    tokenizer_manifest = manifest
    runtime = prepare_training(args.device, args.precision, args.seed)
    model.to(device=runtime[0], dtype=torch.float32)
    prefixes = E5_PREFIXES if args.prefix_mode == "e5" else ("", "")
    anchor_prefix = E5_PREFIXES[1] if args.prefix_mode == "e5" else ""
    data = open_jsonl(args.train_data, schema="contrastive")
    anchors = None
    retention = None
    if args.english_anchor is not None and args.english_retention_weight:
        anchors = open_jsonl(args.english_anchor, schema="anchor")
        retention = make_anchor_retention(
            model, tokenizer, anchors, args, runtime, prefix=anchor_prefix
        )
    teacher = None
    teacher_info = None
    if args.margin_mse_weight:
        teacher_model, teacher_tok, teacher_info = load_hf(
            args.teacher, args.teacher_revision, device=runtime[0]
        )
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        teacher_model.eval()
        teacher = (teacher_model, teacher_tok)
    data_manifest = _manifest(args)

    def loss_fn(rows, indexes):
        loss = contrastive_batch_loss(
            model,
            tokenizer,
            rows,
            device=runtime[0],
            max_length=args.max_length,
            temperature=args.temperature,
            max_negatives=args.max_negatives,
            prefixes=prefixes,
            teacher=teacher,
            margin_mse_weight=args.margin_mse_weight,
        )
        if retention is None:
            return loss
        return loss + args.english_retention_weight * retention(len(rows))

    steps, final = run_training(
        model, data, args, runtime, loss_fn, balance_sources=args.balance_sources
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import transformers

    provenance = {
        "path": str(directory),
        "files": {name: sha256_file(directory / name) for name in required},
    }
    training = {
        "stage": "student_contrastive",
        "inputs": {
            "train_data": data.provenance,
            "english_anchor": None if anchors is None else anchors.provenance,
            "student": provenance,
            "data_manifest": data_manifest,
        },
        "models": {
            "student": {"checkpoint": provenance, "preset": preset},
            "teacher": teacher_info,
        },
        "hyperparameters": hyperparameters(args) | {"student": str(args.student)},
        "runtime": {
            "device": str(runtime[0]),
            "precision": runtime[1],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "optimizer_steps": steps,
        "final_loss": final,
        "student_tokenizer": tokenizer_manifest,
    }
    save_checkpoint(model, tokenizer, args.output_dir, training, save_tokenizer=False)
    for name in required:
        shutil.copyfile(directory / name, args.output_dir / name)
    # Manifest is written last after exact tokenizer files are preserved.
    from scripts.common import write_manifest

    write_manifest(args.output_dir / "training_manifest.json", training)
    data.handle.close()
    if anchors is not None:
        anchors.handle.close()


if __name__ == "__main__":
    main()
