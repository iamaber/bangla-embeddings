"""Contrastively fine-tune a validated distilled bn-bpe-28k student.

For Colab use ``uv sync --extra eval --extra dev``, audited local JSONL files,
and ignored/external checkpoint storage; limited VRAM: batch size 2, accumulation 8.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.train_teacher import (  # noqa: E402
    E5_PREFIXES,
    _manifest,
    add_training_args,
    contrastive_batch_loss,
    hyperparameters,
    load_hf,
    load_student_checkpoint,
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
        help="anchor JSONL kept close to initial student embeddings under --prefix-mode",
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
        import transformers
    except ImportError as exc:
        raise SystemExit(
            "Install training dependencies with `uv sync --extra eval --extra dev`."
        ) from exc
    parent = load_student_checkpoint(args.student, parser)
    model, tokenizer = parent.model, parent.tokenizer
    runtime = prepare_training(args.device, args.precision, args.seed)
    model.to(device=runtime[0], dtype=torch.float32)
    prefixes = E5_PREFIXES if args.prefix_mode == "e5" else ("", "")
    data = open_jsonl(args.train_data, schema="contrastive")
    anchors = None
    retention = None
    if args.english_anchor is not None and args.english_retention_weight:
        anchors = open_jsonl(args.english_anchor, schema="anchor")
        retention = make_anchor_retention(
            model, tokenizer, anchors, args, runtime, prefixes=prefixes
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
    provenance = parent.provenance
    training = {
        "stage": "student_contrastive",
        "inputs": {
            "train_data": data.provenance,
            "english_anchor": None if anchors is None else anchors.provenance,
            "student": provenance,
            "data_manifest": data_manifest,
        },
        "models": {
            "student": {"checkpoint": provenance, "preset": parent.preset},
            "teacher": teacher_info,
        },
        "hyperparameters": hyperparameters(args),
        "runtime": {
            "device": str(runtime[0]),
            "precision": runtime[1],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "optimizer_steps": steps,
        "final_loss": final,
        "student_tokenizer": parent.tokenizer_manifest,
    }
    save_checkpoint(model, args.output_dir, training, student_parent=parent)
    data.handle.close()
    if anchors is not None:
        anchors.handle.close()


if __name__ == "__main__":
    main()
