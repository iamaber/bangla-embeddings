"""Contrastively fine-tune a validated distilled bn-bpe-28k student.

For Colab, use ``uv sync --extra eval --extra dev``, audited local JSONL files, and
ignored or external checkpoint storage. For limited VRAM, use batch size 2 and accumulation 8.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.eval_retrieval import POOLING_CHOICES  # noqa: E402
from scripts.train_teacher import (  # noqa: E402
    E5_PREFIXES,
    _manifest,
    add_teacher_dtype_arg,
    add_training_args,
    contrastive_batch_loss,
    hyperparameters,
    load_hf,
    load_student_checkpoint,
    make_anchor_retention,
    open_jsonl,
    prepare_training,
    resolve_teacher_dtype,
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
        help="frozen teacher for margin MSE on mined negatives",
    )
    parser.add_argument("--teacher-revision")
    add_teacher_dtype_arg(parser)
    parser.add_argument(
        "--teacher-pooling",
        choices=POOLING_CHOICES,
        default="mean",
        help="teacher pooling mode: mean for E5, or cls for BAAI/bge-m3",
    )
    parser.add_argument(
        "--teacher-prefix-mode",
        choices=("e5", "none"),
        default="e5",
        help="query/passage prefixes used by the teacher: e5, or none for BGE-M3",
    )
    parser.add_argument(
        "--teacher-skip-banglish",
        action="store_true",
        help="apply teacher margin MSE only to non-Banglish rows, where teachers are strong",
    )
    parser.add_argument(
        "--margin-mse-weight",
        type=float,
        default=0.0,
        help="weight of teacher margin MSE on mined negatives; positive needs --teacher, or "
        "--teacher-scores stored",
    )
    parser.add_argument(
        "--teacher-scores",
        choices=("live", "stored"),
        default="live",
        help="live: encode with --teacher; stored: use each row's teacher_pos_score and "
        "teacher_neg_scores (scripts/score_reranker.py), loading no teacher; rows without "
        "scores use InfoNCE only",
    )
    parser.add_argument(
        "--teacher-score-scale",
        type=float,
        default=0.05,
        help="stored mode: multiplier mapping stored teacher margins (reranker logits) to "
        "student cosine margins; 0.05 matches the default InfoNCE temperature, so stored "
        "logits act as the student's temperature-scaled logits",
    )
    parser.add_argument(
        "--listwise-kd-weight",
        type=float,
        default=0.0,
        help="stored mode: weight of KL(softmax(teacher/--kd-temperature) || "
        "softmax(student cos/--temperature)) over each scored row's positive and negatives",
    )
    parser.add_argument("--kd-temperature", type=float, default=1.0)
    parser.add_argument(
        "--info-nce-weight",
        type=float,
        default=1.0,
        help="stored mode: InfoNCE weight on teacher-scored rows; unscored rows keep 1.0",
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
    for name in (
        "english_retention_weight",
        "margin_mse_weight",
        "listwise_kd_weight",
        "info_nce_weight",
    ):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    stored_scores = args.teacher_scores == "stored"
    if stored_scores and args.teacher:
        parser.error("--teacher-scores stored loads no teacher; drop --teacher")
    if stored_scores and (args.teacher_revision is not None or args.teacher_dtype != "fp32"):
        parser.error(
            "--teacher-scores stored loads no teacher; drop --teacher-revision and --teacher-dtype"
        )
    if stored_scores and not (args.margin_mse_weight > 0 or args.listwise_kd_weight > 0):
        parser.error(
            "--teacher-scores stored requires positive --margin-mse-weight or --listwise-kd-weight"
        )
    if (args.margin_mse_weight > 0 or args.listwise_kd_weight > 0) and args.max_negatives <= 0:
        parser.error(
            "positive --margin-mse-weight or --listwise-kd-weight requires --max-negatives > 0"
        )
    if not math.isfinite(args.teacher_score_scale) or args.teacher_score_scale <= 0:
        parser.error("--teacher-score-scale must be positive and finite")
    if not math.isfinite(args.kd_temperature) or args.kd_temperature <= 0:
        parser.error("--kd-temperature must be positive and finite")
    if args.margin_mse_weight and not (args.teacher or stored_scores):
        parser.error("positive --margin-mse-weight requires --teacher or --teacher-scores stored")
    if (args.listwise_kd_weight or args.info_nce_weight != 1.0) and not stored_scores:
        parser.error("--listwise-kd-weight and --info-nce-weight need --teacher-scores stored")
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
    teacher_prefixes = E5_PREFIXES if args.teacher_prefix_mode == "e5" else ("", "")
    if stored_scores:
        teacher_info = {
            "scores": "stored",
            "margin_mse_weight": args.margin_mse_weight,
            "score_scale": args.teacher_score_scale,
            "listwise_kd_weight": args.listwise_kd_weight,
            "kd_temperature": args.kd_temperature,
            "info_nce_weight": args.info_nce_weight,
            "skip_banglish": args.teacher_skip_banglish,
        }
    elif args.margin_mse_weight:
        teacher_dtype = resolve_teacher_dtype(args.teacher_dtype, runtime[0])
        teacher_model, teacher_tok, teacher_info = load_hf(
            args.teacher, args.teacher_revision, device=runtime[0], dtype=teacher_dtype
        )
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        teacher_model.eval()
        teacher = (teacher_model, teacher_tok)
        teacher_info = teacher_info | {
            "pooling": args.teacher_pooling,
            "prefix_mode": args.teacher_prefix_mode,
            "skip_banglish": args.teacher_skip_banglish,
            "dtype": args.teacher_dtype,
        }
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
            teacher_pooling=args.teacher_pooling,
            teacher_prefixes=teacher_prefixes,
            teacher_skip_banglish=args.teacher_skip_banglish,
            margin_mse_weight=args.margin_mse_weight,
            teacher_score_scale=args.teacher_score_scale if stored_scores else None,
            listwise_kd_weight=args.listwise_kd_weight,
            kd_temperature=args.kd_temperature,
            info_nce_weight=args.info_nce_weight,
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
