"""Contrastively fine-tune a validated distilled bn-bpe-28k student."""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_retrieval import POOLING_CHOICES  # noqa: E402
from scripts.train_teacher import (  # noqa: E402
    E5_PREFIXES,
    _manifest,
    _require_torch,
    add_teacher_dtype_arg,
    add_training_args,
    build_training_manifest,
    contrastive_batch_loss,
    load_hf,
    load_student_checkpoint,
    make_anchor_retention,
    open_jsonl,
    prepare_training,
    resolve_teacher_dtype,
    run_training,
    save_checkpoint,
    validate_args,
    validate_floats,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser, lr=2e-5)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--english-anchor", type=Path)
    parser.add_argument("--english-retention-weight", type=float, default=0.15)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--max-negatives", type=int, default=2)
    parser.add_argument("--balance-sources", action="store_true")
    parser.add_argument("--teacher")
    parser.add_argument("--teacher-revision")
    add_teacher_dtype_arg(parser)
    parser.add_argument("--teacher-pooling", choices=POOLING_CHOICES, default="mean")
    parser.add_argument("--teacher-prefix-mode", choices=("e5", "none"), default="e5")
    parser.add_argument("--teacher-skip-banglish", action="store_true")
    parser.add_argument("--margin-mse-weight", type=float, default=0.0)
    parser.add_argument("--teacher-scores", choices=("live", "stored"), default="live")
    parser.add_argument("--teacher-score-scale", type=float, default=0.05)
    parser.add_argument("--listwise-kd-weight", type=float, default=0.0)
    parser.add_argument("--kd-temperature", type=float, default=1.0)
    parser.add_argument("--info-nce-weight", type=float, default=1.0)
    parser.add_argument("--prefix-mode", choices=("none", "e5"), default="none")
    args = parser.parse_args(argv)

    validate_args(parser, args)
    validate_floats(
        parser,
        args,
        positive=("temperature", "teacher_score_scale", "kd_temperature"),
        nonnegative=(
            "english_retention_weight",
            "margin_mse_weight",
            "listwise_kd_weight",
            "info_nce_weight",
        ),
    )
    if args.max_negatives < 0:
        parser.error("--max-negatives must be nonnegative")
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
    if args.margin_mse_weight and not (args.teacher or stored_scores):
        parser.error("positive --margin-mse-weight requires --teacher or --teacher-scores stored")
    if (args.listwise_kd_weight or args.info_nce_weight != 1.0) and not stored_scores:
        parser.error("--listwise-kd-weight and --info-nce-weight need --teacher-scores stored")

    prefixes = E5_PREFIXES if args.prefix_mode == "e5" else ("", "")
    teacher_prefixes = E5_PREFIXES if args.teacher_prefix_mode == "e5" else ("", "")

    with ExitStack() as stack:
        data = stack.enter_context(open_jsonl(args.train_data, schema="contrastive"))
        teacher = teacher_info = None
        if stored_scores:
            scored_count = (
                data.scored_non_banglish_rows if args.teacher_skip_banglish else data.scored_rows
            )
            if scored_count == 0:
                raise ValueError(
                    "--teacher-scores stored found 0 eligible scored rows with negatives "
                    f"in {args.train_data}"
                )
            print(
                f"stored teacher scores: {scored_count}/{len(data)} eligible rows "
                f"({100.0 * scored_count / len(data):.1f}%)",
                flush=True,
            )
            teacher_info = {
                "scores": "stored",
                "margin_mse_weight": args.margin_mse_weight,
                "score_scale": args.teacher_score_scale,
                "listwise_kd_weight": args.listwise_kd_weight,
                "kd_temperature": args.kd_temperature,
                "info_nce_weight": args.info_nce_weight,
                "skip_banglish": args.teacher_skip_banglish,
            }
        torch = _require_torch()
        parent = load_student_checkpoint(args.student, parser)
        model, tokenizer = parent.model, parent.tokenizer
        runtime = prepare_training(args.device, args.precision, args.seed)
        model.to(device=runtime[0], dtype=torch.float32)
        anchors = (
            stack.enter_context(open_jsonl(args.english_anchor, schema="anchor"))
            if args.english_anchor is not None and args.english_retention_weight
            else None
        )
        retention = (
            make_anchor_retention(model, tokenizer, anchors, args, runtime, prefixes=prefixes)
            if anchors is not None
            else None
        )
        if not stored_scores and args.margin_mse_weight:
            t_dtype = resolve_teacher_dtype(args.teacher_dtype, runtime[0])
            t_model, t_tok, t_info = load_hf(
                args.teacher, args.teacher_revision, device=runtime[0], dtype=t_dtype
            )
            t_model.requires_grad_(False).eval()
            teacher = (t_model, t_tok)
            teacher_info = t_info | {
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
            return (
                loss
                if retention is None
                else loss + args.english_retention_weight * retention(len(rows))
            )

        steps, final = run_training(
            model, data, args, runtime, loss_fn, balance_sources=args.balance_sources
        )
        manifest = build_training_manifest(
            "student_contrastive",
            inputs={
                "train_data": data.provenance,
                "english_anchor": None if anchors is None else anchors.provenance,
                "student": parent.provenance,
                "data_manifest": data_manifest,
            },
            models={
                "student": {"checkpoint": parent.provenance, "preset": parent.preset},
                "teacher": teacher_info,
            },
            args=args,
            runtime=runtime,
            steps=steps,
            final_loss=final,
            student_tokenizer=parent.tokenizer_manifest,
        )
        save_checkpoint(model, args.output_dir, manifest, student_parent=parent)


if __name__ == "__main__":
    main()
