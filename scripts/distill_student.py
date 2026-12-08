"""Distill a frozen multilingual teacher into a compact bn-bpe-28k encoder.

Monolingual text rows and optional parallel rows (Bengali ``target_text``) are mixed
each epoch. The student matches projected teacher target embeddings for each target
and source, plus the relational geometry of the original teacher embeddings.

For Colab use ``uv sync --extra eval --extra dev``, local audited JSONLs, and
ignored/external checkpoint storage; limited VRAM: batch size 2, accumulation 8.
"""

from __future__ import annotations

import argparse
import hashlib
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
    encode_texts,
    hyperparameters,
    load_hf,
    open_jsonl,
    prepare_training,
    run_training,
    save_checkpoint,
    validate_args,
)

PREFIX_MODES = ("e5_mixed", "passage", "none")


def assign_prefixes(indexes, mode: str) -> list[str]:
    """Return one prefix per row; ``e5_mixed`` alternates query/passage by global row index."""
    if mode == "none":
        return [""] * len(indexes)
    if mode == "passage":
        return [E5_PREFIXES[1]] * len(indexes)
    return [E5_PREFIXES[i % 2] for i in indexes]


class ConcatData:
    """Indexed view over monolingual rows followed by parallel rows."""

    def __init__(self, *parts):
        self.parts = parts
        self.row_sources: list[int] = []
        offset = 0
        for part in parts:
            part_sources = getattr(part, "row_sources", None)
            if part_sources:
                self.row_sources.extend(offset + code for code in part_sources)
                offset += max(part_sources) + 1
            else:
                self.row_sources.extend([offset] * len(part))
                offset += 1

    def __len__(self):
        return sum(len(part) for part in self.parts)

    def get(self, indexes):
        rows = []
        for index in indexes:
            for part in self.parts:
                if index < len(part):
                    rows.extend(part.get((index,)))
                    break
                index -= len(part)
        return rows


def distillation_batch_loss(
    student,
    student_tok,
    teacher,
    teacher_tok,
    rows,
    indexes,
    *,
    device,
    max_length,
    projection,
    prefix_mode,
    mse_weight,
    cos_weight,
    sim_weight,
):
    """Align student targets and parallel sources with the teacher's target embeddings.

    Each row's prefix (from its global index) is shared by the teacher target and the
    student target and source. Only targets (``text`` or ``target_text``) reach the
    teacher. Direct terms compare with projected teacher targets; ``sim_weight`` scales a
    relational term on the original, unprojected teacher embeddings.
    """
    import torch

    from src.bangla_embeddings.losses import distillation_loss, relational_distillation_loss

    prefixes = assign_prefixes(indexes, prefix_mode)
    targets = [
        p + (r["text"] if "text" in r else r["target_text"])
        for p, r in zip(prefixes, rows, strict=True)
    ]
    parallel = [i for i, r in enumerate(rows) if "source_text" in r]
    sources = [prefixes[i] + rows[i]["source_text"] for i in parallel]
    with torch.no_grad():
        teacher_emb = encode_texts(
            teacher, teacher_tok, targets, device=device, max_length=max_length
        ).float()
    if parallel:
        teacher_emb = torch.cat((teacher_emb, teacher_emb[parallel]))
    projected = teacher_emb
    if projection is not None:
        with torch.autocast(device_type=teacher_emb.device.type, enabled=False):
            projected = torch.nn.functional.normalize(
                torch.nn.functional.linear(teacher_emb, projection.float()), dim=-1
            )
    pred = encode_texts(
        student, student_tok, targets + sources, device=device, max_length=max_length
    )
    loss = distillation_loss(pred, projected, mse_weight=mse_weight, cos_weight=cos_weight)
    if sim_weight and len(pred) > 1:
        loss = loss + sim_weight * relational_distillation_loss(pred, teacher_emb)
    return loss


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser, lr=3e-4)
    parser.add_argument("--distill-data", type=Path, required=True)
    parser.add_argument(
        "--parallel-data",
        type=Path,
        help="optional JSONL of {id, source_text, target_text, source}; target is Bengali",
    )
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--teacher-revision")
    parser.add_argument(
        "--init-from",
        help="optional pretrained HF model ID or directory for vocab transplant + layer init",
    )
    parser.add_argument("--init-from-revision")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="optional existing student checkpoint directory to resume distillation from",
    )
    parser.add_argument("--preset", choices=("tiny", "small", "compact"), default="compact")
    parser.add_argument("--teacher-dim-proj", action="store_true")
    parser.add_argument("--mse-weight", type=float, default=1.0)
    parser.add_argument("--cos-weight", type=float, default=0.5)
    parser.add_argument(
        "--sim-weight",
        type=float,
        default=1.0,
        help="relational loss weight on the original (unprojected) teacher geometry",
    )
    parser.add_argument(
        "--prefix-mode",
        choices=PREFIX_MODES,
        default="e5_mixed",
        help="prefix shared by teacher and student: e5_mixed alternates query/passage by row",
    )
    parser.add_argument(
        "--balance-sources",
        action="store_true",
        help="sample sources uniformly (seeded) while keeping the epoch row count",
    )
    args = parser.parse_args(argv)
    validate_args(parser, args)
    if args.init_from and args.resume_from is not None:
        parser.error("--init-from and --resume-from are mutually exclusive")
    if any(
        not math.isfinite(x) or x < 0 for x in (args.mse_weight, args.cos_weight, args.sim_weight)
    ):
        parser.error("loss weights must be finite and nonnegative")
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        from src.bangla_embeddings.student import (
            STUDENT_PRESETS,
            build_student_encoder,
            export_student_hf_tokenizer,
            init_student_from_pretrained,
        )
    except ImportError as exc:
        raise SystemExit(
            "Install training dependencies with `uv sync --extra eval --extra dev`."
        ) from exc
    runtime = prepare_training(args.device, args.precision, args.seed)
    device = runtime[0]
    teacher, teacher_tok, teacher_info = load_hf(args.teacher, args.teacher_revision, device=device)
    width = teacher.config.hidden_size
    student_width = STUDENT_PRESETS[args.preset].hidden_size
    projection = None
    projection_info = None
    weight = None
    if width != student_width and not args.teacher_dim_proj:
        parser.error(
            f"teacher dimension {width} differs from student dimension "
            f"{student_width}; pass --teacher-dim-proj"
        )
    if width != student_width:
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        hi = max(width, student_width)
        lo = min(width, student_width)
        q, _ = torch.linalg.qr(
            torch.randn((hi, lo), generator=gen, dtype=torch.float32), mode="reduced"
        )
        weight = q if student_width > width else q.T
        projection = weight.to(device)
    mono = open_jsonl(args.distill_data, schema="text")
    parallel = (
        None if args.parallel_data is None else open_jsonl(args.parallel_data, schema="parallel")
    )
    data = mono if parallel is None else ConcatData(mono, parallel)
    data_manifest = _manifest(args)
    if weight is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        proj_path = args.output_dir / "teacher_projection.pt"
        torch.save(weight, proj_path)
        projection_info = {
            "type": "frozen_orthogonal",
            "teacher_dim": width,
            "student_dim": student_width,
            "seed": args.seed,
            "file": proj_path.name,
            "sha256": hashlib.sha256(proj_path.read_bytes()).hexdigest(),
        }
    tokenizer_manifest = export_student_hf_tokenizer(args.output_dir, add_mask_token=True)
    student_tok = AutoTokenizer.from_pretrained(args.output_dir)
    if args.resume_from is not None:
        resume_dir = args.resume_from.expanduser().resolve()
        student = AutoModel.from_pretrained(resume_dir, add_pooling_layer=False)
        if getattr(student.config, "student_preset", None) != args.preset:
            parser.error(
                f"resume checkpoint preset {getattr(student.config, 'student_preset', None)!r} "
                f"does not match --preset {args.preset!r}"
            )
        student = student.to(device=device, dtype=torch.float32)
        init_manifest = None
        resume_manifest = str(resume_dir)
    else:
        student = build_student_encoder(args.preset).to(device=device, dtype=torch.float32)
        init_manifest = None
        resume_manifest = None
        if args.init_from:
            init_model, init_tok, init_info = load_hf(
                args.init_from, args.init_from_revision, device="cpu"
            )
            transplant_info = init_student_from_pretrained(
                student, student_tok, init_model, init_tok
            )
            del init_model, init_tok
            student = student.to(device=device, dtype=torch.float32)
            init_manifest = init_info | transplant_info
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    def loss_fn(rows, indexes):
        return distillation_batch_loss(
            student,
            student_tok,
            teacher,
            teacher_tok,
            rows,
            indexes,
            device=device,
            max_length=args.max_length,
            projection=projection,
            prefix_mode=args.prefix_mode,
            mse_weight=args.mse_weight,
            cos_weight=args.cos_weight,
            sim_weight=args.sim_weight,
        )

    steps, final = run_training(
        student, data, args, runtime, loss_fn, balance_sources=args.balance_sources
    )
    import transformers

    student_manifest: dict[str, object] = {"preset": args.preset}
    if init_manifest is not None:
        student_manifest["init_from"] = init_manifest
    if resume_manifest is not None:
        student_manifest["resume_from"] = resume_manifest
    manifest = {
        "stage": "distill",
        "inputs": {
            "distill_data": mono.provenance,
            "parallel_data": None if parallel is None else parallel.provenance,
            "teacher": teacher_info,
            "data_manifest": data_manifest,
        },
        "models": {"student": student_manifest, "teacher": teacher_info},
        "hyperparameters": hyperparameters(args),
        "runtime": {
            "device": str(device),
            "precision": runtime[1],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "optimizer_steps": steps,
        "final_loss": final,
        "student_tokenizer": tokenizer_manifest,
        "teacher_dim_projection": projection_info,
    }
    save_checkpoint(student, student_tok, args.output_dir, manifest, save_tokenizer=False)
    mono.handle.close()
    if parallel is not None:
        parallel.handle.close()


if __name__ == "__main__":
    main()
