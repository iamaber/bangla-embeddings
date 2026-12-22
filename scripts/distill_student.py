"""Distill a frozen multilingual teacher into a compact bn-bpe-28k encoder."""

from __future__ import annotations

import argparse
import array
import hashlib
import math
import random
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

sys.path[:0] = [
    str(Path(__file__).resolve().parent.parent),
    str(Path(__file__).resolve().parent.parent / "src"),
]

from scripts.eval_retrieval import POOLING_CHOICES  # noqa: E402
from scripts.train_teacher import (  # noqa: E402
    E5_PREFIXES,
    JsonlData,
    _manifest,
    _require_torch,
    add_teacher_dtype_arg,
    add_training_args,
    build_training_manifest,
    encode_texts,
    load_hf,
    load_student_checkpoint,
    open_jsonl,
    prepare_training,
    resolve_teacher_dtype,
    run_training,
    save_checkpoint,
    validate_args,
    validate_floats,
)

PREFIX_MODES = ("e5_mixed", "passage", "none")
TEACHER_PREFIX_MODES = ("inherit", *PREFIX_MODES)
PROJECTION_FILE = "teacher_projection.safetensors"


def assign_prefixes(indexes, mode: str) -> list[str]:
    if mode == "none":
        return [""] * len(indexes)
    if mode == "passage":
        return [E5_PREFIXES[1]] * len(indexes)
    return [E5_PREFIXES[i % 2] for i in indexes]


class ConcatData:
    def __init__(self, *parts: JsonlData):
        self.parts = parts
        self.row_sources = array.array("I")
        codes_by_name: dict[str, int] = {}
        for part in parts:
            codes = [codes_by_name.setdefault(n, len(codes_by_name)) for n in part.source_names]
            self.row_sources.extend(codes[c] for c in part.row_sources)

    def __len__(self):
        return sum(len(part) for part in self.parts)

    def get(self, indexes):
        rows = []
        for idx in indexes:
            for part in self.parts:
                if idx < len(part):
                    rows.extend(part.get((idx,)))
                    break
                idx -= len(part)
        return rows


class Teacher(NamedTuple):
    model: Any
    tokenizer: Any
    pooling: str
    weight: float
    prefix_mode: str = "inherit"


def build_teachers(loaded, weights, prefix_modes=None) -> list[Teacher]:
    total = sum(weights)
    modes = ("inherit",) * len(loaded) if prefix_modes is None else prefix_modes
    return [
        Teacher(m, tok, pool, w / total, mode)
        for (m, tok, pool), w, mode in zip(loaded, weights, modes, strict=True)
    ]


class PcaProcrustesProjection(NamedTuple):
    projection: Any
    energy: float


def combine_teacher_embeddings(embeddings, weights):
    import torch

    parts = [math.sqrt(w) * e for e, w in zip(embeddings, weights, strict=True)]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def distill_text(row) -> str:
    return row["text"] if "text" in row else row["target_text"]


def encode_teachers(teachers, texts, *, device, max_length, indexes, default_prefix_mode="none"):
    embs = []
    for t in teachers:
        prefixes = assign_prefixes(
            indexes, default_prefix_mode if t.prefix_mode == "inherit" else t.prefix_mode
        )
        embs.append(
            encode_texts(
                t.model,
                t.tokenizer,
                [p + x for p, x in zip(prefixes, texts, strict=True)],
                device=device,
                max_length=max_length,
                pooling=t.pooling,
            ).float()
        )
    return combine_teacher_embeddings(embs, [t.weight for t in teachers])


def distillation_batch_loss(
    student,
    student_tok,
    teachers,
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
    import torch

    from banglatok_embed.losses import distillation_loss, relational_distillation_loss

    raw_targets = [distill_text(r) for r in rows]
    prefixes = assign_prefixes(indexes, prefix_mode)
    targets = [p + x for p, x in zip(prefixes, raw_targets, strict=True)]
    parallel = [i for i, r in enumerate(rows) if "source_text" in r]
    sources = [prefixes[i] + rows[i]["source_text"] for i in parallel]
    with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        teacher_emb = encode_teachers(
            teachers,
            raw_targets,
            device=device,
            max_length=max_length,
            indexes=indexes,
            default_prefix_mode=prefix_mode,
        )
    if parallel:
        teacher_emb = torch.cat((teacher_emb, teacher_emb[parallel]))
    target = teacher_emb
    if projection is not None:
        with torch.autocast(device_type=teacher_emb.device.type, enabled=False):
            target = torch.nn.functional.normalize(teacher_emb @ projection, dim=-1)
    pred = encode_texts(
        student, student_tok, targets + sources, device=device, max_length=max_length
    )
    loss = distillation_loss(pred, target, mse_weight=mse_weight, cos_weight=cos_weight)
    return (
        loss + sim_weight * relational_distillation_loss(pred, teacher_emb)
        if sim_weight and len(pred) > 1
        else loss
    )


def pca_procrustes_projection(teacher_emb, student_emb) -> PcaProcrustesProjection:
    import torch

    teacher_emb, student_emb = teacher_emb.double(), student_emb.double()
    width = min(teacher_emb.shape[1], student_emb.shape[1])
    basis = torch.linalg.svd(teacher_emb, full_matrices=(teacher_emb.shape[0] < width)).Vh[:width].T
    reduced = teacher_emb @ basis
    u, _, vh = torch.linalg.svd(reduced.T @ student_emb, full_matrices=False)
    energy = reduced.square().sum() / teacher_emb.square().sum()
    return PcaProcrustesProjection((basis @ u @ vh).float(), float(energy))


def fit_teacher_projection(student, student_tok, teachers, data, *, device, args):
    import torch

    count = min(args.projection_fit_rows, len(data))
    indexes = sorted(random.Random(args.seed).sample(range(len(data)), count))
    raw_texts = [distill_text(r) for r in data.get(indexes)]
    prefixes = assign_prefixes(indexes, args.prefix_mode)
    student_texts = [p + x for p, x in zip(prefixes, raw_texts, strict=True)]
    student.eval()
    s_chunks, t_chunks = [], []
    with torch.no_grad():
        for start in range(0, len(raw_texts), args.batch_size):
            end = start + args.batch_size
            s_chunks.append(
                encode_texts(
                    student,
                    student_tok,
                    student_texts[start:end],
                    device=device,
                    max_length=args.max_length,
                )
            )
            t_chunks.append(
                encode_teachers(
                    teachers,
                    raw_texts[start:end],
                    device=device,
                    max_length=args.max_length,
                    indexes=indexes[start:end],
                    default_prefix_mode=args.prefix_mode,
                )
            )
    student_emb, teacher_emb = torch.cat(s_chunks).float().cpu(), torch.cat(t_chunks).float().cpu()
    projection, energy = pca_procrustes_projection(teacher_emb, student_emb)
    start_cos = torch.nn.functional.cosine_similarity(teacher_emb @ projection, student_emb)
    return projection, {
        "fit_rows": count,
        "retained_energy": round(energy, 6),
        "start_cosine": round(float(start_cos.mean()), 6),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add_training_args(parser, lr=3e-4)
    add_teacher_dtype_arg(parser)
    add("--distill-data", type=Path, required=True)
    add("--parallel-data", type=Path)
    add("--teacher", action="append", required=True)
    add("--teacher-revision", action="append")
    add("--teacher-pooling", action="append", choices=POOLING_CHOICES)
    add("--teacher-weight", action="append", type=float)
    add("--teacher-prefix-mode", action="append", choices=TEACHER_PREFIX_MODES)
    add("--refit-projection", action="store_true")
    add("--init-from")
    add("--init-from-revision")
    add("--resume-from", type=Path, default=None)
    add("--preset", choices=("tiny", "small", "compact", "base"), default="compact")
    add("--projection-fit-rows", type=int, default=4096)
    add("--mse-weight", type=float, default=1.0)
    add("--cos-weight", type=float, default=0.5)
    add("--sim-weight", type=float, default=1.0)
    add("--prefix-mode", choices=PREFIX_MODES, default="e5_mixed")
    add("--balance-sources", action="store_true")
    args = parser.parse_args(argv)
    validate_args(parser, args)
    if args.init_from and args.resume_from is not None:
        parser.error("--init-from and --resume-from are mutually exclusive")
    if args.projection_fit_rows <= 0:
        parser.error("--projection-fit-rows must be positive")
    validate_floats(parser, args, nonnegative=("mse_weight", "cos_weight", "sim_weight"))

    count = len(args.teacher)
    for name, default in (
        ("teacher_revision", None),
        ("teacher_pooling", "mean"),
        ("teacher_prefix_mode", "inherit"),
        ("teacher_weight", 1.0),
    ):
        values = getattr(args, name)
        if values is None:
            setattr(args, name, [default] * count)
        elif len(values) != count:
            parser.error(f"--{name.replace('_', '-')} must be given once per --teacher")
    if any(not math.isfinite(w) or w <= 0 for w in args.teacher_weight):
        parser.error("teacher weights must be finite and positive")

    torch = _require_torch()
    from transformers import AutoTokenizer

    from banglatok_embed.student import (
        STUDENT_PRESETS,
        build_student_encoder,
        export_student_hf_tokenizer,
        init_student_from_pretrained,
    )

    runtime = prepare_training(args.device, args.precision, args.seed)
    device = runtime[0]
    parent = (
        load_student_checkpoint(args.resume_from, parser, expected_preset=args.preset)
        if args.resume_from is not None
        else None
    )
    teacher_dtype = resolve_teacher_dtype(args.teacher_dtype, device)
    teacher_infos, loaded = [], []
    for model_id, rev, pool in zip(
        args.teacher, args.teacher_revision, args.teacher_pooling, strict=True
    ):
        m, tok, info = load_hf(model_id, rev, device=device, dtype=teacher_dtype)
        m.requires_grad_(False).eval()
        loaded.append((m, tok, pool))
        teacher_infos.append(info)
    teachers = build_teachers(loaded, args.teacher_weight, args.teacher_prefix_mode)
    args.teacher_weight = [t.weight for t in teachers]
    width, student_width = (
        sum(t.model.config.hidden_size for t in teachers),
        STUDENT_PRESETS[args.preset].hidden_size,
    )

    with ExitStack() as stack:
        mono = stack.enter_context(open_jsonl(args.distill_data, schema="text"))
        parallel = (
            stack.enter_context(open_jsonl(args.parallel_data, schema="parallel"))
            if args.parallel_data is not None
            else None
        )
        data = mono if parallel is None else ConcatData(mono, parallel)
        data_manifest = _manifest(args)
        init_manifest = fresh_tok_dir = None
        if parent is not None:
            student, student_tok, tokenizer_manifest = (
                parent.model,
                parent.tokenizer,
                parent.tokenizer_manifest,
            )
        else:
            fresh_tok_dir = Path(stack.enter_context(TemporaryDirectory(prefix="bn-tok-")))
            tokenizer_manifest = export_student_hf_tokenizer(fresh_tok_dir, add_mask_token=True)
            student_tok = AutoTokenizer.from_pretrained(fresh_tok_dir)
            student = build_student_encoder(args.preset)
            if args.init_from:
                init_m, init_t, init_info = load_hf(
                    args.init_from, args.init_from_revision, device="cpu"
                )
                init_manifest = init_info | init_student_from_pretrained(
                    student, student_tok, init_m, init_t
                )
                del init_m, init_t

        projection = projection_info = None
        if len(teachers) > 1 or width != student_width:
            from safetensors.torch import load_file

            parent_proj = (
                None
                if parent is None or args.refit_projection
                else parent.directory / PROJECTION_FILE
            )
            if parent_proj is not None and parent_proj.is_file():
                projection = load_file(parent_proj)["projection"]
                if tuple(projection.shape) != (width, student_width):
                    parser.error(
                        f"{PROJECTION_FILE} has shape {tuple(projection.shape)}, "
                        f"expected {(width, student_width)}"
                    )
                projection_info = {
                    "init": "parent",
                    "sha256": hashlib.sha256(parent_proj.read_bytes()).hexdigest(),
                }
            else:
                student.to(device=device, dtype=torch.float32)
                projection, projection_info = fit_teacher_projection(
                    student, student_tok, teachers, data, device=device, args=args
                )
                projection_info["init"] = "pca_procrustes"
            projection_info |= {"teacher_dim": width, "student_dim": student_width}
            projection = projection.to(device)

        steps, final = run_training(
            student,
            data,
            args,
            runtime,
            lambda rows, idx: distillation_batch_loss(
                student,
                student_tok,
                teachers,
                rows,
                idx,
                device=device,
                max_length=args.max_length,
                projection=projection,
                prefix_mode=args.prefix_mode,
                mse_weight=args.mse_weight,
                cos_weight=args.cos_weight,
                sim_weight=args.sim_weight,
            ),
            balance_sources=args.balance_sources,
        )
        student_manifest: dict[str, object] = {"preset": args.preset}
        if init_manifest is not None:
            student_manifest["init_from"] = init_manifest
        if parent is not None:
            student_manifest["resume_from"] = parent.provenance
        manifest = build_training_manifest(
            "distill",
            inputs={
                "distill_data": mono.provenance,
                "parallel_data": None if parallel is None else parallel.provenance,
                "teachers": teacher_infos,
                "data_manifest": data_manifest,
            },
            models={
                "student": student_manifest,
                "teachers": [
                    info
                    | {
                        "pooling": t.pooling,
                        "weight": t.weight,
                        "prefix_mode": t.prefix_mode,
                        "dtype": args.teacher_dtype,
                    }
                    for info, t in zip(teacher_infos, teachers, strict=True)
                ],
            },
            args=args,
            runtime=runtime,
            steps=steps,
            final_loss=final,
            student_tokenizer=tokenizer_manifest,
            teacher_projection=projection_info,
        )
        if projection is not None:
            from safetensors.torch import save_file

            args.output_dir.mkdir(parents=True, exist_ok=True)
            save_file(
                {"projection": projection.detach().cpu().contiguous()},
                args.output_dir / PROJECTION_FILE,
            )
        save_checkpoint(
            student, args.output_dir, manifest, student_parent=parent, tokenizer_dir=fresh_tok_dir
        )


if __name__ == "__main__":
    main()
