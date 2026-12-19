"""Distill a frozen multilingual teacher into a compact bn-bpe-28k encoder.

Monolingual text rows and optional parallel rows (Bengali ``target_text``) are mixed
each epoch. The student matches projected teacher target embeddings for each target
and source, plus the relational geometry of the original teacher embeddings.

For Colab, use ``uv sync --extra eval --extra dev``, local audited JSONLs, and ignored
or external checkpoint storage. For limited VRAM, use batch size 2 and accumulation 8.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import math
import random
import sys
from pathlib import Path
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
from scripts.eval_retrieval import POOLING_CHOICES  # noqa: E402
from scripts.train_teacher import (  # noqa: E402
    E5_PREFIXES,
    JsonlData,
    _manifest,
    add_teacher_dtype_arg,
    add_training_args,
    encode_texts,
    hyperparameters,
    load_hf,
    load_student_checkpoint,
    open_jsonl,
    prepare_training,
    resolve_teacher_dtype,
    run_training,
    save_checkpoint,
    validate_args,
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
        name_to_code: dict[str, int] = {}
        for part in parts:
            codes = [name_to_code.setdefault(name, len(name_to_code)) for name in part.source_names]
            self.row_sources.extend(codes[code] for code in part.row_sources)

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
        Teacher(model, tokenizer, pooling, weight / total, prefix_mode)
        for (model, tokenizer, pooling), weight, prefix_mode in zip(
            loaded, weights, modes, strict=True
        )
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
    embeddings = []
    for t in teachers:
        mode = default_prefix_mode if t.prefix_mode == "inherit" else t.prefix_mode
        prefixes = assign_prefixes(indexes, mode)
        encoded_texts = [p + text for p, text in zip(prefixes, texts, strict=True)]
        embeddings.append(
            encode_texts(
                t.model,
                t.tokenizer,
                encoded_texts,
                device=device,
                max_length=max_length,
                pooling=t.pooling,
            ).float()
        )
    return combine_teacher_embeddings(embeddings, [t.weight for t in teachers])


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
    targets = [p + text for p, text in zip(prefixes, raw_targets, strict=True)]
    parallel = [i for i, r in enumerate(rows) if "source_text" in r]
    sources = [prefixes[i] + rows[i]["source_text"] for i in parallel]
    with torch.no_grad():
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
    if sim_weight and len(pred) > 1:
        loss = loss + sim_weight * relational_distillation_loss(pred, teacher_emb)
    return loss


def pca_procrustes_projection(teacher_emb, student_emb) -> PcaProcrustesProjection:
    import torch

    teacher_emb, student_emb = teacher_emb.double(), student_emb.double()
    width = min(teacher_emb.shape[1], student_emb.shape[1])
    basis = torch.linalg.svd(teacher_emb, full_matrices=True).Vh[:width].T
    reduced = teacher_emb @ basis
    u, _, vh = torch.linalg.svd(reduced.T @ student_emb, full_matrices=False)
    energy = reduced.square().sum() / teacher_emb.square().sum()
    return PcaProcrustesProjection((basis @ u @ vh).float(), float(energy))


def fit_teacher_projection(student, student_tok, teachers, data, *, device, args):
    import torch

    count = min(args.projection_fit_rows, len(data))
    indexes = sorted(random.Random(args.seed).sample(range(len(data)), count))
    rows = data.get(indexes)
    raw_texts = [distill_text(r) for r in rows]
    prefixes = assign_prefixes(indexes, args.prefix_mode)
    student_texts = [p + text for p, text in zip(prefixes, raw_texts, strict=True)]
    student.eval()
    pairs = []
    with torch.no_grad():
        for start in range(0, len(raw_texts), args.batch_size):
            end = start + args.batch_size
            pairs.append(
                (
                    encode_texts(
                        student,
                        student_tok,
                        student_texts[start:end],
                        device=device,
                        max_length=args.max_length,
                    ),
                    encode_teachers(
                        teachers,
                        raw_texts[start:end],
                        device=device,
                        max_length=args.max_length,
                        indexes=indexes[start:end],
                        default_prefix_mode=args.prefix_mode,
                    ),
                )
            )
    student_emb = torch.cat([s for s, _ in pairs]).float().cpu()
    teacher_emb = torch.cat([t for _, t in pairs]).float().cpu()
    projection, energy = pca_procrustes_projection(teacher_emb, student_emb)
    start_cos = torch.nn.functional.cosine_similarity(teacher_emb @ projection, student_emb)
    return projection, {
        "fit_rows": count,
        "retained_energy": round(energy, 6),
        "start_cosine": round(float(start_cos.mean()), 6),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser, lr=3e-4)
    parser.add_argument("--distill-data", type=Path, required=True)
    parser.add_argument(
        "--parallel-data",
        type=Path,
        help="optional JSONL of {id, source_text, target_text, source}; target is Bengali",
    )
    parser.add_argument(
        "--teacher",
        action="append",
        required=True,
        help="teacher HF model ID or directory; repeat for a weighted ensemble",
    )
    parser.add_argument("--teacher-revision", action="append", help="one per --teacher when given")
    add_teacher_dtype_arg(parser)
    parser.add_argument(
        "--teacher-pooling",
        action="append",
        choices=POOLING_CHOICES,
        help="one per --teacher (default mean): mean for E5, or cls for BAAI/bge-m3",
    )
    parser.add_argument(
        "--teacher-weight",
        action="append",
        type=float,
        help="one per --teacher (default equal): share of the target cosine, normalized to 1",
    )
    parser.add_argument(
        "--teacher-prefix-mode",
        action="append",
        choices=TEACHER_PREFIX_MODES,
        help="one per --teacher (default inherit): inherit --prefix-mode or override (e.g. none)",
    )
    parser.add_argument(
        "--refit-projection",
        action="store_true",
        help="ignore parent teacher_projection.safetensors when resuming with a new teacher set",
    )
    parser.add_argument(
        "--init-from",
        help="optional pretrained HF model ID or directory for vocab transplant and layer init",
    )
    parser.add_argument("--init-from-revision")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="optional existing student checkpoint directory to resume distillation from",
    )
    parser.add_argument("--preset", choices=("tiny", "small", "compact", "base"), default="compact")
    parser.add_argument(
        "--projection-fit-rows",
        type=int,
        default=4096,
        help="seeded training rows used to fit the teacher projection when widths differ",
    )
    parser.add_argument("--mse-weight", type=float, default=1.0)
    parser.add_argument("--cos-weight", type=float, default=0.5)
    parser.add_argument(
        "--sim-weight",
        type=float,
        default=1.0,
        help="relational loss weight between student and teacher embeddings",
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
    count = len(args.teacher)
    for name, default in (
        ("teacher_revision", None),
        ("teacher_pooling", "mean"),
        ("teacher_prefix_mode", "inherit"),
    ):
        values = getattr(args, name)
        if values is None:
            setattr(args, name, [default] * count)
        elif len(values) != count:
            parser.error(f"--{name.replace('_', '-')} must be given once per --teacher")
    if args.teacher_weight is None:
        args.teacher_weight = [1.0] * count
    elif len(args.teacher_weight) != count:
        parser.error("--teacher-weight must be given once per --teacher")
    if any(not math.isfinite(w) or w <= 0 for w in args.teacher_weight):
        parser.error("teacher weights must be finite and positive")
    try:
        import torch
        from transformers import AutoTokenizer

        from banglatok_embed.student import (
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
    parent = None
    if args.resume_from is not None:
        parent = load_student_checkpoint(args.resume_from, parser, expected_preset=args.preset)
    teacher_dtype = resolve_teacher_dtype(args.teacher_dtype, device)
    teacher_infos = []
    loaded = []
    for model_id, revision, pooling in zip(
        args.teacher, args.teacher_revision, args.teacher_pooling, strict=True
    ):
        model, tokenizer, info = load_hf(model_id, revision, device=device, dtype=teacher_dtype)
        model.requires_grad_(False)
        model.eval()
        loaded.append((model, tokenizer, pooling))
        teacher_infos.append(info)
    teachers = build_teachers(loaded, args.teacher_weight, args.teacher_prefix_mode)
    args.teacher_weight = [t.weight for t in teachers]
    width = sum(t.model.config.hidden_size for t in teachers)
    student_width = STUDENT_PRESETS[args.preset].hidden_size
    projection = None
    projection_info = None
    mono = open_jsonl(args.distill_data, schema="text")
    parallel = (
        None if args.parallel_data is None else open_jsonl(args.parallel_data, schema="parallel")
    )
    data = mono if parallel is None else ConcatData(mono, parallel)
    data_manifest = _manifest(args)
    init_manifest = None
    if parent is not None:
        student = parent.model
        student_tok = parent.tokenizer
        tokenizer_manifest = parent.tokenizer_manifest
    else:
        tokenizer_manifest = export_student_hf_tokenizer(args.output_dir, add_mask_token=True)
        student_tok = AutoTokenizer.from_pretrained(args.output_dir)
        student = build_student_encoder(args.preset)
        if args.init_from:
            init_model, init_tok, init_info = load_hf(
                args.init_from, args.init_from_revision, device="cpu"
            )
            transplant_info = init_student_from_pretrained(
                student, student_tok, init_model, init_tok
            )
            del init_model, init_tok
            init_manifest = init_info | transplant_info
    if len(teachers) > 1 or width != student_width:
        from safetensors.torch import load_file

        parent_projection = (
            None if parent is None or args.refit_projection else parent.directory / PROJECTION_FILE
        )
        if parent_projection is not None and parent_projection.is_file():
            projection = load_file(parent_projection)["projection"]
            if tuple(projection.shape) != (width, student_width):
                parser.error(
                    f"{PROJECTION_FILE} has shape {tuple(projection.shape)}, "
                    f"expected {(width, student_width)}"
                )
            projection_info: dict[str, Any] = {
                "init": "parent",
                "sha256": hashlib.sha256(parent_projection.read_bytes()).hexdigest(),
            }
        else:
            student.to(device=device, dtype=torch.float32)
            projection, projection_info = fit_teacher_projection(
                student, student_tok, teachers, data, device=device, args=args
            )
            projection_info["init"] = "pca_procrustes"
        projection_info |= {"teacher_dim": width, "student_dim": student_width}
        projection = projection.to(device)

    def loss_fn(rows, indexes):
        return distillation_batch_loss(
            student,
            student_tok,
            teachers,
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
    if parent is not None:
        student_manifest["resume_from"] = parent.provenance
    manifest = {
        "stage": "distill",
        "inputs": {
            "distill_data": mono.provenance,
            "parallel_data": None if parallel is None else parallel.provenance,
            "teachers": teacher_infos,
            "data_manifest": data_manifest,
        },
        "models": {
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
        "teacher_projection": projection_info,
    }
    if projection is not None:
        from safetensors.torch import save_file

        args.output_dir.mkdir(parents=True, exist_ok=True)
        save_file(
            {"projection": projection.detach().cpu().contiguous()},
            args.output_dir / PROJECTION_FILE,
        )
    save_checkpoint(student, args.output_dir, manifest, student_parent=parent)
    mono.handle.close()
    if parallel is not None:
        parallel.handle.close()


if __name__ == "__main__":
    main()
