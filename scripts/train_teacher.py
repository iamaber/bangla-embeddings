"""Fine-tune multilingual E5 while retaining English retrieval behavior.

For Colab, install with ``uv sync --extra eval --extra dev``; stage audited
JSONL files on local storage for fast seeks and write checkpoints to ignored or
external storage. For limited VRAM, try ``--batch-size 2 --grad-accum-steps 8``.
Inputs must be leakage-cleared per docs/DATASETS.md §4; these scripts do not audit.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts.common import sha256_file, write_manifest  # noqa: E402

E5_PREFIXES = ("query: ", "passage: ")
PARALLEL_KEYS = frozenset(("id", "source_text", "target_text", "source"))
STUDENT_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer_manifest.json")


def add_training_args(
    parser: argparse.ArgumentParser, *, batch_size: int = 8, lr: float = 2e-5
) -> None:
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=lr)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument(
        "--max-steps", type=int, help="cap total optimizer updates (scheduler length included)"
    )
    parser.add_argument("--log-every", type=int, default=100, help="optimizer steps per log line")
    parser.add_argument(
        "--wandb-project", help="log loss/lr to this W&B project (off when omitted)"
    )
    parser.add_argument("--wandb-group", help="W&B group (experiment id)")
    parser.add_argument("--wandb-name", help="W&B run name")


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for name in ("epochs", "batch_size", "grad_accum_steps", "log_every"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if not 3 <= args.max_length <= 512:
        parser.error("--max-length must be in [3, 512]")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive and finite")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be nonnegative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"output directory is not empty: {args.output_dir}")


def prepare_training(device_arg: str, precision_arg: str, seed: int):
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "Install training dependencies with `uv sync --extra eval --extra dev`."
        ) from exc
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device_arg == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    if device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    elif device_arg == "mps":
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    precision = "fp32"
    if precision_arg == "bf16":
        if device.type == "cuda":
            if (
                torch.cuda.get_device_capability(device)[0] < 8
                or not torch.cuda.is_bf16_supported()
            ):
                raise ValueError("bf16 requires a supported CUDA GPU")
        elif device.type != "mps":
            raise ValueError("bf16 requires a supported CUDA GPU or MPS device")
        precision = "bf16"
    elif precision_arg == "fp16":
        if device.type != "cuda":
            raise ValueError("fp16 requires a CUDA GPU")
        precision = "fp16"
    elif precision_arg == "auto":
        if device.type == "cuda":
            if torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
                precision = "bf16"
            else:
                precision = "fp16"
        elif device.type == "mps":
            precision = "bf16"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    def autocast():
        if precision == "bf16":
            return torch.autocast(device.type, dtype=torch.bfloat16)
        if precision == "fp16":
            return torch.autocast(device.type, dtype=torch.float16)
        return nullcontext()

    return device, precision, autocast


class JsonlData:
    def __init__(self, path: Path, schema: str):
        self.path = path.expanduser().resolve()
        self.handle = self.path.open("rb")
        self.offsets = array.array("Q")
        self.digest = hashlib.sha256()
        self.sources: Counter[str] = Counter()
        self.row_sources = array.array("I")
        source_codes: dict[str, int] = {}
        self.langs: Counter[str] = Counter()
        self.schema = schema
        line_no = 0
        try:
            while True:
                offset = self.handle.tell()
                raw = self.handle.readline()
                if not raw:
                    break
                line_no += 1
                self.digest.update(raw)
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"{self.path}:{line_no}: invalid JSON/UTF-8: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"{self.path}:{line_no}: record must be an object")
                ident = obj.get("id")
                if not (
                    (isinstance(ident, str) and ident.strip())
                    or (isinstance(ident, int) and not isinstance(ident, bool))
                ):
                    raise ValueError(
                        f"{self.path}:{line_no}: id must be a nonempty string or integer"
                    )
                src = obj.get("source")
                if not isinstance(src, str) or not src.strip():
                    if schema == "anchor":
                        src = "anchor"
                    else:
                        raise ValueError(f"{self.path}:{line_no}: source must be a nonblank string")
                if schema == "anchor" and "role" in obj and obj["role"] not in ("query", "passage"):
                    raise ValueError(f"{self.path}:{line_no}: role must be query or passage")
                if schema == "parallel" and set(obj) != PARALLEL_KEYS:
                    raise ValueError(
                        f"{self.path}:{line_no}: parallel records must have exactly "
                        "id, source_text, target_text, source"
                    )
                keys = {
                    "text": ("text",),
                    "anchor": ("text",),
                    "contrastive": ("query", "positive", "lang"),
                    "parallel": ("source_text", "target_text"),
                }[schema]
                for key in keys:
                    if not isinstance(obj.get(key), str) or not obj[key].strip():
                        raise ValueError(f"{self.path}:{line_no}: {key} must be a nonblank string")
                if schema == "contrastive":
                    negatives = obj.get("negatives")
                    if not isinstance(negatives, list) or any(
                        not isinstance(x, str) or not x.strip() for x in negatives
                    ):
                        raise ValueError(
                            f"{self.path}:{line_no}: negatives must be a list of nonblank strings"
                        )
                    pos_score = obj.get("teacher_pos_score")
                    neg_scores = obj.get("teacher_neg_scores")
                    if pos_score is not None and (
                        not isinstance(pos_score, (int, float))
                        or isinstance(pos_score, bool)
                        or not math.isfinite(pos_score)
                    ):
                        raise ValueError(
                            f"{self.path}:{line_no}: teacher_pos_score must be a finite number"
                        )
                    if neg_scores is not None and (
                        not isinstance(neg_scores, list)
                        or len(neg_scores) != len(negatives)
                        or any(
                            not isinstance(x, (int, float))
                            or isinstance(x, bool)
                            or not math.isfinite(x)
                            for x in neg_scores
                        )
                    ):
                        raise ValueError(
                            f"{self.path}:{line_no}: teacher_neg_scores must be a list of "
                            "finite numbers matching negatives"
                        )
                    if pos_score is not None and neg_scores is None:
                        raise ValueError(
                            f"{self.path}:{line_no}: teacher_pos_score requires "
                            "teacher_neg_scores matching negatives"
                        )
                self.offsets.append(offset)
                self.sources[src] += 1
                self.row_sources.append(source_codes.setdefault(src, len(source_codes)))
                if isinstance(obj.get("lang"), str):
                    self.langs[obj["lang"]] += 1
        except BaseException:
            self.handle.close()
            raise
        if not self.offsets:
            self.handle.close()
            raise ValueError(f"{self.path}: no data records")
        self.source_names = tuple(source_codes)
        self.provenance = {
            "path": str(self.path),
            "sha256": self.digest.hexdigest(),
            "records": len(self.offsets),
            "source_counts": dict(self.sources),
        }
        if self.langs:
            self.provenance["lang_counts"] = dict(self.langs)

    def __len__(self):
        return len(self.offsets)

    def get(self, indexes):
        result = []
        for i in indexes:
            self.handle.seek(self.offsets[i])
            result.append(json.loads(self.handle.readline().decode("utf-8")))
        return result

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.close()


def open_jsonl(path: Path, *, schema: str) -> JsonlData:
    if schema not in ("text", "anchor", "contrastive", "parallel"):
        raise ValueError(f"unknown JSONL schema: {schema}")
    return JsonlData(path, schema)


def _manifest(args):
    if args.data_manifest is None:
        return None
    raw = args.data_manifest.read_bytes()
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("data manifest must be a JSON object")
    return {"manifest": obj, "sha256": hashlib.sha256(raw).hexdigest()}


def hyperparameters(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }


def checkpoint_file_hashes(directory: Path) -> dict[str, str]:
    files = sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and (
            p.name in {"config.json", "training_manifest.json"}
            or p.name.startswith(("tokenizer", "special_tokens_map", "vocab", "merges"))
            or p.name in {"model.safetensors", "pytorch_model.bin"}
            or (
                (p.name.startswith("model-") and p.name.endswith(".safetensors"))
                or p.name == "model.safetensors.index.json"
            )
            or (
                (p.name.startswith("pytorch_model-") and p.name.endswith(".bin"))
                or p.name == "pytorch_model.bin.index.json"
            )
        )
    )
    return {p.name: sha256_file(p) for p in files}


def verify_pinned_student_tokenizer(
    directory: Path, parser: argparse.ArgumentParser
) -> tuple[dict[str, Any], dict[str, str]]:
    from scripts.verify_tokenizer import (
        EXPECTED_SHA256,
        LEGACY_SOURCE_SHA256,
        MODEL_NAME,
        VOCAB_SIZE,
    )

    for name in STUDENT_TOKENIZER_FILES:
        if not (directory / name).is_file():
            parser.error(f"missing {name}")
    try:
        raw = (directory / "tokenizer_manifest.json").read_bytes()
        manifest = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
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
    if manifest.get("source_sha256") not in (EXPECTED_SHA256, LEGACY_SOURCE_SHA256):
        parser.error("tokenizer_manifest.json: source digests do not match pinned artifacts")
    expected_hashes = manifest.get("export_sha256")
    if not isinstance(expected_hashes, dict):
        parser.error("tokenizer_manifest.json: expected export_sha256 digests")
    files = {"tokenizer_manifest.json": hashlib.sha256(raw).hexdigest()}
    for name in STUDENT_TOKENIZER_FILES[:2]:
        files[name] = sha256_file(directory / name)
        if files[name] != expected_hashes.get(name):
            parser.error(f"{name}: SHA-256 mismatch")
    return manifest, files


@dataclass(frozen=True)
class StudentCheckpoint:
    directory: Path
    model: Any
    tokenizer: Any
    preset: str
    tokenizer_manifest: dict[str, Any]
    files: dict[str, str]

    @property
    def provenance(self) -> dict[str, Any]:
        return {"path": str(self.directory), "files": self.files}


def _student_weight_files(
    directory: Path, parser: argparse.ArgumentParser
) -> tuple[bool, list[str]]:
    for name, use_safetensors in (("model.safetensors", True), ("pytorch_model.bin", False)):
        if (directory / name).is_file():
            return use_safetensors, [name]
        index = f"{name}.index.json"
        if (directory / index).is_file():
            try:
                weight_map = json.loads((directory / index).read_bytes())["weight_map"]
            except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
                parser.error(f"{index}: invalid weight index ({exc})")
            if (
                not isinstance(weight_map, dict)
                or not weight_map
                or not all(
                    isinstance(shard, str)
                    and Path(shard).name == shard
                    and (directory / shard).is_file()
                    for shard in weight_map.values()
                )
            ):
                parser.error(f"{index}: invalid or missing weight shards")
            return use_safetensors, [index, *sorted(set(weight_map.values()))]
    parser.error(f"no student checkpoint weights in {directory}")


def _load_verified_tokenizer(directory: Path):
    from transformers import AutoTokenizer

    with TemporaryDirectory() as tokenizer_dir:
        for name in STUDENT_TOKENIZER_FILES[:2]:
            (Path(tokenizer_dir) / name).symlink_to(directory / name)
        return AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)


def load_student_checkpoint(
    directory: Path, parser: argparse.ArgumentParser, *, expected_preset: str | None = None
) -> StudentCheckpoint:
    from transformers import AutoConfig, AutoModel

    from banglatok_embed.student import STUDENT_PRESETS

    directory = directory.expanduser().resolve()
    manifest, files = verify_pinned_student_tokenizer(directory, parser)
    if (directory / "adapter_config.json").exists():
        parser.error("expected full student checkpoint weights, not an adapter")
    if not (directory / "config.json").is_file():
        parser.error("missing student config.json")
    cfg = AutoConfig.from_pretrained(directory, local_files_only=True)
    preset = getattr(cfg, "student_preset", None)
    if not isinstance(preset, str) or preset not in STUDENT_PRESETS:
        parser.error("student config has missing or unknown student_preset")
    if expected_preset is not None and preset != expected_preset:
        parser.error(
            f"resume checkpoint preset {preset!r} does not match --preset {expected_preset!r}"
        )
    expect = STUDENT_PRESETS[preset]
    fields = (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "max_position_embeddings",
        "vocab_size",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        "mask_token_id",
    )
    if (
        cfg.model_type != "roberta"
        or any(getattr(cfg, field, None) != getattr(expect, field) for field in fields)
        or cfg.intermediate_size != 4 * expect.hidden_size
        or cfg.type_vocab_size != 1
    ):
        parser.error(f"student config is inconsistent with preset {preset}")

    tokenizer = _load_verified_tokenizer(directory)
    if len(tokenizer) != expect.mask_token_id + 1 or any(
        getattr(tokenizer, field) != getattr(expect, field) for field in fields[-4:]
    ):
        parser.error("loaded tokenizer does not match student vocabulary size or special token IDs")

    use_safetensors, weight_files = _student_weight_files(directory, parser)
    files.update({name: sha256_file(directory / name) for name in ("config.json", *weight_files)})
    if (directory / "training_manifest.json").is_file():
        files["training_manifest.json"] = sha256_file(directory / "training_manifest.json")
    model, loading = AutoModel.from_pretrained(
        directory,
        config=cfg,
        add_pooling_layer=False,
        local_files_only=True,
        use_safetensors=use_safetensors,
        output_loading_info=True,
    )
    if loading["missing_keys"]:
        parser.error(f"student checkpoint is missing weights: {sorted(loading['missing_keys'])}")
    return StudentCheckpoint(directory, model, tokenizer, preset, manifest, files)


TEACHER_DTYPES = ("fp32", "bf16")


def add_teacher_dtype_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--teacher-dtype",
        choices=TEACHER_DTYPES,
        default="fp32",
        help="frozen teacher weight dtype; bf16 requires CUDA",
    )


def resolve_teacher_dtype(name: str, device):
    import torch

    if name == "bf16":
        if device.type != "cuda":
            raise ValueError("--teacher-dtype bf16 requires a CUDA GPU")
        major, _ = torch.cuda.get_device_capability(device)
        if major < 8 or not torch.cuda.is_bf16_supported():
            raise ValueError("--teacher-dtype bf16 requires a bf16-capable CUDA GPU (SM >= 8.0)")
        return torch.bfloat16
    return torch.float32


def load_hf(model_id: str, revision: str | None = None, *, device="cpu", dtype=None):
    try:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Install training dependencies with `uv sync --extra eval --extra dev`."
        ) from exc
    path = Path(model_id).expanduser()
    resolved_revision = revision
    local = path.is_dir()
    if local:
        model_id = str(path.resolve())
        provenance = {"path": model_id, "files": checkpoint_file_hashes(Path(model_id))}
    elif path.is_absolute() or model_id.startswith(("./", "../")):
        raise FileNotFoundError(f"local model does not exist: {path}")
    else:
        config_path = Path(hf_hub_download(model_id, "config.json", revision=revision))
        resolved_revision = config_path.parent.name
        provenance = {"model_id": model_id, "revision": resolved_revision}
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=resolved_revision if not local else None
    )
    model = AutoModel.from_pretrained(
        model_id, revision=resolved_revision if not local else None, add_pooling_layer=False
    )
    model.to(device=device, dtype=torch.float32 if dtype is None else dtype)
    return model, tokenizer, provenance


def pool_and_normalize(hidden_states, attention_mask, pooling: str = "mean"):
    import torch.nn.functional as functional

    from banglatok_embed.student import mean_pool_and_normalize

    if pooling == "cls":
        return functional.normalize(hidden_states[:, 0].float(), p=2, dim=-1)
    if pooling != "mean":
        raise ValueError(f"unknown pooling: {pooling}")
    return mean_pool_and_normalize(hidden_states, attention_mask)


def encode_texts(model, tokenizer, texts, *, device, max_length, pooling="mean"):
    length = min(max_length, tokenizer.model_max_length)
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=length,
        return_attention_mask=True,
        return_token_type_ids=False,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    return pool_and_normalize(model(**inputs).last_hidden_state, inputs["attention_mask"], pooling)


def start_wandb(args: argparse.Namespace):
    if args.wandb_project is None:
        return None
    import wandb

    manifest = _manifest(args)
    config = hyperparameters(args) | {
        "data_manifest_sha256": None if manifest is None else manifest["sha256"]
    }
    return wandb.init(
        project=args.wandb_project,
        group=args.wandb_group,
        name=args.wandb_name,
        job_type="train",
        config=config,
    )


def mine_negatives(rows, max_negatives):
    positives = {r["positive"] for r in rows}
    index: dict[str, int] = {}
    negatives: list[str] = []
    edges: list[tuple[int, int]] = []
    if max_negatives == 0:
        return negatives, edges
    for row_index, row in enumerate(rows):
        accepted = 0
        own: set[int] = set()
        for text in row.get("negatives", []):
            if text in positives:
                continue
            if text not in index:
                index[text] = len(negatives)
                negatives.append(text)
                accepted += 1
            if index[text] not in own:
                own.add(index[text])
                edges.append((row_index, index[text]))
            if accepted >= max_negatives:
                break
    return negatives, edges


def contrastive_batch_loss(
    model,
    tokenizer,
    rows,
    *,
    device,
    max_length,
    temperature,
    max_negatives,
    prefixes=("", ""),
    teacher=None,
    teacher_pooling="mean",
    teacher_prefixes=E5_PREFIXES,
    teacher_skip_banglish=False,
    margin_mse_weight=0.0,
    teacher_score_scale=None,
    listwise_kd_weight=0.0,
    kd_temperature=1.0,
    info_nce_weight=1.0,
):
    import torch

    from banglatok_embed.losses import info_nce_loss, listwise_kd_loss, margin_mse_loss

    negatives, edges = mine_negatives(rows, max_negatives)
    queries = [r["query"] for r in rows]
    positives = [r["positive"] for r in rows]
    passages = positives + negatives

    def encode(enc_model, enc_tokenizer, query_prefix, passage_prefix, *, pooling="mean"):
        q = encode_texts(
            enc_model,
            enc_tokenizer,
            [query_prefix + text for text in queries],
            device=device,
            max_length=max_length,
            pooling=pooling,
        )
        p = encode_texts(
            enc_model,
            enc_tokenizer,
            [passage_prefix + t for t in passages],
            device=device,
            max_length=max_length,
            pooling=pooling,
        )
        return q, p

    q, p = encode(model, tokenizer, *prefixes)
    mask = None
    if len(set(positives)) < len(rows) or len(set(queries)) < len(rows):
        known_positives: dict[str, set[str]] = defaultdict(set)
        for query, positive in zip(queries, positives, strict=True):
            known_positives[query].add(positive)
        mask = torch.tensor(
            [[positive in known_positives[query] for positive in positives] for query in queries],
            dtype=torch.bool,
            device=q.device,
        )
    margin_edges = (
        [(r, n) for r, n in edges if rows[r].get("lang") != "banglish"]
        if teacher_skip_banglish
        else edges
    )
    stored = {}
    if teacher_score_scale is not None:
        stored = {
            r: (
                rows[r]["teacher_pos_score"],
                dict(zip(rows[r]["negatives"], rows[r]["teacher_neg_scores"], strict=True)),
            )
            for r in {r for r, _ in margin_edges}
            if rows[r].get("teacher_pos_score") is not None
        }
        margin_edges = [(r, n) for r, n in margin_edges if r in stored]
    info_nce = info_nce_loss(
        q,
        p[: len(rows)],
        p[len(rows) :] if negatives else None,
        temperature=temperature,
        false_negative_mask=mask,
        reduction="none" if stored and info_nce_weight != 1.0 else "mean",
    )
    if info_nce.ndim:
        row_weight = torch.tensor(
            [info_nce_weight if r in stored else 1.0 for r in range(len(rows))],
            device=q.device,
        )
        info_nce = (info_nce * row_weight).mean()
    loss = info_nce

    def cosines(query, passage, edges):
        row_ix = torch.tensor([r for r, _ in edges], device=q.device)
        neg_ix = torch.tensor([len(rows) + n for _, n in edges], device=q.device)
        query = query.float()[row_ix]
        passage = passage.float()
        return (query * passage[row_ix]).sum(-1), (query * passage[neg_ix]).sum(-1)

    if teacher_score_scale is None:
        if teacher is None or not margin_edges:
            return loss
        with torch.no_grad():
            teacher_q, teacher_p = encode(
                teacher[0], teacher[1], *teacher_prefixes, pooling=teacher_pooling
            )
        teacher_pos, teacher_neg = cosines(teacher_q, teacher_p, margin_edges)
        student_pos, student_neg = cosines(q, p, margin_edges)
        return loss + margin_mse_weight * margin_mse_loss(
            student_pos, student_neg, teacher_pos, teacher_neg
        )
    if not margin_edges:
        return loss
    if margin_mse_weight:
        teacher_pos = torch.tensor(
            [
                teacher_score_scale * (stored[r][0] - stored[r][1][negatives[n]])
                for r, n in margin_edges
            ],
            device=q.device,
        )
        student_pos, student_neg = cosines(q, p, margin_edges)
        loss = loss + margin_mse_weight * margin_mse_loss(
            student_pos, student_neg, teacher_pos, torch.zeros_like(teacher_pos)
        )
    if listwise_kd_weight:
        lists: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for r, n in margin_edges:
            lists[r].append((len(rows) + n, stored[r][1][negatives[n]]))
        width = 1 + max(map(len, lists.values()))
        index = torch.zeros((len(lists), width), dtype=torch.long)
        valid = torch.zeros((len(lists), width), dtype=torch.bool)
        teacher_logits = torch.zeros((len(lists), width))
        for i, (r, candidates) in enumerate(lists.items()):
            index[i, : 1 + len(candidates)] = torch.tensor([r, *(c for c, _ in candidates)])
            valid[i, : 1 + len(candidates)] = True
            teacher_logits[i, : 1 + len(candidates)] = torch.tensor(
                [stored[r][0], *(s for _, s in candidates)]
            )
        row_ix = torch.tensor(list(lists), device=q.device)
        index, valid = index.to(q.device), valid.to(q.device)
        student_logits = (q.float()[row_ix].unsqueeze(1) * p.float()[index]).sum(-1)
        loss = loss + listwise_kd_weight * listwise_kd_loss(
            student_logits / temperature, teacher_logits.to(q.device) / kd_temperature, valid
        )
    return loss


def balanced_source_order(row_sources, rng: random.Random, size: int) -> array.array:
    pools: dict[int, array.array] = defaultdict(lambda: array.array("Q"))
    for index, source in enumerate(row_sources):
        pools[source].append(index)
    names = sorted(pools)
    for pool in pools.values():
        rng.shuffle(pool)
    cursors = dict.fromkeys(names, 0)
    order = array.array("Q")
    while len(order) < size:
        rng.shuffle(names)
        for name in names[: size - len(order)]:
            pool = pools[name]
            if cursors[name] == len(pool):
                rng.shuffle(pool)
                cursors[name] = 0
            order.append(pool[cursors[name]])
            cursors[name] += 1
    return order


def make_anchor_retention(model, tokenizer, anchors, args, runtime, *, prefixes):
    import torch

    from banglatok_embed.losses import english_retention_loss

    device, _, autocast = runtime

    def row_prefix(row):
        default_role = "query" if row.get("source") == "wands_train" else "passage"
        return prefixes[0] if row.get("role", default_role) == "query" else prefixes[1]

    def encode(ids):
        texts = [row_prefix(r) + r["text"] for r in anchors.get(ids)]
        return encode_texts(model, tokenizer, texts, device=device, max_length=args.max_length)

    cached = torch.empty((len(anchors), model.config.hidden_size), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(anchors), args.batch_size):
            ids = range(start, min(start + args.batch_size, len(anchors)))
            with autocast():
                cached[start : start + len(ids)].copy_(encode(ids).cpu())
    cursor = 0

    def retention(batch_rows: int):
        nonlocal cursor
        n = min(batch_rows, len(anchors))
        ids = [(cursor + i) % len(anchors) for i in range(n)]
        cursor = (cursor + n) % len(anchors)
        return english_retention_loss(encode(ids), cached[ids].to(device))

    return retention


def run_training(model, data, args, runtime, loss_fn, *, balance_sources=False):
    import torch
    from transformers import get_cosine_schedule_with_warmup

    device, precision, autocast = runtime
    batches = math.ceil(len(data) / args.batch_size)
    updates_per_epoch = math.ceil(batches / args.grad_accum_steps)
    total_updates = args.epochs * updates_per_epoch
    if args.max_steps is not None:
        total_updates = min(total_updates, args.max_steps)
    if args.warmup_steps >= total_updates:
        raise ValueError("--warmup-steps must be less than total optimizer updates")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False, fused=False
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, total_updates)
    scaler = (
        torch.amp.GradScaler("cuda") if (device.type == "cuda" and precision == "fp16") else None
    )
    step_applied = False
    # With unfused AdamW, GradScaler only calls optimizer.step() on a finite update.
    if scaler is not None:

        def on_optimizer_step(_optimizer, _args, _kwargs):
            nonlocal step_applied
            step_applied = True

        optimizer.register_step_post_hook(on_optimizer_step)
    rng = random.Random(args.seed)
    run = start_wandb(args)
    steps = 0
    final_loss = None
    log_total = 0.0
    log_rows = 0
    model.to(device=device, dtype=torch.float32)
    window_size = args.batch_size * args.grad_accum_steps
    for epoch in range(args.epochs):
        model.train()
        if balance_sources:
            order = balanced_source_order(data.row_sources, rng, len(data))
        else:
            order = array.array("Q", range(len(data)))
            rng.shuffle(order)
        epoch_total = 0.0
        epoch_rows = 0
        for start in range(0, len(order), window_size):
            end = min(len(order), start + window_size)
            window_rows = end - start
            window_total = 0.0
            optimizer.zero_grad(set_to_none=True)
            for off in range(start, end, args.batch_size):
                indexes = order[off : min(end, off + args.batch_size)]
                rows = data.get(indexes)
                with autocast():
                    loss = loss_fn(rows, indexes)
                scaled = loss * (len(rows) / window_rows)
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                window_total += float(loss.detach()) * len(rows)
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                step_applied = False
                scaler.step(optimizer)
                scaler.update()
                if not step_applied:
                    continue
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            scheduler.step()
            epoch_total += window_total
            epoch_rows += window_rows
            log_total += window_total
            log_rows += window_rows
            steps += 1
            if steps % args.log_every == 0:
                loss_value = log_total / log_rows
                lr_value = scheduler.get_last_lr()[0]
                print(f"step {steps}/{total_updates}: loss={loss_value:.6f} lr={lr_value:.3e}")
                if run is not None:
                    run.log(
                        {"train/loss": loss_value, "train/lr": lr_value, "train/epoch": epoch + 1},
                        step=steps,
                    )
                log_total = 0.0
                log_rows = 0
            if steps == total_updates:
                break
        if epoch_rows:
            final_loss = epoch_total / epoch_rows
            print(
                f"epoch {epoch + 1}/{args.epochs}: loss={final_loss:.6f} "
                f"device={device} precision={precision}"
            )
            if run is not None:
                run.log({"train/epoch_loss": final_loss, "train/epoch": epoch + 1}, step=steps)
        if steps == total_updates:
            break
    optimizer.zero_grad(set_to_none=True)
    if final_loss is None:
        raise ValueError("training completed without a successful optimizer update")
    if run is not None:
        run.summary.update({"optimizer_steps": steps, "final_loss": final_loss})
        run.finish()
    return steps, final_loss


def save_checkpoint(
    model,
    output_dir: Path,
    manifest: dict[str, Any],
    *,
    tokenizer=None,
    student_parent: StudentCheckpoint | None = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    if student_parent is not None:
        for name in STUDENT_TOKENIZER_FILES:
            target = output_dir / name
            shutil.copyfile(student_parent.directory / name, target)
            if sha256_file(target) != student_parent.files[name]:
                raise ValueError(f"{name} changed since loading the student checkpoint")
    elif tokenizer is not None:
        tokenizer.save_pretrained(output_dir)
    write_manifest(output_dir / "training_manifest.json", manifest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser, batch_size=4, lr=2e-5)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--english-anchor", type=Path, required=True)
    parser.add_argument("--model", default="intfloat/multilingual-e5-large")
    parser.add_argument("--revision")
    parser.add_argument("--english-retention-weight", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--max-negatives", type=int, default=2)
    parser.add_argument(
        "--balance-sources",
        action="store_true",
        help="sample sources uniformly (seeded) while keeping the epoch row count",
    )
    args = parser.parse_args(argv)
    validate_args(parser, args)
    if not math.isfinite(args.english_retention_weight) or args.english_retention_weight < 0:
        parser.error("--english-retention-weight must be finite and nonnegative")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be positive and finite")
    if args.max_negatives < 0:
        parser.error("--max-negatives must be nonnegative")
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "Install training dependencies with `uv sync --extra eval --extra dev`."
        ) from exc
    runtime = prepare_training(args.device, args.precision, args.seed)
    device = runtime[0]
    model, tokenizer, model_info = load_hf(args.model, args.revision, device=device)
    train = open_jsonl(args.train_data, schema="contrastive")
    anchors = open_jsonl(args.english_anchor, schema="anchor")
    manifest_data = _manifest(args)
    retention = None
    if args.english_retention_weight:
        retention = make_anchor_retention(
            model, tokenizer, anchors, args, runtime, prefixes=E5_PREFIXES
        )

    def loss_fn(rows, indexes):
        loss = contrastive_batch_loss(
            model,
            tokenizer,
            rows,
            device=device,
            max_length=args.max_length,
            temperature=args.temperature,
            max_negatives=args.max_negatives,
            prefixes=E5_PREFIXES,
        )
        if retention is None:
            return loss
        return loss + args.english_retention_weight * retention(len(rows))

    steps, final = run_training(
        model, train, args, runtime, loss_fn, balance_sources=args.balance_sources
    )
    import transformers

    manifest = {
        "stage": "teacher",
        "inputs": {
            "train_data": train.provenance,
            "english_anchor": anchors.provenance,
            "data_manifest": manifest_data,
        },
        "models": {"teacher": model_info},
        "hyperparameters": hyperparameters(args),
        "runtime": {
            "device": str(device),
            "precision": runtime[1],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "optimizer_steps": steps,
        "final_loss": final,
    }
    save_checkpoint(model, args.output_dir, manifest, tokenizer=tokenizer)
    train.handle.close()
    anchors.handle.close()


if __name__ == "__main__":
    main()
