"""Shared training, data-loading, checkpointing, and contrastive loss helpers."""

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
from collections.abc import Iterable
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path[:0] = [
    str(Path(__file__).resolve().parent.parent),
    str(Path(__file__).resolve().parent.parent / "src"),
]

from scripts.common import sha256_file, write_manifest  # noqa: E402

E5_PREFIXES = ("query: ", "passage: ")
PARALLEL_KEYS = frozenset(("id", "source_text", "target_text", "source"))
STUDENT_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer_manifest.json")
TEACHER_DTYPES = ("fp32", "bf16")
_SCHEMA_FIELDS = {
    "text": ("text",),
    "anchor": ("text",),
    "contrastive": ("query", "positive", "lang"),
    "parallel": ("source_text", "target_text"),
}


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "Install training dependencies with `uv sync --extra eval --extra dev`."
        ) from exc
    return torch


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _cuda_bf16_supported(torch_mod, device) -> bool:
    return (
        torch_mod.cuda.get_device_capability(device)[0] >= 8 and torch_mod.cuda.is_bf16_supported()
    )


def validate_floats(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    *,
    positive: Iterable[str] = (),
    nonnegative: Iterable[str] = (),
) -> None:
    for name in positive:
        if not math.isfinite(val := getattr(args, name)) or val <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    for name in nonnegative:
        if not math.isfinite(val := getattr(args, name)) or val < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")


def add_training_args(
    parser: argparse.ArgumentParser, *, batch_size: int = 8, lr: float = 2e-5
) -> None:
    add = parser.add_argument
    add("--output-dir", type=Path, required=True)
    add("--epochs", type=int, default=1)
    add("--batch-size", type=int, default=batch_size)
    add("--grad-accum-steps", type=int, default=4)
    add("--max-length", type=int, default=128)
    add("--lr", type=float, default=lr)
    add("--weight-decay", type=float, default=0.01)
    add("--warmup-steps", type=int, default=0)
    add("--seed", type=int, default=42)
    add("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    add("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    add("--data-manifest", type=Path)
    add("--max-steps", type=int)
    add("--log-every", type=int, default=100)
    add("--wandb-project")
    add("--wandb-group")
    add("--wandb-name")


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for name in ("epochs", "batch_size", "grad_accum_steps", "log_every"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if not 3 <= args.max_length <= 512:
        parser.error("--max-length must be in [3, 512]")
    validate_floats(parser, args, positive=("lr",), nonnegative=("weight_decay",))
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be nonnegative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"output directory is not empty: {args.output_dir}")


def prepare_training(device_arg: str, precision_arg: str, seed: int):
    torch = _require_torch()
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device_arg == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    dev_name = (
        "cuda"
        if device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available())
        else ("mps" if device_arg == "mps" else "cpu")
    )
    device = torch.device(dev_name)
    cuda_bf16 = device.type == "cuda" and _cuda_bf16_supported(torch, device)
    if precision_arg == "bf16" and not (cuda_bf16 or device.type == "mps"):
        raise ValueError("bf16 requires a supported CUDA GPU or MPS device")
    if precision_arg == "fp16" and device.type != "cuda":
        raise ValueError("fp16 requires a CUDA GPU")
    precision = (
        ("bf16" if cuda_bf16 else "fp16")
        if precision_arg == "auto" and device.type == "cuda"
        else (
            "bf16"
            if precision_arg == "auto" and device.type == "mps"
            else ("fp32" if precision_arg == "auto" else precision_arg)
        )
    )
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ac_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    return (
        device,
        precision,
        (lambda: torch.autocast(device.type, dtype=ac_dtype)) if ac_dtype else nullcontext,
    )


def _is_nonblank_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


class JsonlData:
    def __init__(self, path: Path, schema: str):
        self.path = path.expanduser().resolve()
        self.handle = self.path.open("rb")
        self.offsets, self.row_sources = array.array("Q"), array.array("I")
        self.digest, self.schema = hashlib.sha256(), schema
        self.sources: Counter[str] = Counter()
        self.langs: Counter[str] = Counter()
        self.scored_rows = 0
        self.scored_non_banglish_rows = 0
        source_codes: dict[str, int] = {}
        line_no = 0
        try:
            while raw := self.handle.readline():
                offset = self.handle.tell() - len(raw)
                line_no += 1
                self.digest.update(raw)
                if not raw.strip():
                    continue
                loc = f"{self.path}:{line_no}"
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"{loc}: invalid JSON/UTF-8: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"{loc}: record must be an object")
                ident = obj.get("id")
                if not (
                    _is_nonblank_str(ident)
                    or (isinstance(ident, int) and not isinstance(ident, bool))
                ):
                    raise ValueError(f"{loc}: id must be a nonempty string or integer")
                src = obj.get("source")
                if not _is_nonblank_str(src):
                    if schema != "anchor":
                        raise ValueError(f"{loc}: source must be a nonblank string")
                    src = "anchor"
                if schema == "anchor" and "role" in obj and obj["role"] not in ("query", "passage"):
                    raise ValueError(f"{loc}: role must be query or passage")
                if schema == "parallel" and set(obj) != PARALLEL_KEYS:
                    raise ValueError(
                        f"{loc}: parallel records must have exact keys {sorted(PARALLEL_KEYS)}"
                    )
                for key in _SCHEMA_FIELDS[schema]:
                    if not _is_nonblank_str(obj.get(key)):
                        raise ValueError(f"{loc}: {key} must be a nonblank string")
                if schema == "contrastive":
                    negs = obj.get("negatives")
                    if not isinstance(negs, list) or not all(_is_nonblank_str(x) for x in negs):
                        raise ValueError(f"{loc}: negatives must be a list of nonblank strings")
                    pos_s, neg_s = obj.get("teacher_pos_score"), obj.get("teacher_neg_scores")
                    if pos_s is not None and not _is_finite_number(pos_s):
                        raise ValueError(f"{loc}: teacher_pos_score must be a finite number")
                    if neg_s is not None and (
                        not isinstance(neg_s, list)
                        or len(neg_s) != len(negs)
                        or not all(_is_finite_number(x) for x in neg_s)
                    ):
                        raise ValueError(
                            f"{loc}: teacher_neg_scores must be finite numbers matching negatives"
                        )
                    if (pos_s is None) != (neg_s is None):
                        raise ValueError(f"{loc}: teacher_pos_score requires teacher_neg_scores")
                    if pos_s is not None and negs:
                        self.scored_rows += 1
                        if obj.get("lang") != "banglish":
                            self.scored_non_banglish_rows += 1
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
            **({"lang_counts": dict(self.langs)} if self.langs else {}),
        }

    def __len__(self):
        return len(self.offsets)

    def get(self, indexes):
        out = []
        for i in indexes:
            self.handle.seek(self.offsets[i])
            out.append(json.loads(self.handle.readline().decode("utf-8")))
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.close()


def open_jsonl(path: Path, *, schema: str) -> JsonlData:
    if schema not in _SCHEMA_FIELDS:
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
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def build_training_manifest(
    stage: str,
    *,
    inputs: dict[str, Any],
    models: dict[str, Any],
    args: argparse.Namespace,
    runtime: tuple[Any, str, Any],
    steps: int,
    final_loss: float,
    **extra: Any,
) -> dict[str, Any]:
    import torch
    import transformers

    return {
        "stage": stage,
        "inputs": inputs,
        "models": models,
        "hyperparameters": hyperparameters(args),
        "runtime": {
            "device": str(runtime[0]),
            "precision": runtime[1],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "optimizer_steps": steps,
        "final_loss": final_loss,
        **extra,
    }


def checkpoint_file_hashes(directory: Path) -> dict[str, str]:
    exact = {
        "config.json",
        "training_manifest.json",
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "teacher_projection.safetensors",
    }
    return {
        p.name: sha256_file(p)
        for p in sorted(directory.iterdir())
        if p.is_file()
        and (
            p.name in exact
            or p.name.startswith(("tokenizer", "special_tokens_map", "vocab", "merges"))
            or (p.name.startswith("model-") and p.name.endswith(".safetensors"))
            or (p.name.startswith("pytorch_model-") and p.name.endswith(".bin"))
        )
    }


def verify_pinned_student_tokenizer(
    directory: Path, parser: argparse.ArgumentParser
) -> tuple[dict[str, Any], dict[str, str]]:
    from banglatok_embed.student import (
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
    if not isinstance(manifest, dict) or any(
        manifest.get(k) != v
        for k, v in (
            ("model", MODEL_NAME),
            ("base_vocab_size", VOCAB_SIZE),
            ("vocab_size", 27_776),
            ("mask_token_id", 27_760),
        )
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


def load_student_checkpoint(
    directory: Path, parser: argparse.ArgumentParser, *, expected_preset: str | None = None
) -> StudentCheckpoint:
    from transformers import AutoConfig, AutoModel, AutoTokenizer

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
        "hidden_size num_hidden_layers num_attention_heads max_position_embeddings "
        "vocab_size pad_token_id bos_token_id eos_token_id mask_token_id"
    ).split()
    if (
        cfg.model_type != "roberta"
        or any(getattr(cfg, f, None) != getattr(expect, f) for f in fields)
        or cfg.intermediate_size != 4 * expect.hidden_size
        or cfg.type_vocab_size != 1
    ):
        parser.error(f"student config is inconsistent with preset {preset}")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    if len(tokenizer) != expect.mask_token_id + 1 or any(
        getattr(tokenizer, f) != getattr(expect, f) for f in fields[-4:]
    ):
        parser.error("loaded tokenizer does not match student vocabulary size or special token IDs")
    weight_name = next(
        (n for n in ("model.safetensors", "pytorch_model.bin") if (directory / n).is_file()), None
    )
    if weight_name is None:
        parser.error(f"no student checkpoint weights in {directory}")
    for name in ("config.json", weight_name, "training_manifest.json"):
        if (directory / name).is_file():
            files[name] = sha256_file(directory / name)
    model, loading = AutoModel.from_pretrained(
        directory,
        config=cfg,
        add_pooling_layer=False,
        local_files_only=True,
        use_safetensors=(weight_name == "model.safetensors"),
        output_loading_info=True,
    )
    if loading["missing_keys"]:
        parser.error(f"student checkpoint is missing weights: {sorted(loading['missing_keys'])}")
    return StudentCheckpoint(directory, model, tokenizer, preset, manifest, files)


def add_teacher_dtype_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--teacher-dtype", choices=TEACHER_DTYPES, default="fp32")


def resolve_teacher_dtype(name: str, device):
    torch = _require_torch()
    if name == "bf16":
        if device.type != "cuda" or not _cuda_bf16_supported(torch, device):
            raise ValueError("--teacher-dtype bf16 requires a bf16-capable CUDA GPU (SM >= 8.0)")
        return torch.bfloat16
    return torch.float32


def load_hf(model_id: str, revision: str | None = None, *, device="cpu", dtype=None):
    torch = _require_torch()
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer

    path = Path(model_id).expanduser()
    local = path.is_dir()
    if local:
        model_id = str(path.resolve())
        provenance = {"path": model_id, "files": checkpoint_file_hashes(Path(model_id))}
        rev = None
    elif path.is_absolute() or model_id.startswith(("./", "../")):
        raise FileNotFoundError(f"local model does not exist: {path}")
    else:
        rev = Path(hf_hub_download(model_id, "config.json", revision=revision)).parent.name
        provenance = {"model_id": model_id, "revision": rev}
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=rev)
    model = AutoModel.from_pretrained(model_id, revision=rev, add_pooling_layer=False)
    model.to(device=device, dtype=torch.float32 if dtype is None else dtype)
    return model, tokenizer, provenance


def encode_texts(model, tokenizer, texts, *, device, max_length, pooling="mean"):
    import torch.nn.functional as functional

    from banglatok_embed.student import mean_pool_and_normalize

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=min(max_length, tokenizer.model_max_length),
        return_attention_mask=True,
        return_token_type_ids=False,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    hidden = model(**inputs).last_hidden_state
    if pooling == "cls":
        return functional.normalize(hidden[:, 0].float(), p=2, dim=-1)
    if pooling != "mean":
        raise ValueError(f"unknown pooling: {pooling}")
    return mean_pool_and_normalize(hidden, inputs["attention_mask"])


def start_wandb(args: argparse.Namespace):
    if args.wandb_project is None:
        return None
    import wandb

    manifest = _manifest(args)
    return wandb.init(
        project=args.wandb_project,
        group=args.wandb_group,
        name=args.wandb_name,
        job_type="train",
        config=hyperparameters(args)
        | {"data_manifest_sha256": None if manifest is None else manifest["sha256"]},
    )


def mine_negatives(rows, max_negatives):
    positives = {r["positive"] for r in rows}
    index: dict[str, int] = {}
    negatives: list[str] = []
    edges: list[tuple[int, int]] = []
    if max_negatives == 0:
        return negatives, edges
    for row_index, row in enumerate(rows):
        own: set[int] = set()
        for text in row.get("negatives", []):
            if text in positives:
                continue
            neg_idx = index.setdefault(text, len(negatives))
            if neg_idx == len(negatives):
                negatives.append(text)
            if neg_idx not in own:
                own.add(neg_idx)
                edges.append((row_index, neg_idx))
            if len(own) >= max_negatives:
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
    queries, positives = [r["query"] for r in rows], [r["positive"] for r in rows]
    passages = positives + negatives

    def encode(enc_m, enc_tok, qp, pp, *, pooling="mean"):
        kw = dict(device=device, max_length=max_length, pooling=pooling)
        return (
            encode_texts(enc_m, enc_tok, [qp + t for t in queries], **kw),
            encode_texts(enc_m, enc_tok, [pp + t for t in passages], **kw),
        )

    q, p = encode(model, tokenizer, *prefixes)
    mask = None
    if len(set(positives)) < len(rows) or len(set(queries)) < len(rows):
        known_pos: dict[str, set[str]] = defaultdict(set)
        for query, positive in zip(queries, positives, strict=True):
            known_pos[query].add(positive)
        mask = torch.tensor(
            [[pos in known_pos[query] for pos in positives] for query in queries],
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
        info_nce = (
            info_nce
            * torch.tensor(
                [info_nce_weight if r in stored else 1.0 for r in range(len(rows))], device=q.device
            )
        ).mean()
    loss = info_nce

    def cosines(query, passage, pairs):
        rix = torch.tensor([r for r, _ in pairs], device=q.device)
        nix = torch.tensor([len(rows) + n for _, n in pairs], device=q.device)
        qf, pf = query.float()[rix], passage.float()
        return (qf * pf[rix]).sum(-1), (qf * pf[nix]).sum(-1)

    if not margin_edges:
        return loss
    if teacher_score_scale is None:
        if teacher is None:
            return loss
        with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, enabled=False):
            tq, tp = encode(teacher[0], teacher[1], *teacher_prefixes, pooling=teacher_pooling)
        return loss + margin_mse_weight * margin_mse_loss(
            *cosines(q, p, margin_edges), *cosines(tq, tp, margin_edges)
        )
    if margin_mse_weight:
        t_pos = torch.tensor(
            [
                teacher_score_scale * (stored[r][0] - stored[r][1][negatives[n]])
                for r, n in margin_edges
            ],
            device=q.device,
        )
        loss = loss + margin_mse_weight * margin_mse_loss(
            *cosines(q, p, margin_edges), t_pos, torch.zeros_like(t_pos)
        )
    if listwise_kd_weight:
        lists: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for r, n in margin_edges:
            lists[r].append((len(rows) + n, stored[r][1][negatives[n]]))
        width = 1 + max(map(len, lists.values()))
        index = torch.zeros((len(lists), width), dtype=torch.long)
        valid = torch.zeros((len(lists), width), dtype=torch.bool)
        t_logits = torch.zeros((len(lists), width))
        for i, (r, cands) in enumerate(lists.items()):
            n_items = 1 + len(cands)
            index[i, :n_items] = torch.tensor([r, *(c for c, _ in cands)])
            valid[i, :n_items] = True
            t_logits[i, :n_items] = torch.tensor([stored[r][0], *(s for _, s in cands)])
        row_ix = torch.tensor(list(lists), device=q.device)
        s_logits = (q.float()[row_ix].unsqueeze(1) * p.float()[index.to(q.device)]).sum(-1)
        loss = loss + listwise_kd_weight * listwise_kd_loss(
            s_logits / temperature, t_logits.to(q.device) / kd_temperature, valid.to(q.device)
        )
    return loss


def balanced_source_order(row_sources, rng: random.Random, size: int) -> array.array:
    pools: dict[int, array.array] = defaultdict(lambda: array.array("Q"))
    for idx, src in enumerate(row_sources):
        pools[src].append(idx)
    names = sorted(pools)
    for pool in pools.values():
        rng.shuffle(pool)
    cursors, order = dict.fromkeys(names, 0), array.array("Q")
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

    def encode(ids):
        texts = [
            prefixes[
                0
                if r.get("role", "query" if r.get("source") == "wands_train" else "passage")
                == "query"
                else 1
            ]
            + r["text"]
            for r in anchors.get(ids)
        ]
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
    updates_per_epoch = math.ceil(math.ceil(len(data) / args.batch_size) / args.grad_accum_steps)
    total_updates = (
        args.epochs * updates_per_epoch
        if args.max_steps is None
        else min(args.epochs * updates_per_epoch, args.max_steps)
    )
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
    if scaler is not None:

        def on_step(_opt, _a, _kw):
            nonlocal step_applied
            step_applied = True

        optimizer.register_step_post_hook(on_step)

    rng, run = random.Random(args.seed), start_wandb(args)
    steps = log_rows = 0
    final_loss, log_total = None, 0.0
    model.to(device=device, dtype=torch.float32)
    window_size = args.batch_size * args.grad_accum_steps

    for epoch in range(args.epochs):
        model.train()
        if balance_sources:
            order = balanced_source_order(data.row_sources, rng, len(data))
        else:
            order = array.array("Q", range(len(data)))
            rng.shuffle(order)
        epoch_total, epoch_rows = 0.0, 0
        for start in range(0, len(order), window_size):
            end = min(len(order), start + window_size)
            window_rows, window_total = end - start, 0.0
            optimizer.zero_grad(set_to_none=True)
            for off in range(start, end, args.batch_size):
                indexes = order[off : min(end, off + args.batch_size)]
                rows = data.get(indexes)
                with autocast():
                    loss = loss_fn(rows, indexes)
                scaled = loss * (len(rows) / window_rows)
                (scaler.scale(scaled) if scaler is not None else scaled).backward()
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
            epoch_total, epoch_rows = epoch_total + window_total, epoch_rows + window_rows
            log_total, log_rows, steps = log_total + window_total, log_rows + window_rows, steps + 1
            if steps % args.log_every == 0:
                loss_val, lr_val = log_total / log_rows, scheduler.get_last_lr()[0]
                print(f"step {steps}/{total_updates}: loss={loss_val:.6f} lr={lr_val:.3e}")
                if run is not None:
                    run.log(
                        {"train/loss": loss_val, "train/lr": lr_val, "train/epoch": epoch + 1},
                        step=steps,
                    )
                log_total, log_rows = 0.0, 0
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
    tokenizer_dir: Path | None = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    if student_parent is not None:
        for name in STUDENT_TOKENIZER_FILES:
            target = output_dir / name
            shutil.copyfile(student_parent.directory / name, target)
            if sha256_file(target) != student_parent.files[name]:
                raise ValueError(f"{name} changed since loading the student checkpoint")
    elif tokenizer_dir is not None:
        for name in STUDENT_TOKENIZER_FILES:
            shutil.copyfile(tokenizer_dir / name, output_dir / name)
    elif tokenizer is not None:
        tokenizer.save_pretrained(output_dir)
    write_manifest(output_dir / "training_manifest.json", manifest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a multilingual dense teacher encoder.")
    add = parser.add_argument
    add_training_args(parser, batch_size=4, lr=2e-5)
    add("--train-data", type=Path, required=True)
    add("--english-anchor", type=Path, required=True)
    add("--model", default="intfloat/multilingual-e5-large")
    add("--revision")
    add("--english-retention-weight", type=float, default=0.1)
    add("--temperature", type=float, default=0.05)
    add("--max-negatives", type=int, default=2)
    add("--balance-sources", action="store_true")
    args = parser.parse_args(argv)
    validate_args(parser, args)
    validate_floats(
        parser,
        args,
        positive=("temperature",),
        nonnegative=("english_retention_weight",),
    )
    if args.max_negatives < 0:
        parser.error("--max-negatives must be nonnegative")
    runtime = prepare_training(args.device, args.precision, args.seed)
    device = runtime[0]
    model, tokenizer, model_info = load_hf(args.model, args.revision, device=device)
    with ExitStack() as stack:
        train = stack.enter_context(open_jsonl(args.train_data, schema="contrastive"))
        anchors = stack.enter_context(open_jsonl(args.english_anchor, schema="anchor"))
        manifest_data = _manifest(args)
        retention = (
            make_anchor_retention(model, tokenizer, anchors, args, runtime, prefixes=E5_PREFIXES)
            if args.english_retention_weight
            else None
        )

        def loss_fn(rows, _idx):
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
            return (
                loss
                if retention is None
                else loss + args.english_retention_weight * retention(len(rows))
            )

        steps, final = run_training(
            model, train, args, runtime, loss_fn, balance_sources=args.balance_sources
        )
        manifest = build_training_manifest(
            "teacher",
            inputs={
                "train_data": train.provenance,
                "english_anchor": anchors.provenance,
                "data_manifest": manifest_data,
            },
            models={"teacher": model_info},
            args=args,
            runtime=runtime,
            steps=steps,
            final_loss=final,
        )
        save_checkpoint(model, args.output_dir, manifest, tokenizer=tokenizer)


if __name__ == "__main__":
    main()
