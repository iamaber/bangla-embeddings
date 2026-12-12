"""Linearly interpolate two student checkpoints that share one architecture and tokenizer.

``--alpha`` is the weight of ``--second``: 0 returns ``--first``, 1 returns ``--second``.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.common import write_manifest  # noqa: E402
from scripts.train_teacher import STUDENT_TOKENIZER_FILES, checkpoint_file_hashes  # noqa: E402

COPIED_FILES = ("config.json", *STUDENT_TOKENIZER_FILES)


def interpolate(first: dict, second: dict, alpha: float) -> dict:
    if first.keys() != second.keys():
        raise ValueError("checkpoints have different tensor names")
    merged = {}
    for name, left in first.items():
        right = second[name]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f"tensor {name} differs in shape or dtype")
        merged[name] = left if not left.is_floating_point() else left.lerp(right, alpha)
    return merged


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not math.isfinite(args.alpha) or not 0 <= args.alpha <= 1:
        parser.error("--alpha must be within [0, 1]")
    if args.output_dir.exists():
        parser.error(f"output directory exists: {args.output_dir}")
    from safetensors.torch import load_file, save_file

    for name in COPIED_FILES:
        if (args.first / name).read_bytes() != (args.second / name).read_bytes():
            parser.error(f"{name} differs between the checkpoints")
    merged = interpolate(
        load_file(args.first / "model.safetensors"),
        load_file(args.second / "model.safetensors"),
        args.alpha,
    )
    args.output_dir.mkdir(parents=True)
    for name in COPIED_FILES:
        shutil.copyfile(args.first / name, args.output_dir / name)
    save_file(merged, args.output_dir / "model.safetensors", metadata={"format": "pt"})
    write_manifest(
        args.output_dir / "training_manifest.json",
        {
            "stage": "interpolate",
            "alpha": args.alpha,
            "parents": {
                str(path): checkpoint_file_hashes(path) for path in (args.first, args.second)
            },
        },
    )


if __name__ == "__main__":
    main()
