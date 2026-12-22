"""Verify and optionally export the pinned banglatok v3 tokenizer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from banglatok_embed.student import (  # noqa: E402
    EXPECTED_SHA256,
    LEGACY_SOURCE_SHA256,
    MODEL_NAME,
    SAMPLES,
    VOCAB_SIZE,
    verify_tokenizer,
)

__all__ = [
    "EXPECTED_SHA256",
    "LEGACY_SOURCE_SHA256",
    "MODEL_NAME",
    "SAMPLES",
    "VOCAB_SIZE",
    "main",
    "verify_tokenizer",
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-hf", type=Path, metavar="DIR")
    args = parser.parse_args(argv)
    try:
        hashes = verify_tokenizer(args.export_hf)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    for filename, digest in hashes.items():
        print(f"{digest}  {filename}")
    print(f"Verified {MODEL_NAME}: {VOCAB_SIZE:,} tokens; {', '.join(SAMPLES)} round trips.")


if __name__ == "__main__":
    main()
