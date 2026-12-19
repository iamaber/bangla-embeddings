"""Verify and optionally export the pinned banglatok v3 tokenizer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import banglatok

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import sha256_file  # noqa: E402

MODEL_NAME = "bn-bpe-28k"
VOCAB_SIZE = 27_760
EXPECTED_SHA256 = {
    "bn-bpe-28k.bntok": "508296ae9114772a24304f21f7b84e5399a5daf3eb75e0ca84865c357fd258dd",
}
LEGACY_SOURCE_SHA256 = {
    "bn-bpe-28k.json": "d976c61f5a97256d97985e707648197e7af6824fa9a146f1ca4b83f70c4d6906",
    **EXPECTED_SHA256,
}
SAMPLES = {
    "Bangla": "  আমি বাংলায়\tগান গাই।  ",
    "Banglish": "  Ami banglay\n gaan gai.  ",
    "code-mixed": "meetingটা\t১০টায়, don't be late 🙂",
}


def verify_tokenizer(export_hf: Path | None = None) -> dict[str, str]:
    """Check the installed artifacts, vocabulary, and native round trips; return hashes."""
    pretrained = Path(banglatok.__file__).resolve().parent / "pretrained"
    hashes = {}
    for filename, expected in EXPECTED_SHA256.items():
        path = pretrained / filename
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"{path}: SHA-256 mismatch (expected {expected}, got {actual})")
        hashes[filename] = actual

    with banglatok.Tokenizer.from_pretrained(MODEL_NAME) as tok:
        if tok.vocab_size != VOCAB_SIZE:
            raise ValueError(f"{MODEL_NAME}: expected {VOCAB_SIZE} tokens, got {tok.vocab_size}")
        for label, text in SAMPLES.items():
            if tok.decode(tok.encode(text)) != banglatok.normalize(text):
                raise ValueError(f"{MODEL_NAME}: {label} round trip failed")

        if export_hf is not None:
            tok.save_huggingface(str(export_hf))
            for filename in ("tokenizer.json", "tokenizer_config.json"):
                path = export_hf / filename
                hashes[str(path)] = sha256_file(path)
    return hashes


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
