#!/usr/bin/env python3
"""Generate deterministic synthetic Banglish orthographic views."""

from __future__ import annotations

import argparse
import hashlib
import sys
import unicodedata
from collections.abc import Collection
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (  # noqa: E402
    BENGALI_RE,
    DATA_DIR,
    DATA_SOURCES,
    iter_jsonl,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

__all__ = [
    "STYLES",
    "generate_eval_file",
    "generate_training_views",
    "iter_jsonl",
    "main",
    "romanize",
]

ROMANIZER_VERSION = "v2"
STYLES = ("standard", "colloquial_bd", "short_vowel_drop")
_INDEPENDENT = dict(zip("অআইঈউঊঋএঐওঔ", "o a i ee u oo ri e oi o ou".split(), strict=True))
_NUKTA_FOLD = (("ড\u09bc", "\u09dc"), ("ঢ\u09bc", "\u09dd"), ("য\u09bc", "\u09df"))
_SIGNS = dict(zip("ািীুূৃেৈোৌ", "a i ee u oo ri e oi o ou".split(), strict=True))
_CONSONANTS = dict(
    zip(
        "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ\u09dc\u09dd\u09df",
        (
            "k kh g gh ng ch chh j jh ny t th d dh n t th d dh n p ph b bh m j r l sh sh s h r rh y"
        ).split(),
        strict=True,
    )
)
_DIGITS = dict(zip("০১২৩৪৫৬৭৮৯", "0123456789", strict=True))
_VIRAMA = "্"
_NASALS = {"ং": "ng", "ঁ": "n", "ঃ": "h"}
_CONJUNCTS = {
    "ক্ষ": "kkh",
    "জ্ঞ": "gg",
    "ঙ্ক": "ngk",
    "ঙ্গ": "ngg",
    "ঞ্চ": "nch",
    "ঞ্জ": "nj",
    "চ্ছ": "chch",
}
_STYLE_SUBS = {
    "colloquial_bd": (
        ("bh", "v"),
        ("sh", "s"),
        ("chh", "c"),
        ("ch", "c"),
        ("ee", "i"),
        ("oo", "u"),
    ),
    "short_vowel_drop": (("aa", "a"), ("ee", "i"), ("oo", "u")),
}


def _ascii_base(text: str) -> str:
    return "".join(
        ch if ord(ch) < 128 else ("" if unicodedata.combining(ch) else " ")
        for ch in unicodedata.normalize("NFKD", text)
    )


def _render_word(word: str, style: str, seed: int) -> str:
    word = unicodedata.normalize("NFC", word)
    for decomposed, precomposed in _NUKTA_FOLD:
        word = word.replace(decomposed, precomposed)
    output: list[str] = []
    index = nucleus = 0
    while index < len(word):
        conjunct = next((k for k in _CONJUNCTS if word.startswith(k, index)), None)
        if conjunct is not None or word[index] in _CONSONANTS:
            if conjunct is not None:
                value = _CONJUNCTS[conjunct]
                index += len(conjunct)
                clustered = True
            else:
                value = _CONSONANTS[word[index]]
                index += 1
                clustered = False
            if index < len(word) and word[index] == _VIRAMA:
                clustered = True
                index += 1
                while index < len(word) and word[index] in _CONSONANTS:
                    value += _CONSONANTS[word[index]]
                    index += 1
                    if index < len(word) and word[index] == _VIRAMA:
                        index += 1
                    else:
                        break
            if index < len(word) and word[index] in _SIGNS:
                vowel = _SIGNS[word[index]]
                index += 1
            elif clustered:
                vowel = ""
            else:
                has_more_bn = bool(BENGALI_RE.search(word[index:]))
                vowel = "o" if has_more_bn or (len(word) == 1 and nucleus == 0) else ""
            if style == "short_vowel_drop" and vowel == "o" and nucleus > 0:
                vowel = ""
            if style == "colloquial_bd" and vowel == "o" and nucleus > 0:
                if hashlib.sha256(f"{seed}:{word}:{index}".encode()).digest()[0] < 128:
                    vowel = "a"
            value += vowel
            nucleus += 1
        elif word[index] in _INDEPENDENT:
            value = _INDEPENDENT[word[index]]
            index += 1
        elif word[index] in _NASALS:
            value = _NASALS[word[index]]
            index += 1
        elif word[index] in "়ৗ" or unicodedata.category(word[index]) == "Mn":
            index += 1
            continue
        else:
            value = _ascii_base(word[index])
            index += 1
        for old, new in _STYLE_SUBS.get(style, ()):
            value = value.replace(old, new)
        output.append(value)
    return "".join(output)


def romanize(text: str, style: str = "standard", seed: int = 0) -> str:
    """Phonetically romanize Bengali text into deterministic ASCII Banglish."""
    if style not in STYLES:
        raise ValueError(f"Unknown style {style!r}; expected one of {STYLES}")
    text = normalized(text)
    if not text:
        return ""
    text = "".join(_DIGITS.get(ch, ch) for ch in text.replace("।", ".").replace("॥", "."))
    words = [
        _render_word(p, style, seed) if BENGALI_RE.search(p) else _ascii_base(p)
        for p in text.split(" ")
    ]
    return " ".join(" ".join(words).split()).encode("ascii", errors="ignore").decode("ascii")


def generate_training_views(
    query_text: str,
    seed: int = 0,
    query_id: str | None = None,
    eval_deny_ids: Collection[str] | None = None,
) -> dict[str, str]:
    if query_id is not None and eval_deny_ids is not None and query_id in eval_deny_ids:
        raise ValueError(f"Evaluation query ID is denied for training: {query_id}")
    return {style: romanize(query_text, style, seed) for style in STYLES}


def generate_eval_file(input_path: Path, output_path: Path) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    rows = list(iter_jsonl(input_path))
    if not rows:
        raise ValueError(f"No queries in {input_path}")
    seen: set[str] = set()
    output: list[dict[str, str]] = []
    for row in rows:
        qid, text = normalized(row.get("id")), normalized(row.get("text"))
        if not qid or not text:
            raise ValueError(f"{input_path}: query requires nonblank id and text")
        if qid in seen:
            raise ValueError(f"{input_path}: duplicate query id {qid!r}")
        seen.add(qid)
        rendered = romanize(text, "standard", 0)
        if not rendered:
            raise ValueError(f"{input_path}: empty Banglish output for {qid!r}")
        output.append({"id": qid, "text": rendered})
    output_meta = write_jsonl(output_path, output)
    inputs: dict[str, Any] = {str(input_path): {"sha256": sha256_file(input_path)}}
    if (src_manifest := input_path.parent / "manifest.json").is_file():
        inputs[str(src_manifest)] = {"sha256": sha256_file(src_manifest)}
    manifest = {
        "track": f"tier-1b-synthetic-control-{ROMANIZER_VERSION}",
        "romanizer_version": ROMANIZER_VERSION,
        "source": "miracl-bn-dev",
        "split": "dev",
        "license": "Apache-2.0",
        "style": "standard",
        "seed": 0,
        "use": "Synthetic diagnostic evaluation only; never training data.",
        "inputs": inputs,
        "files": {output_path.name: output_meta},
    }
    write_manifest(output_path.with_name(f"{output_path.stem}.manifest.json"), manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=DATA_SOURCES / "miracl-bn-dev" / "queries.jsonl"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "eval_synthetic" / "miracl-bn-dev-synthetic-banglish-v2.jsonl",
    )
    args = parser.parse_args(argv)
    try:
        result = generate_eval_file(args.input, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(
        f"Generated {result['files'][args.output.name]['records']} synthetic queries: {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
