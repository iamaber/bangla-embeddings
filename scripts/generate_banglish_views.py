#!/usr/bin/env python3
"""Generate deterministic synthetic Banglish orthographic views.

These rules create synthetic orthographic variation; they are not human data or a
claim of dialect coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.common import (  # noqa: E402
    DATA_DIR,
    DATA_SOURCES,
    normalized,
    sha256_file,
    write_jsonl,
    write_manifest,
)

STYLES = ("standard", "colloquial_bd", "short_vowel_drop")
_INDEPENDENT = dict(
    zip("অআইঈউঊঋএঐওঔ", ("o", "a", "aa", "ee", "u", "oo", "ri", "e", "oi", "o", "ou"), strict=True)
)
_SIGNS = dict(zip("ািীুূৃেৈোৌ", ("a", "i", "ee", "u", "oo", "ri", "e", "oi", "o", "ou"), strict=True))
_CONSONANTS = dict(
    zip(
        "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ\u09dc\u09dd\u09df",
        (
            "k",
            "kh",
            "g",
            "gh",
            "ng",
            "ch",
            "chh",
            "j",
            "jh",
            "ny",
            "t",
            "th",
            "d",
            "dh",
            "n",
            "t",
            "th",
            "d",
            "dh",
            "n",
            "p",
            "ph",
            "b",
            "bh",
            "m",
            "j",
            "r",
            "l",
            "sh",
            "sh",
            "s",
            "h",
            "r",
            "rh",
            "y",
        ),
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


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from plain JSONL, with malformed-line context."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def _ascii_base(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    output = []
    for char in decomposed:
        if ord(char) < 128:
            output.append(char)
        elif unicodedata.combining(char):
            continue
        else:
            output.append(" ")
    return "".join(output)


def _render_word(word: str, style: str, seed: int) -> str:
    word = unicodedata.normalize("NFC", word)
    output: list[str] = []
    index = 0
    nucleus = 0
    while index < len(word):
        conjunct = next((key for key in _CONJUNCTS if word.startswith(key, index)), None)
        if conjunct:
            value = _CONJUNCTS[conjunct]
            index += len(conjunct)
        elif word[index] in _INDEPENDENT:
            value = _INDEPENDENT[word[index]]
            index += 1
        elif word[index] in _CONSONANTS:
            value = _CONSONANTS[word[index]]
            index += 1
            if index < len(word) and word[index] == _VIRAMA:
                index += 1
                while index < len(word) and word[index] in _CONSONANTS:
                    value += _CONSONANTS[word[index]]
                    index += 1
                    if index < len(word) and word[index] == _VIRAMA:
                        index += 1
                    else:
                        break
                vowel = ""
            elif index < len(word) and word[index] in _SIGNS:
                vowel = _SIGNS[word[index]]
                index += 1
            else:
                # Inherent vowels are medial; final consonants are unvoiced.
                vowel = (
                    "o"
                    if any("\u0980" <= char <= "\u09ff" for char in word[index:])
                    or (len(word) == 1 and nucleus == 0)
                    else ""
                )
            if style == "short_vowel_drop" and vowel == "o" and nucleus > 0:
                vowel = ""
            if style == "colloquial_bd" and vowel == "o" and nucleus > 0:
                key = f"{seed}:{word}:{index}".encode()
                if hashlib.sha256(key).digest()[0] < 128:
                    vowel = "a"
            value += vowel
            nucleus += 1
        elif word[index] in _NASALS:
            value = _NASALS[word[index]]
            index += 1
        elif word[index] in "়ৗ" or unicodedata.category(word[index]) == "Mn":
            index += 1
            continue
        else:
            value = _ascii_base(word[index])
            index += 1
        if style == "colloquial_bd":
            value = value.replace("bh", "v").replace("sh", "s")
            value = value.replace("chh", "c").replace("ch", "c")
            value = value.replace("ee", "i").replace("oo", "u")
        elif style == "short_vowel_drop":
            value = value.replace("aa", "a").replace("ee", "i").replace("oo", "u")
        output.append(value)
    return "".join(output)


def romanize(text: str, style: str = "standard", seed: int = 0) -> str:
    """Phonetically romanize Bengali text into deterministic ASCII Banglish."""
    if style not in STYLES:
        raise ValueError(f"Unknown style {style!r}; expected one of {STYLES}")
    text = normalized(text)
    if not text:
        return ""
    text = text.replace("।", ".").replace("॥", ".")
    text = "".join(_DIGITS.get(char, char) for char in text)
    words = []
    for piece in text.split(" "):
        if any("\u0980" <= char <= "\u09ff" for char in piece):
            words.append(_render_word(piece, style, seed))
        else:
            words.append(_ascii_base(piece))
    return " ".join(" ".join(words).split()).encode("ascii", errors="ignore").decode("ascii")


def generate_training_views(
    query_text: str,
    seed: int = 0,
    query_id: str | None = None,
    eval_deny_ids: Collection[str] | None = None,
) -> dict[str, str]:
    """Return style-keyed views unless the query ID is evaluation-denied."""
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
    source_manifest = input_path.parent / "manifest.json"
    if source_manifest.is_file():
        inputs[str(source_manifest)] = {"sha256": sha256_file(source_manifest)}
    manifest = {
        "track": "tier-1b-synthetic-control",
        "source": "miracl-bn-dev",
        "split": "dev",
        "license": "Apache-2.0",
        "style": "standard",
        "seed": 0,
        "use": (
            "Synthetic diagnostic evaluation only; not natural Banglish and never training data."
        ),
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
        default=DATA_DIR / "eval_synthetic" / "miracl-bn-dev-synthetic-banglish.jsonl",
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
