#!/usr/bin/env python3
"""Stream Dakshina v1.0 tarball and stage Bengali romanized dev and test pairs."""

from __future__ import annotations

import hashlib
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common import DATA_SOURCES, normalized, write_jsonl, write_manifest  # noqa: E402

TARBALL_URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
VERIFIED_TARBALL_SHA256 = "83530bec211893d9df429298f42e63c350c25ad56f9f5172f85edb0575ee5b03"
VERIFIED_TARBALL_BYTES = 2008340480
TARGET_SUFFIXES = (
    "bn/romanized/bn.romanized.rejoined.dev.native.txt",
    "bn/romanized/bn.romanized.rejoined.dev.roman.txt",
    "bn/romanized/bn.romanized.rejoined.test.native.txt",
    "bn/romanized/bn.romanized.rejoined.test.roman.txt",
)

BENGALI_RE = re.compile(r"[\u0985-\u09b9\u09ce\u09dc-\u09e1\u09f0-\u09f1]")
LATIN_RE = re.compile(r"[A-Za-z]")


def _stream_dakshina_bn() -> dict[str, bytes]:
    extracted: dict[str, bytes] = {}
    found_targets: set[str] = set()
    req = urllib.request.Request(TARBALL_URL, headers={"User-Agent": "bangla-embeddings/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        with tarfile.open(fileobj=resp, mode="r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                for suffix in TARGET_SUFFIXES:
                    if name.endswith(suffix):
                        fh = tf.extractfile(member)
                        if fh is not None:
                            extracted[name] = fh.read()
                            found_targets.add(suffix)
                        break
                if len(found_targets) == len(TARGET_SUFFIXES):
                    break
    if len(found_targets) != len(TARGET_SUFFIXES):
        missing = sorted(set(TARGET_SUFFIXES) - found_targets)
        raise FileNotFoundError(f"Missing Dakshina Bengali members: {missing}")
    return extracted


def _find_member(extracted: dict[str, bytes], suffix: str) -> tuple[str, bytes]:
    matches = [(k, v) for k, v in extracted.items() if k.endswith(suffix)]
    if len(matches) != 1:
        raise KeyError(
            f"Expected 1 member ending with {suffix!r}, found {len(matches)}; "
            f"keys={sorted(extracted)}"
        )
    return matches[0]


def _extract_split_pairs(
    extracted: dict[str, bytes], split: str
) -> tuple[list[dict[str, str]], dict[str, int], list[dict[str, str]]]:
    native_suffix = f"bn/romanized/bn.romanized.rejoined.{split}.native.txt"
    roman_suffix = f"bn/romanized/bn.romanized.rejoined.{split}.roman.txt"

    nat_name, nat_blob = _find_member(extracted, native_suffix)
    rom_name, rom_blob = _find_member(extracted, roman_suffix)
    nat_lines = nat_blob.decode("utf-8").splitlines()
    rom_lines = rom_blob.decode("utf-8").splitlines()
    if len(nat_lines) != len(rom_lines):
        raise ValueError(
            f"Mismatched Dakshina {split} line counts: {len(nat_lines)} vs {len(rom_lines)}"
        )
    raw_pairs = list(zip(nat_lines, rom_lines, strict=True))

    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, str]] = []
    stats = {"raw_rows": len(raw_pairs), "skipped_script": 0, "skipped_duplicate": 0}
    for raw_bn, raw_bl in raw_pairs:
        bn = normalized(raw_bn)
        bl = normalized(raw_bl)
        if not (bn and bl and BENGALI_RE.search(bn) and LATIN_RE.search(bl)):
            stats["skipped_script"] += 1
            continue
        pair = (bn, bl)
        if pair in seen:
            stats["skipped_duplicate"] += 1
            continue
        seen.add(pair)
        rows.append({"id": f"dakshina-bn-{split}-{len(rows) + 1:04d}", "bn": bn, "banglish": bl})

    member_inputs = [
        {
            "url": f"{TARBALL_URL}#{nat_name}",
            "sha256": hashlib.sha256(nat_blob).hexdigest(),
        },
        {
            "url": f"{TARBALL_URL}#{rom_name}",
            "sha256": hashlib.sha256(rom_blob).hexdigest(),
        },
    ]
    return rows, stats, member_inputs


def main() -> None:
    print(f"Streaming Bengali rejoined splits from {TARBALL_URL} ...")
    extracted = _stream_dakshina_bn()
    print(f"Extracted {len(extracted)} members: {sorted(extracted)}")

    for split in ("dev", "test"):
        rows, stats, member_inputs = _extract_split_pairs(extracted, split)
        out_dir = DATA_SOURCES / f"dakshina-bn-{split}"
        out_dir.mkdir(parents=True, exist_ok=True)
        pairs_meta = write_jsonl(out_dir / "pairs.jsonl", rows)

        use_desc = (
            "Human-romanized Wikipedia sentence pairs for formal cross-script training alignment."
            if split == "dev"
            else (
                "Held-out evaluation only (Tier 2 formal Wikipedia cross-script bitext "
                "retrieval). Never train or distill."
            )
        )
        manifest = {
            "source": f"Google Dakshina Bengali rejoined ({split})",
            "source_url": "https://github.com/google-research-datasets/dakshina",
            "license": "CC-BY-SA-4.0",
            "license_notes": (
                "Google Research Dakshina v1.0 release "
                "(CC BY-SA 4.0 per repository README and LREC 2020 paper)."
            ),
            "attribution": (
                "Roark et al., Processing South Asian Languages Written in the Latin Script: "
                "the Dakshina Dataset, LREC 2020."
            ),
            "use": use_desc,
            "split": split,
            "inputs": [
                {
                    "url": TARBALL_URL,
                    "sha256": VERIFIED_TARBALL_SHA256,
                    "bytes": VERIFIED_TARBALL_BYTES,
                },
                *member_inputs,
            ],
            "filtering": stats,
            "files": {
                "pairs.jsonl": pairs_meta,
            },
        }
        write_manifest(out_dir / "manifest.json", manifest)
        print(f"Staged dakshina-bn-{split}: {pairs_meta['records']} pairs (stats={stats})")


if __name__ == "__main__":
    main()
