#!/usr/bin/env python3
"""Stream Dakshina v1.0 tarball and stage Bengali romanized dev and test pairs."""

from __future__ import annotations

import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (  # noqa: E402
    BENGALI_LETTER_RE,
    DATA_SOURCES,
    LATIN_RE,
    USER_AGENT,
    normalized,
    write_jsonl,
    write_manifest,
)

TARBALL_URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
EXPECTED_MEMBER_SHA256 = {
    "bn/romanized/bn.romanized.rejoined.dev.native.txt": (
        "a2a42f3fcbe10e5662921937915ba789aa295188489656153afaf5d17915bf09"
    ),
    "bn/romanized/bn.romanized.rejoined.dev.roman.txt": (
        "01513562b58314aff944229d5cbcdfe6068633d58f274b9d35da131c4b2893df"
    ),
    "bn/romanized/bn.romanized.rejoined.test.native.txt": (
        "71dd538b9800b0fe55607a88f80bfe7b198c1f77594e296517dab7822bdf0efe"
    ),
    "bn/romanized/bn.romanized.rejoined.test.roman.txt": (
        "0331e1f8eb3ff8fbc957f113efc83378f6c7c8d3021a730ad946f7a98b7b7768"
    ),
}
TARGET_SUFFIXES = tuple(EXPECTED_MEMBER_SHA256)


def _stream_dakshina_bn() -> dict[str, bytes]:
    extracted: dict[str, bytes] = {}
    found: set[str] = set()
    req = urllib.request.Request(TARBALL_URL, headers={"User-Agent": USER_AGENT})
    with (
        urllib.request.urlopen(req, timeout=120) as resp,
        tarfile.open(fileobj=resp, mode="r|") as tf,
    ):
        for member in tf:
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            for suffix in TARGET_SUFFIXES:
                if name.endswith(suffix):
                    if fh := tf.extractfile(member):
                        extracted[name] = fh.read()
                        found.add(suffix)
                    break
            if len(found) == len(TARGET_SUFFIXES):
                break
    if len(found) != len(TARGET_SUFFIXES):
        raise FileNotFoundError(f"Missing Dakshina members: {sorted(set(TARGET_SUFFIXES) - found)}")
    return extracted


def _extract_split(
    extracted: dict[str, bytes], split: str
) -> tuple[list[dict[str, str]], dict[str, int], list[dict[str, str]]]:
    def find(part: str) -> tuple[str, bytes]:
        suffix = f"bn/romanized/bn.romanized.rejoined.{split}.{part}.txt"
        matches = [(k, v) for k, v in extracted.items() if k.endswith(suffix)]
        if len(matches) != 1:
            raise KeyError(f"Expected 1 member ending with {suffix!r}, found {len(matches)}")
        return matches[0]

    nat_name, nat_blob = find("native")
    rom_name, rom_blob = find("roman")
    for part, name, blob in (("native", nat_name, nat_blob), ("roman", rom_name, rom_blob)):
        expected = EXPECTED_MEMBER_SHA256[f"bn/romanized/bn.romanized.rejoined.{split}.{part}.txt"]
        actual = hashlib.sha256(blob).hexdigest()
        if actual != expected:
            raise ValueError(f"{name}: sha256 {actual} != pinned {expected}")
    nat_lines, rom_lines = (
        nat_blob.decode("utf-8").splitlines(),
        rom_blob.decode("utf-8").splitlines(),
    )
    if len(nat_lines) != len(rom_lines):
        raise ValueError(
            f"Mismatched Dakshina {split} line counts: {len(nat_lines)} vs {len(rom_lines)}"
        )

    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, str]] = []
    stats = {"raw_rows": len(nat_lines), "skipped_script": 0, "skipped_duplicate": 0}
    for raw_bn, raw_bl in zip(nat_lines, rom_lines, strict=True):
        bn, bl = normalized(raw_bn), normalized(raw_bl)
        if not (bn and bl and BENGALI_LETTER_RE.search(bn) and LATIN_RE.search(bl)):
            stats["skipped_script"] += 1
        elif (bn, bl) in seen:
            stats["skipped_duplicate"] += 1
        else:
            seen.add((bn, bl))
            rows.append(
                {"id": f"dakshina-bn-{split}-{len(rows) + 1:04d}", "bn": bn, "banglish": bl}
            )

    inputs = [
        {"url": f"{TARBALL_URL}#{name}", "sha256": hashlib.sha256(blob).hexdigest()}
        for name, blob in ((nat_name, nat_blob), (rom_name, rom_blob))
    ]
    return rows, stats, inputs


def main() -> None:
    print(f"Streaming Bengali rejoined splits from {TARBALL_URL} ...")
    extracted = _stream_dakshina_bn()
    for split in ("dev", "test"):
        rows, stats, member_inputs = _extract_split(extracted, split)
        out_dir = DATA_SOURCES / f"dakshina-bn-{split}"
        pairs_meta = write_jsonl(out_dir / "pairs.jsonl", rows)
        write_manifest(
            out_dir / "manifest.json",
            {
                "source": f"Google Dakshina Bengali rejoined ({split})",
                "source_url": "https://github.com/google-research-datasets/dakshina",
                "license": "CC-BY-SA-4.0",
                "attribution": (
                    "Roark et al., Processing South Asian Languages Written in the Latin Script: "
                    "the Dakshina Dataset, LREC 2020."
                ),
                "use": (
                    "Human-romanized Wikipedia pairs for cross-script training."
                    if split == "dev"
                    else "Held-out evaluation only. Never train or distill."
                ),
                "split": split,
                "tarball_url": TARBALL_URL,
                "inputs": member_inputs,
                "filtering": stats,
                "files": {"pairs.jsonl": pairs_meta},
            },
        )
        print(f"Staged dakshina-bn-{split}: {pairs_meta['records']} pairs (stats={stats})")


if __name__ == "__main__":
    main()
