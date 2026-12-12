"""Tests for the Colab harness's pure transfer and environment-selection logic."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

import pytest

from scripts import colab_run


def _tree(root: Path) -> None:
    (root / "pkg" / "__pycache__").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("print('a')\n")
    (root / "pkg" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"\0")
    (root / "pkg" / "b.bin").write_bytes(bytes(range(256)) * 64)
    (root / "top.txt").write_text("top\n")


def test_archive_is_reproducible_and_round_trips(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _tree(root)
    first, second = tmp_path / "one.tar.gz", tmp_path / "two.tar.gz"
    assert colab_run.write_archive(root, ["pkg", "top.txt"], first) == 3
    # Touching files must not change the bytes, or rerunning `up` would re-upload every part.
    for path in (root / "pkg" / "a.py", root / "top.txt"):
        path.touch()
    colab_run.write_archive(root, ["top.txt", "pkg"], second)
    assert first.read_bytes() == second.read_bytes()

    out = tmp_path / "out"
    with tarfile.open(first) as tar:
        tar.extractall(out, filter="data")
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "pkg/a.py",
        "pkg/b.bin",
        "top.txt",
    ]
    assert (out / "pkg" / "b.bin").read_bytes() == (root / "pkg" / "b.bin").read_bytes()


def test_parts_cover_archive_and_resume_skips_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(colab_run, "CHUNK_BYTES", 1000)
    archive = tmp_path / "a.bin"
    archive.write_bytes(bytes(range(256)) * 10)
    digest, parts = colab_run.plan_parts(archive)
    data = archive.read_bytes()
    assert digest == hashlib.sha256(data).hexdigest()
    assert [(name, size) for name, _, size, _ in parts] == [
        ("part-0000", 1000),
        ("part-0001", 1000),
        ("part-0002", 560),
    ]
    assert b"".join(data[off : off + size] for _, off, size, _ in parts) == data

    listing = (
        f"{parts[0][3]}  /content/xfer/x/part-0000\n"
        f"{'0' * 64}  /content/xfer/x/part-0001\n"  # corrupt part on the VM
        "sha256sum: part-0002: No such file or directory\n"
    )
    have = colab_run.parse_sha_listing(listing)
    assert [name for name, *_, sha in parts if have.get(name) != sha] == ["part-0001", "part-0002"]


@pytest.mark.parametrize(
    ("smi", "expected"),
    [
        ("| Driver 580.82.07  CUDA Version: 13.0 |", ["cu130", "cu129", "cu128", "cu126"]),
        ("| Driver 550.54.15  CUDA Version: 12.4 |", ["cu129", "cu128", "cu126"]),
        ("| Driver 520.61.05  CUDA Version: 11.8 |", []),
    ],
)
def test_torch_build_follows_driver_cuda(smi: str, expected: list[str]) -> None:
    assert colab_run.torch_indexes(colab_run.parse_cuda_version(smi)) == expected


def test_wandb_env_is_optional_and_respects_base_url(tmp_path: Path) -> None:
    missing_netrc = tmp_path / "no-such-netrc"
    env = colab_run.wandb_env(missing_netrc, environ={})
    assert "WANDB_API_KEY" not in env
    assert "WANDB_ENTITY" not in env
    assert env["PYTHONPATH"] == colab_run.REPO

    custom_netrc = tmp_path / ".netrc"
    custom_netrc.write_text("machine wandb.example.test login user password secret-key\n")
    custom_netrc.chmod(0o600)
    env = colab_run.wandb_env(
        custom_netrc,
        environ={
            "WANDB_BASE_URL": "https://wandb.example.test",
            "WANDB_ENTITY": "team-x",
            "WANDB_PROJECT": "proj-x",
        },
    )
    assert env["WANDB_API_KEY"] == "secret-key"
    assert env["WANDB_ENTITY"] == "team-x"
    assert env["WANDB_PROJECT"] == "proj-x"

    override = colab_run.wandb_env(missing_netrc, environ={"WANDB_API_KEY": "explicit-key"})
    assert override["WANDB_API_KEY"] == "explicit-key"
