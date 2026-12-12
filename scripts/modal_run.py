"""Run repo commands on Modal GPUs against the shared ``bangla-embed`` volume.

The repo's ``scripts/``, ``src/`` and ``pyproject.toml`` are mounted at /root/repo;
``data``, ``checkpoints``, ``outputs`` and ``models`` there are symlinks into the volume
(mounted at /vol), and HF_HOME=/vol/hf. Commands run from /root/repo with ``bash -c``; the
volume is committed when the command ends, then the container exits.

Stage inputs once (upload, extract, verify hashes remotely)::

    modal run scripts/modal_run.py::sync

Run any command (``--gpu`` l4 | h100 | a100 | cpu); add ``--detach`` for long jobs::

    modal run --detach scripts/modal_run.py::run --gpu h100 \\
        --cmd 'python -m scripts.distill_student ...'

Frozen eval, then pull the report back::

    modal run scripts/modal_run.py::run --gpu l4 --cmd 'python -m scripts.benchmark_suite \\
        --suite full --model checkpoints/<name> --pooling mean --query-prefix "query: " \\
        --passage-prefix "passage: " --device cuda --dtype bf16 --max-length 512 \\
        --batch-size 256 --tag <tag> --wandb-project bangla-embeddings --wandb-group <exp>'
    modal volume get --force bangla-embed outputs/benchmarks/<tag>.json outputs/benchmarks/
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
import time
from pathlib import Path

import modal

APP_NAME = "bangla-embed"
VOLUME_NAME = "bangla-embed"
VOL = Path("/vol")
REPO = Path("/root/repo")
LINKED_DIRS = ("data", "checkpoints", "outputs", "models")
LOCAL_ROOT = Path(__file__).resolve().parent.parent
STAGE = "outputs/colab/clean-colab-02"
DEFAULT_MODEL = "bangla-embed-28k-compact-clean-colab-02"
# The installed default model is a copy of this checkpoint.
DEFAULT_MODEL_CHECKPOINT = "native-extended"
SCORED_MANIFEST = "data/prepared/hillclimb-colab-scored-02/manifest.json"
SCORED_MANIFEST_SHA256 = "b3f836be00bb6baa15c5ab37e07589ec033c99c2faa6f00be1cec7fb53c11ac8"
# Non-commercial, research-only sources never go to the training volume.
EXCLUDED_SOURCES = frozenset({"research-only"})
TIMEOUT = 24 * 60 * 60

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    # Same torch build as the Colab runs behind the frozen reference reports.
    .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install(
        "transformers==5.26.0",
        "banglatok==0.6.2",
        "safetensors",
        "numpy",
        "pyarrow",
        "tqdm",
        "wandb",
        "huggingface_hub",
    )
    # bench_latency records `uptime`; debian-slim lacks procps.
    .apt_install("procps", "util-linux")
    .env({"HF_HOME": str(VOL / "hf"), "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(REPO)})
    .run_commands(
        f"mkdir -p {REPO}",
        *(f"ln -s {VOL / name} {REPO / name}" for name in LINKED_DIRS),
    )
    .add_local_dir(LOCAL_ROOT / "scripts", str(REPO / "scripts"), ignore=["**/__pycache__"])
    .add_local_dir(LOCAL_ROOT / "src", str(REPO / "src"), ignore=["**/__pycache__"])
    .add_local_file(LOCAL_ROOT / "pyproject.toml", str(REPO / "pyproject.toml"))
)
app = modal.App(APP_NAME, image=image)
runtime = {
    "volumes": {str(VOL): volume},
    "secrets": [
        modal.Secret.from_name("bangla-wandb"),
        modal.Secret.from_name("huggingface-secret"),
    ],
    "timeout": TIMEOUT,
}
gpu_runtime = runtime | {"cpu": 8.0, "memory": 32768}


def _run(command: str, gpu: str) -> None:
    for name in (*LINKED_DIRS, "hf"):
        (VOL / name).mkdir(parents=True, exist_ok=True)
    if gpu != "cpu":
        subprocess.run(["nvidia-smi", "-L"], check=True)
    print(f"$ {command}", flush=True)
    start = time.monotonic()
    try:
        code = subprocess.run(["bash", "-euo", "pipefail", "-c", command], cwd=REPO).returncode
    finally:
        volume.commit()
    print(f"[modal_run] gpu={gpu} exit={code} minutes={(time.monotonic() - start) / 60:.2f}")
    if code:
        raise RuntimeError(f"command exited with status {code}")


@app.function(gpu="L4", **gpu_runtime)
def run_l4(command: str) -> None:
    _run(command, "l4")


@app.function(gpu="H100", **gpu_runtime)
def run_h100(command: str) -> None:
    _run(command, "h100")


@app.function(gpu="A100-80GB", **gpu_runtime)
def run_a100(command: str) -> None:
    _run(command, "a100")


@app.function(cpu=4.0, memory=16384, **runtime)
def run_cpu(command: str) -> None:
    _run(command, "cpu")


RUNNERS = {"l4": run_l4, "h100": run_h100, "a100": run_a100, "cpu": run_cpu}


@app.local_entrypoint()
def run(cmd: str, gpu: str = "l4") -> None:
    if gpu not in RUNNERS:
        raise SystemExit(f"--gpu must be one of {sorted(RUNNERS)}")
    RUNNERS[gpu].remote(cmd)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_dir(directory: Path, expected: dict[str, str]) -> None:
    actual = {p.name: _sha256(p) for p in sorted(directory.iterdir()) if p.is_file()}
    if actual != expected:
        raise ValueError(f"{directory}: file hashes {actual} != expected {expected}")
    print(f"verified {directory} ({len(actual)} files)")


def _extract(archive: Path) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(VOL, filter="data")
    print(f"extracted {archive.name}")


@app.function(cpu=4.0, memory=8192, **runtime)
def prepare() -> None:
    """Extract staged archives into /vol and verify them against the recorded hashes."""
    stage = VOL / STAGE
    _extract(stage / "audited-scored.tar.gz")
    if (digest := _sha256(VOL / SCORED_MANIFEST)) != SCORED_MANIFEST_SHA256:
        raise ValueError(f"scored manifest sha256 {digest} != {SCORED_MANIFEST_SHA256}")
    for line in (stage / "scored.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if _sha256(VOL / name) != digest:
            raise ValueError(f"{name}: sha256 mismatch")
    print(f"verified scored data (manifest {SCORED_MANIFEST_SHA256})")
    for archive in sorted(stage.glob("student-clean-*.tar.gz")):
        _extract(archive)
        name = archive.name.removeprefix("student-clean-").removesuffix(".tar.gz")
        expected = json.loads((stage / f"{name}-checkpoint.json").read_text())
        verified = json.loads((stage / f"{name}-checkpoint-verified.json").read_text())
        if expected != verified:
            raise ValueError(f"{name}: archived and locally verified hashes differ")
        _verify_dir(VOL / "checkpoints" / f"student-clean-{name}", expected)
    expected = json.loads((stage / f"{DEFAULT_MODEL_CHECKPOINT}-checkpoint.json").read_text())
    _verify_dir(VOL / "models" / DEFAULT_MODEL, expected)
    volume.commit()


@app.local_entrypoint()
def sync(upload: bool = True) -> None:
    """Upload eval/training inputs and checkpoint archives, then extract and verify remotely."""
    if upload:
        stage = LOCAL_ROOT / STAGE
        with volume.batch_upload(force=True) as batch:
            for source in sorted((LOCAL_ROOT / "data" / "sources").iterdir()):
                if source.is_dir() and source.name not in EXCLUDED_SOURCES:
                    batch.put_directory(source, f"/data/sources/{source.name}")
            for name in ("data/prepared/wands_split", "data/eval_synthetic"):
                batch.put_directory(LOCAL_ROOT / name, f"/{name}")
            for path in (
                stage / "audited-scored.tar.gz",
                *stage.glob("student-clean-*.tar.gz"),
                *stage.glob("*-checkpoint-verified.json"),
            ):
                batch.put_file(path, f"/{STAGE}/{path.name}")
            batch.put_directory(LOCAL_ROOT / "models" / DEFAULT_MODEL, f"/models/{DEFAULT_MODEL}")
        print("upload complete")
    prepare.remote()
