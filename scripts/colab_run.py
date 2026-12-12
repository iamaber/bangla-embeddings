"""Run repo commands on a Google Colab GPU VM; the Colab counterpart of ``modal_run.py``.

Transport is ``colab ssh -s SESSION -- CMD`` (short calls, retried on drops). Files move as a
deterministic ``.tar.gz`` split into 7.5 MiB parts, each verified by sha256 on arrival; the whole
archive is verified again before extraction. On the VM the repo lives at
/content/bangla-embeddings (``data``, ``checkpoints``, ``outputs`` mirror the local repo), the
environment at /content/venv (same pins as the Modal image), HF_HOME=/content/hf, and jobs write
/content/jobs/JOB.{log,pid,exit}.

Bring a session up (create, push the eval/training bundle, install the pinned env; idempotent)::

    python scripts/colab_run.py up --session bnc-1 --gpu l4

Push extra files or directories (paths relative to the repo root)::

    python scripts/colab_run.py push --session bnc-1 checkpoints/student-x

Run a command detached in the repo dir with W&B env set, then follow it::

    python scripts/colab_run.py start --session bnc-1 --name eval-x --cmd 'python -m \\
        scripts.benchmark_suite --suite full --model checkpoints/student-x --pooling mean \\
        --query-prefix "query: " --passage-prefix "passage: " --device cuda --dtype bf16 \\
        --max-length 512 --batch-size 256 --tag x --wandb-project bangla-embeddings'
    python scripts/colab_run.py wait --session bnc-1 --name eval-x
    python scripts/colab_run.py status --session bnc-1 --name eval-x

Pull results back (lands at LOCAL_DIR/<basename>), then stop the VM::

    python scripts/colab_run.py pull --session bnc-1 outputs/benchmarks/x.json outputs/benchmarks
    python scripts/colab_run.py down --session bnc-1
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import netrc
import os
import re
import secrets
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from urllib.parse import urlparse

COLAB = Path.home() / ".local" / "bin" / "colab"
LOCAL_ROOT = Path(__file__).resolve().parent.parent
REPO = "/content/bangla-embeddings"
XFER = "/content/xfer"
JOBS = "/content/jobs"
VENV = "/content/venv"
HF_HOME = "/content/hf"
ENV_RECORD = "/content/env.json"
SETUP_JOB = "_setup"
CHUNK_BYTES = 7_864_320  # 7.5 MiB: `colab` transfers stay reliable below ~8 MiB.
GPUS = ("h100", "a100", "g4", "l4", "t4")

# Same pins as the Modal image in scripts/modal_run.py.
PYTHON = "3.12"
TORCH = "torch==2.14.1"
TORCH_INDEX = "https://download.pytorch.org/whl/{}"
PACKAGES = (
    "transformers==5.26.0",
    "banglatok==0.6.2",
    "safetensors",
    "numpy",
    "pyarrow",
    "tqdm",
    "wandb",
    "huggingface_hub",
)
# Torch CUDA builds, newest first, with the driver CUDA major version each needs (CUDA minor
# version compatibility lets any 12.x driver run cu12x wheels; setup verifies a GPU op anyway).
TORCH_BUILDS = (("cu130", 13), ("cu129", 12), ("cu128", 12), ("cu126", 12))

BUNDLE = (
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "src",
    "scripts",
    "data/eval_synthetic",
    "data/prepared/hillclimb-modal-03",
    # Read by `benchmark_suite --suite full`: data/sources/<source> and the WANDS holdout.
    "data/sources/miracl-bn-corpus",
    "data/sources/miracl-bn-dev",
    "data/sources/belebele-bn",
    "data/sources/indicqa-bn-eval",
    "data/sources/banglatlit-bn-test",
    "data/sources/dakshina-bn-test",
    "data/sources/wands-en",
    # Read by the leakage check in `hillclimb.sh train` (check_leakage.RETRIEVAL_EVAL_SOURCES).
    "data/sources/mrtydi-bn-test",
)
OPTIONAL_BUNDLE = ("data/prepared/wands_split",)
SKIPPED_NAMES = frozenset({"__pycache__", ".DS_Store", ".pytest_cache", ".ruff_cache"})

DEFAULT_WANDB_HOST = "api.wandb.ai"
JOB_ENV = {
    "HF_HOME": HF_HOME,
    "PYTHONPATH": REPO,
    "PYTHONUNBUFFERED": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
JOB_EXISTS = 3


class RemoteError(RuntimeError):
    pass


def say(message: str) -> None:
    print(f"[colab_run {time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- pure helpers


def torch_indexes(cuda_version: tuple[int, int]) -> list[str]:
    """Torch wheel indexes the driver can run, preferring the Modal image's cu130 build."""
    return [name for name, major in TORCH_BUILDS if cuda_version[0] >= major]


def parse_cuda_version(nvidia_smi: str) -> tuple[int, int]:
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", nvidia_smi)
    if match is None:
        raise RemoteError("nvidia-smi did not report a CUDA version")
    return int(match[1]), int(match[2])


def iter_files(root: Path, paths: Sequence[str]) -> Iterator[str]:
    """Repo-relative POSIX paths of every file under ``paths``, sorted, caches skipped."""
    found: set[str] = set()
    for rel in paths:
        path = root / rel
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_file():
            found.add(path.relative_to(root).as_posix())
            continue
        for dirpath, dirnames, filenames in os.walk(path, followlinks=True):
            dirnames[:] = [name for name in dirnames if name not in SKIPPED_NAMES]
            for name in filenames:
                if name not in SKIPPED_NAMES and not name.endswith(".pyc"):
                    found.add((Path(dirpath) / name).relative_to(root).as_posix())
    yield from sorted(found)


def write_archive(root: Path, paths: Sequence[str], dest: Path) -> int:
    """Write a byte-reproducible tar.gz of ``paths`` (fixed mtimes/owners); return file count."""
    count = 0
    with (
        dest.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as packed,
        tarfile.open(fileobj=packed, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        for rel in iter_files(root, paths):
            source = root / rel
            info = tarfile.TarInfo(rel)
            stat = source.stat()
            info.size = stat.st_size
            info.mode = stat.st_mode & 0o755
            with source.open("rb") as stream:
                tar.addfile(info, stream)
            count += 1
    return count


def plan_parts(archive: Path) -> tuple[str, list[tuple[str, int, int, str]]]:
    """Archive sha256 and its parts as (name, offset, size, sha256)."""
    whole = hashlib.sha256()
    parts = []
    with archive.open("rb") as stream:
        for index in itertools.count():
            data = stream.read(CHUNK_BYTES)
            if not data:
                break
            whole.update(data)
            name = f"part-{index:04d}"
            parts.append((name, index * CHUNK_BYTES, len(data), hashlib.sha256(data).hexdigest()))
    return whole.hexdigest(), parts


def parse_sha_listing(text: str) -> dict[str, str]:
    """``sha256sum`` output -> {basename: digest}."""
    rows = {}
    for line in text.splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) == 2 and re.fullmatch(r"[0-9a-f]{64}", fields[0]):
            rows[fields[1].lstrip("*").rsplit("/", 1)[-1]] = fields[0]
    return rows


def remote_path(path: str) -> str:
    return path if path.startswith("/") else f"{REPO}/{path}"


def wandb_env(
    netrc_path: Path | None = None, *, environ: dict[str, str] | None = None
) -> dict[str, str]:
    """Job environment, forwarding optional W&B and Hugging Face credentials (never printed)."""
    source_env = os.environ if environ is None else environ
    env = dict(JOB_ENV)
    for key in ("WANDB_BASE_URL", "WANDB_ENTITY", "WANDB_PROJECT", "WANDB_API_KEY"):
        if value := source_env.get(key):
            env[key] = value
    if "WANDB_API_KEY" not in env:
        host = urlparse(env.get("WANDB_BASE_URL", "")).hostname or DEFAULT_WANDB_HOST
        try:
            auth = netrc.netrc(netrc_path).authenticators(host)
        except (FileNotFoundError, netrc.NetrcParseError):
            auth = None
        if auth is not None and auth[2]:
            env["WANDB_API_KEY"] = auth[2]
    if "HF_TOKEN" in source_env and source_env["HF_TOKEN"]:
        env["HF_TOKEN"] = source_env["HF_TOKEN"]
    else:
        token = Path.home() / ".cache" / "huggingface" / "token"
        if token.is_file() and token.read_text().strip():
            env["HF_TOKEN"] = token.read_text().strip()
    return env


# ---------------------------------------------------------------- colab transport


def colab(*args: str, timeout: float = 120, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(COLAB), *args],
        stdin=subprocess.DEVNULL,
        capture_output=capture,
        text=True,
        timeout=timeout,
    )


def session_alive(session: str) -> bool:
    listing = colab("sessions", timeout=60)
    return listing.returncode == 0 and f"[{session}]" in listing.stdout


def ssh_once(
    session: str, script: str, *, data: bytes | None = None, timeout: float = 120
) -> subprocess.CompletedProcess:
    command = shlex.join(["bash", "-euo", "pipefail", "-c", script])
    return subprocess.run(
        [str(COLAB), "ssh", "-s", session, "--", command],
        input=data if data is not None else b"",
        capture_output=True,
        timeout=timeout,
    )


def ssh(
    session: str,
    script: str,
    *,
    data: bytes | None = None,
    timeout: float = 120,
    attempts: int = 4,
    ok: Sequence[int] = (0,),
) -> subprocess.CompletedProcess:
    """Run an idempotent remote bash script; retry WebSocket drops and timeouts."""
    for attempt in range(1, attempts + 1):
        try:
            result = ssh_once(session, script, data=data, timeout=timeout)
        except subprocess.TimeoutExpired:
            problem = f"timed out after {timeout:.0f}s"
        else:
            if result.returncode in ok:
                return result
            stderr = result.stderr.decode(errors="replace").strip()
            problem = f"exit {result.returncode}: {stderr[-2000:]}"
        if attempt == attempts:
            raise RemoteError(f"remote command failed ({problem})")
        say(f"ssh attempt {attempt}/{attempts} failed ({problem.splitlines()[0]}); retrying")
        time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def ssh_text(session: str, script: str, **kwargs) -> str:
    return ssh(session, script, **kwargs).stdout.decode()


# ---------------------------------------------------------------- transfers


def send_archive(session: str, archive: Path, label: str) -> None:
    """Upload ``archive`` in verified parts and extract it into the remote repo (idempotent)."""
    started = time.monotonic()
    digest, parts = plan_parts(archive)
    stage = f"{XFER}/{digest}"
    marker = f"{XFER}/{digest}.extracted"
    size_mib = archive.stat().st_size / 2**20
    listing = ssh_text(
        session,
        f"mkdir -p {stage}; if [ -e {marker} ]; then echo EXTRACTED; exit 0; fi; "
        f"cd {stage}; sha256sum part-* 2>/dev/null || true",
    )
    if listing.startswith("EXTRACTED"):
        say(f"{label}: archive {digest[:12]} already extracted; skipping")
        return
    have = parse_sha_listing(listing)
    todo = [part for part in parts if have.get(part[0]) != part[3]]
    say(
        f"{label}: {size_mib:.1f} MiB in {len(parts)} parts, "
        f"{len(parts) - len(todo)} already verified on VM"
    )
    with archive.open("rb") as stream:
        for done, (name, offset, size, sha) in enumerate(todo, 1):
            stream.seek(offset)
            data = stream.read(size)
            tick = time.monotonic()
            for attempt in range(1, 5):
                got = parse_sha_listing(
                    ssh_text(
                        session,
                        f"cat > {stage}/.{name}; mv -f {stage}/.{name} {stage}/{name}; "
                        f"sha256sum {stage}/{name}",
                        data=data,
                        timeout=300,
                    )
                ).get(name)
                if got == sha:
                    break
                if attempt == 4:
                    raise RemoteError(f"{name}: sha256 mismatch after {attempt} uploads")
                say(f"{name}: sha256 mismatch; resending")
            seconds = time.monotonic() - tick
            say(f"  {name} {done}/{len(todo)} ({size / 2**20:.1f} MiB, {seconds:.1f}s)")
    uploaded = time.monotonic()
    ssh(
        session,
        f"cd {stage}; test $(ls part-* | wc -l) -eq {len(parts)}; "
        f"cat part-* > ../{digest}.tar.gz; "
        f"echo '{digest}  ../{digest}.tar.gz' | sha256sum -c --quiet -; "
        f"mkdir -p {REPO}; tar -xzf ../{digest}.tar.gz -C {REPO}; "
        f"rm -rf {stage} ../{digest}.tar.gz; touch {marker}",
        timeout=900,
        attempts=2,
    )
    say(
        f"{label}: upload {uploaded - started:.1f}s, verify+extract "
        f"{time.monotonic() - uploaded:.1f}s"
    )


def push_paths(session: str, paths: Sequence[str], label: str) -> None:
    rels = []
    for path in paths:
        resolved = (LOCAL_ROOT / path).resolve()
        if not resolved.is_relative_to(LOCAL_ROOT):
            raise SystemExit(f"{path}: must be inside {LOCAL_ROOT}")
        rels.append(resolved.relative_to(LOCAL_ROOT).as_posix())
    with tempfile.TemporaryDirectory(prefix="colab-run-") as tmp:
        archive = Path(tmp) / "bundle.tar.gz"
        tick = time.monotonic()
        count = write_archive(LOCAL_ROOT, rels, archive)
        say(f"{label}: packed {count} files in {time.monotonic() - tick:.1f}s")
        send_archive(session, archive, label)


def pull(session: str, source: str, local_dir: Path) -> Path:
    """Download ``source`` (file or dir) to ``local_dir/<basename>`` in verified parts."""
    started = time.monotonic()
    path = remote_path(source.rstrip("/"))
    parent, base = path.rsplit("/", 1)
    stage = f"{XFER}/pull-{hashlib.sha256(path.encode()).hexdigest()[:16]}"
    listing = ssh_text(
        session,
        f"rm -rf {stage}; mkdir -p {stage}; cd {stage}; "
        f"tar --sort=name -C {shlex.quote(parent)} -cf - {shlex.quote(base)} | gzip -n -1 "
        f"> archive.tar.gz; split -b {CHUNK_BYTES} -d -a 4 archive.tar.gz part-; "
        f"sha256sum archive.tar.gz part-*",
        timeout=900,
        attempts=2,
    )
    rows = parse_sha_listing(listing)
    digest = rows.pop("archive.tar.gz")
    local_dir.mkdir(parents=True, exist_ok=True)
    staging = local_dir / f".colab-pull-{digest[:16]}"
    staging.mkdir(exist_ok=True)
    names = sorted(rows)
    for done, name in enumerate(names, 1):
        target = staging / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == rows[name]:
            continue
        for attempt in range(1, 5):
            data = ssh(session, f"cat {stage}/{name}", timeout=300).stdout
            if hashlib.sha256(data).hexdigest() == rows[name]:
                target.write_bytes(data)
                break
            if attempt == 4:
                raise RemoteError(f"{name}: sha256 mismatch after {attempt} downloads")
            say(f"{name}: sha256 mismatch; refetching")
        say(f"  {name} {done}/{len(names)}")
    archive = staging / "archive.tar.gz"
    whole = hashlib.sha256()
    with archive.open("wb") as out:
        for name in names:
            data = (staging / name).read_bytes()
            whole.update(data)
            out.write(data)
    if whole.hexdigest() != digest:
        raise RemoteError(f"{source}: archive sha256 mismatch")
    with tarfile.open(archive) as tar:
        tar.extractall(local_dir, filter="data")
    for item in staging.iterdir():
        item.unlink()
    staging.rmdir()
    ssh(session, f"rm -rf {stage}")
    say(f"pulled {source} -> {local_dir / base} ({time.monotonic() - started:.1f}s)")
    return local_dir / base


# ---------------------------------------------------------------- jobs


def job_paths(name: str) -> dict[str, str]:
    if not re.fullmatch(r"[\w.-]+", name):
        raise SystemExit("--name must be letters, numbers, _, -, .")
    return {kind: f"{JOBS}/{name}.{kind}" for kind in ("log", "pid", "exit", "nonce")}


def write_job_env(session: str) -> None:
    body = "".join(f"{key}={shlex.quote(value)}\n" for key, value in wandb_env().items())
    ssh(
        session,
        f"umask 077; mkdir -p {JOBS}; cat > {JOBS}/.env.tmp; mv -f {JOBS}/.env.tmp {JOBS}/.env",
        data=body.encode(),
    )


def start(session: str, name: str, command: str) -> None:
    """Launch ``command`` detached (own session, survives ssh drops) in the remote repo dir.

    A job that already succeeded or is still running is kept; a failed or dead one is relaunched.
    """
    paths = job_paths(name)
    previous = status_word(session, name)
    if previous in ("exit=0", "running"):
        say(f"job {name} on {session} is {previous}; not relaunching")
        return
    if previous != "missing":
        ssh(session, f"rm -f {paths['pid']} {paths['exit']} {paths['nonce']}")
    write_job_env(session)
    capsule = (
        f"set -a; . {JOBS}/.env; set +a; export PATH={VENV}/bin:$PATH; "
        f'echo "[colab_run] job={name} start=$(date -u +%FT%TZ)"; '
        f"bash -euo pipefail -c {shlex.quote(command)}; rc=$?; "
        f'echo "[colab_run] job={name} exit=$rc seconds=$SECONDS"; '
        f"echo $rc > {paths['exit']}.tmp; mv {paths['exit']}.tmp {paths['exit']}"
    )
    nonce = secrets.token_hex(8)
    result = ssh(
        session,
        f"mkdir -p {JOBS} {REPO}; "
        f"if [ -e {paths['pid']} ]; then cat {paths['nonce']}; exit {JOB_EXISTS}; fi; "
        f"echo {nonce} > {paths['nonce']}; cd {REPO}; "
        f"nohup setsid bash -c {shlex.quote(capsule)} </dev/null >{paths['log']} 2>&1 & "
        f"echo $! > {paths['pid']}",
        ok=(0, JOB_EXISTS),
    )
    if result.returncode == JOB_EXISTS and result.stdout.decode().strip() != nonce:
        raise SystemExit(f"job {name} already exists on {session}; use status/wait")
    say(f"started job {name} on {session}")


def state_script(name: str) -> str:
    paths = job_paths(name)
    return (
        f"if [ -e {paths['exit']} ]; then echo exit=$(cat {paths['exit']}); "
        f"elif [ ! -e {paths['pid']} ]; then echo missing; "
        f"elif kill -0 $(cat {paths['pid']}) 2>/dev/null; then echo running; "
        f"else echo died; fi"
    )


def status(session: str, name: str, lines: int) -> str:
    paths = job_paths(name)
    out = ssh_text(
        session, f"{state_script(name)}; tail -n {lines} {paths['log']} 2>/dev/null || true"
    )
    state, _, log = out.partition("\n")
    print(f"state: {state}")
    sys.stdout.write(log)
    return state


def keepalive_cell(name: str) -> str:
    """Kernel code that blocks while job ``name`` runs; Colab prunes VMs whose kernel stays idle."""
    paths = job_paths(name)
    return (
        "import os, time\n"
        f"while os.path.exists({paths['pid']!r}) and not os.path.exists({paths['exit']!r}):\n"
        "    time.sleep(60)\n"
        "    print('.', end='', flush=True)\n"
    )


def keep_kernel_busy(session: str, name: str) -> tuple[subprocess.Popen, Path]:
    with tempfile.NamedTemporaryFile(
        mode="w",
        prefix=f"colab-keepalive-{session}-{name}-",
        suffix=".py",
        delete=False,
        encoding="utf-8",
    ) as handle:
        handle.write(keepalive_cell(name))
        cell = Path(handle.name)
    proc = subprocess.Popen(
        [str(COLAB), "exec", "-s", session, "--timeout", "0", "-f", str(cell)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc, cell


def wait(session: str, name: str, interval: float) -> int:
    """Stream the job log until it exits; survives WebSocket drops. Return the job's exit code.

    While waiting, a kernel cell blocks on the job so Colab sees the session as busy;
    the cell is resubmitted whenever its client connection ends.
    """
    paths = job_paths(name)
    offset = 0
    failures = 0
    window = 1 << 18
    keeper: subprocess.Popen | None = None
    keeper_cell: Path | None = None
    try:
        while True:
            if keeper is None or keeper.poll() is not None:
                if keeper_cell is not None:
                    keeper_cell.unlink(missing_ok=True)
                keeper, keeper_cell = keep_kernel_busy(session, name)
            try:
                result = ssh_once(
                    session,
                    f"{state_script(name)}; "
                    f"tail -c +{offset + 1} {paths['log']} 2>/dev/null | head -c {window} || true",
                    timeout=90,
                )
                if result.returncode != 0:
                    raise RemoteError(result.stderr.decode(errors="replace").strip()[-500:])
            except (subprocess.TimeoutExpired, RemoteError) as exc:
                failures += 1
                if failures >= 3 and not session_alive(session):
                    raise SystemExit(f"session {session} is gone") from exc
                say(f"poll failed ({failures}); retrying")
                time.sleep(min(60, 5 * failures))
                continue
            failures = 0
            state, _, chunk = result.stdout.partition(b"\n")
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
            offset += len(chunk)
            text = state.decode().strip()
            if len(chunk) == window:
                continue
            if text.startswith("exit="):
                return int(text.removeprefix("exit="))
            if text in {"missing", "died"}:
                say(f"job {name} is {text}")
                return 1
            time.sleep(interval)
    finally:
        if keeper is not None and keeper.poll() is None:
            keeper.terminate()
        if keeper_cell is not None:
            keeper_cell.unlink(missing_ok=True)


# ---------------------------------------------------------------- session lifecycle


def ensure_session(session: str, gpu: str, high_mem: bool) -> None:
    if session_alive(session):
        say(f"session {session} is live")
        return
    tick = time.monotonic()
    args = ["new", "-s", session, "--gpu", gpu.upper(), *(["--high-mem"] if high_mem else [])]
    result = colab(*args, timeout=600, capture=False)
    if result.returncode != 0 or not session_alive(session):
        raise SystemExit(f"could not create {session} on {gpu}; try another --gpu")
    say(f"created {session} ({gpu}) in {time.monotonic() - tick:.1f}s")


def setup_script(indexes: Sequence[str]) -> str:
    """Remote bash that builds /content/venv with the Modal pins and records versions."""
    candidates = " ".join(indexes)
    packages = shlex.join(PACKAGES)
    record = f"""
import json, platform, subprocess, sys
import banglatok, torch, transformers
assert torch.cuda.is_available(), "torch cannot see the GPU"
torch.ones(8, device="cuda").sum().item()
smi = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True, check=True,
).stdout.strip()
env = {{
    "gpu": smi,
    "nvidia_smi_cuda": sys.argv[2],
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "torch_index": sys.argv[1],
    "transformers": transformers.__version__,
    "banglatok": banglatok.__version__,
    "python": platform.python_version(),
}}
with open("{ENV_RECORD}.tmp", "w") as out:
    json.dump(env, out, indent=2)
print(json.dumps(env))
"""
    return f"""
cuda=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | cut -d' ' -f3)
nvidia-smi
command -v uv >/dev/null || python3 -m pip install -q uv
uv venv --allow-existing --python {PYTHON} {VENV}
picked=""
for idx in {candidates}; do
  if uv pip install --python {VENV}/bin/python {TORCH} --index-url {TORCH_INDEX.format("$idx")} \\
     && {VENV}/bin/python -c 'import torch; torch.ones(1, device="cuda")'; then
    picked=$idx; break
  fi
  echo "torch build $idx unusable on this driver; trying the next one"
done
test -n "$picked"
uv pip install --python {VENV}/bin/python {packages}
{VENV}/bin/python - "$picked" "$cuda" <<'PY'
{record.strip()}
PY
{VENV}/bin/python scripts/verify_tokenizer.py
mv -f {ENV_RECORD}.tmp {ENV_RECORD}
"""


def install_env(session: str) -> None:
    record = ssh_text(session, f"cat {ENV_RECORD} 2>/dev/null || true").strip()
    if record:
        say(f"environment already installed: {' '.join(record.split())}")
        return
    indexes = torch_indexes(parse_cuda_version(ssh_text(session, "nvidia-smi")))
    if not indexes:
        raise SystemExit("driver too old for any torch 2.14.1 CUDA build")
    say(f"driver supports torch builds {indexes}; installing {VENV}")
    # No env record means a finished setup job did not complete the install; rerun it.
    if status_word(session, SETUP_JOB) == "exit=0":
        paths = job_paths(SETUP_JOB)
        ssh(session, f"rm -f {paths['pid']} {paths['exit']} {paths['nonce']}")
    start(session, SETUP_JOB, setup_script(indexes))
    tick = time.monotonic()
    code = wait(session, SETUP_JOB, interval=10)
    if code:
        raise SystemExit(f"environment install failed (exit {code})")
    say(f"environment installed in {time.monotonic() - tick:.1f}s")


def status_word(session: str, name: str) -> str:
    return ssh_text(session, state_script(name)).strip()


def bundle_paths() -> list[str]:
    return [*BUNDLE, *(rel for rel in OPTIONAL_BUNDLE if (LOCAL_ROOT / rel).exists())]


def up(session: str, gpu: str, high_mem: bool) -> None:
    started = time.monotonic()
    ensure_session(session, gpu, high_mem)
    push_paths(session, bundle_paths(), "bundle")
    install_env(session)
    say(f"session {session} ready in {time.monotonic() - started:.1f}s")


def down(session: str) -> None:
    if session_alive(session):
        colab("stop", "-s", session, timeout=120, capture=False)
    if session_alive(session):
        raise SystemExit(f"{session} is still listed by `colab sessions`")
    say(f"stopped {session}")


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--session", required=True)
        return sub

    sub = command("up", "create the session, push the bundle, install the pinned env")
    sub.add_argument("--gpu", choices=GPUS, required=True)
    sub.add_argument("--high-mem", action="store_true")
    sub = command("push", "push repo files/dirs in verified chunks")
    sub.add_argument("paths", nargs="+")
    sub = command("start", "run a command detached in the remote repo dir")
    sub.add_argument("--name", required=True)
    sub.add_argument("--cmd", required=True)
    for name, text in (("status", "job state and log tail"), ("tail", "job log tail")):
        sub = command(name, text)
        sub.add_argument("--name", required=True)
        sub.add_argument("-n", "--lines", type=int, default=40 if name == "status" else 100)
    sub = command("wait", "follow a job until it exits; exits with its status")
    sub.add_argument("--name", required=True)
    sub.add_argument("--interval", type=float, default=30.0)
    sub = command("pull", "download a remote file/dir into LOCAL_DIR")
    sub.add_argument("remote_path")
    sub.add_argument("local_dir", type=Path)
    command("down", "stop the session")
    args = parser.parse_args(argv)

    if args.command == "up":
        up(args.session, args.gpu, args.high_mem)
    elif args.command == "push":
        push_paths(args.session, args.paths, "push")
    elif args.command == "start":
        start(args.session, args.name, args.cmd)
    elif args.command == "status":
        status(args.session, args.name, args.lines)
    elif args.command == "tail":
        log = job_paths(args.name)["log"]
        sys.stdout.write(ssh_text(args.session, f"tail -n {args.lines} {log} 2>&1 || true"))
    elif args.command == "wait":
        raise SystemExit(wait(args.session, args.name, args.interval))
    elif args.command == "pull":
        pull(args.session, args.remote_path, args.local_dir)
    elif args.command == "down":
        down(args.session)


if __name__ == "__main__":
    main()
