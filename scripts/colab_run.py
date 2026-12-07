#!/usr/bin/env python3
"""Run retrieval and training commands on a Colab GPU through the installed CLI."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import uuid
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.common import sha256_file  # noqa: E402

DEFAULT_COLAB = Path("/Users/abir/.local/bin/colab")
CHUNK_BYTES = 8 * 1024 * 1024
SKIP_DIRS = {".git", ".venv", "__pycache__"}


def _repo_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise argparse.ArgumentTypeError(f"expected repo-relative path without traversal: {value}")
    return path


def _argv_json(value: str) -> list[str]:
    try:
        result = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid trainer argument JSON: {exc.msg}") from exc
    if not isinstance(result, list) or any(not isinstance(part, str) for part in result):
        raise argparse.ArgumentTypeError("trainer args must be a JSON array of strings")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", nargs="?", choices=("step1", "step2", "step3"), default="step1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--colab-bin", type=Path, default=DEFAULT_COLAB)
    parser.add_argument("--gpu", choices=("T4", "L4", "G4", "H100", "A100"), default="T4")
    parser.add_argument("--run-name")
    parser.add_argument("--include", action="append", type=_repo_path, default=[])
    parser.add_argument("--fetch", action="append", type=_repo_path, default=[])
    parser.add_argument("--pip-package", action="append", default=[])
    parser.add_argument("--source", default="miracl-bn-dev")
    parser.add_argument("--model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--query-file", type=_repo_path)
    parser.add_argument("--candidate-mode", choices=("full", "judged"), default="full")
    parser.add_argument("--name", default="banglish-baseline")
    parser.add_argument("--teacher-args", type=_argv_json)
    parser.add_argument("--distill-args", type=_argv_json)
    parser.add_argument("--student-args", type=_argv_json)
    parser.add_argument(
        "--teacher-result", type=_repo_path, default=Path("outputs/train_teacher.json")
    )
    parser.add_argument(
        "--distill-result", type=_repo_path, default=Path("outputs/distill_student.json")
    )
    parser.add_argument(
        "--student-result", type=_repo_path, default=Path("outputs/train_student_contrastive.json")
    )
    return parser


def _validate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    args.run_name = args.run_name or args.step
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("--run-name must match [A-Za-z0-9][A-Za-z0-9_.-]*")
    permitted = {
        "step1": set(),
        "step2": {"teacher_args"},
        "step3": {"distill_args", "student_args"},
    }[args.step]
    for name in ("teacher_args", "distill_args", "student_args"):
        if getattr(args, name) is not None and name not in permitted:
            parser.error(f"--{name.replace('_', '-')} is not valid for {args.step}")
    if args.step == "step1" and args.query_file:
        if args.source == "wands-en" and args.query_file != Path(
            "data/prepared/wands_split/wands_eval/queries.jsonl"
        ):
            parser.error("WANDS evaluation requires the prepared wands_eval query override")
        if args.source not in {"wands-en", "miracl-bn-dev", "mrtydi-bn-test", "belebele-bn"}:
            parser.error("query override unsupported for this retrieval source")
    if args.step in {"step2", "step3"}:
        if any(
            p.suffix != ".json"
            for p in (args.teacher_result, args.distill_result, args.student_result)
        ):
            parser.error("report paths must end with .json")
        if any(p.parts[0] == "data" for p in args.include):
            parser.error("training steps do not upload data/ paths")


def _verified(manifest_path: Path, name: str) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("files", {}).get(name, {}).get("sha256")
    artifact = manifest_path.parent / name
    if not isinstance(expected, str) or not artifact.is_file() or sha256_file(artifact) != expected:
        raise ValueError(f"Prepared artifact checksum mismatch: {artifact}")
    return artifact


def _plan(args: argparse.Namespace) -> tuple[list[list[str]], list[Path], list[str], list[str]]:
    scripts = ROOT / "scripts"
    files = [ROOT / "pyproject.toml"]
    reports: list[str] = []
    commands: list[list[str]] = []
    fetch = [path.as_posix() for path in args.fetch]
    if args.step == "step1":
        source = (ROOT / "data/sources" / args.source).resolve()
        if not source.is_relative_to((ROOT / "data/sources").resolve()):
            raise ValueError("--source must resolve within data/sources")
        source_manifest = source / "manifest.json"
        if not source_manifest.is_file():
            raise FileNotFoundError(source_manifest)
        metadata = json.loads(source_manifest.read_text(encoding="utf-8"))
        files.extend((scripts / "eval_retrieval.py", source_manifest))
        if "pairs.jsonl" in metadata.get("files", {}):
            if args.query_file:
                raise ValueError("query-file is unsupported for pair sources")
            files.append(source / "pairs.jsonl")
        else:
            files.extend((source / "queries.jsonl", source / "qrels.jsonl"))
            corpus = (source / metadata.get("corpus_source", ".")).resolve()
            if not corpus.is_relative_to((ROOT / "data/sources").resolve()):
                raise ValueError("corpus_source escapes data/sources")
            files.append(corpus / "manifest.json")
            files.append(corpus / "documents.jsonl")
            if args.query_file:
                override = (ROOT / args.query_file).resolve()
                if not override.is_relative_to(ROOT.resolve()) or not override.is_file():
                    raise FileNotFoundError(override)
                files.append(override)
                if args.source == "wands-en":
                    prepared = ROOT / "data/prepared/manifest.json"
                    _verified(prepared, "wands_split/wands_eval/queries.jsonl")
                    files.append(prepared)
                elif args.source == "miracl-bn-dev":
                    view_manifest = override.with_name(f"{override.stem}.manifest.json")
                    if not view_manifest.is_file():
                        raise FileNotFoundError(view_manifest)
                    files.append(view_manifest)
        command = [
            sys.executable,
            "scripts/eval_retrieval.py",
            "--source",
            args.source,
            "--model",
            args.model,
            "--device",
            "cuda",
            "--name",
            args.name,
            "--candidate-mode",
            args.candidate_mode,
        ]
        if args.query_file:
            command.extend(
                ("--query-file", f"/content/bangla-embeddings/{args.query_file.as_posix()}")
            )
        commands.append(command)
        reports.append(f"outputs/eval/{args.name}.json")
    else:
        manifest = ROOT / "data/prepared/manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        files.extend((manifest, _verified(manifest, "contrastive_train.jsonl")))
        if args.step == "step2":
            entry = scripts / "train_teacher.py"
            if not entry.is_file():
                raise FileNotFoundError(entry)
            files.append(entry)
            commands.append(
                [sys.executable, "scripts/train_teacher.py", *(args.teacher_args or [])]
            )
            reports.append(args.teacher_result.as_posix())
        else:
            files.append(_verified(manifest, "distill_corpus.jsonl"))
            names = ("verify_tokenizer.py", "distill_student.py", "train_student_contrastive.py")
            for name in names:
                script = scripts / name
                if not script.is_file():
                    raise FileNotFoundError(script)
                files.append(script)
            commands.extend(
                (
                    [
                        sys.executable,
                        "scripts/verify_tokenizer.py",
                        "--export-hf",
                        "artifacts/bn-bpe-28k-hf",
                    ],
                    [sys.executable, "scripts/distill_student.py", *(args.distill_args or [])],
                    [
                        sys.executable,
                        "scripts/train_student_contrastive.py",
                        *(args.student_args or []),
                    ],
                )
            )
            reports.extend((args.distill_result.as_posix(), args.student_result.as_posix()))
    for include in args.include:
        path = (ROOT / include).resolve()
        if not path.exists() or not path.is_relative_to(ROOT.resolve()):
            raise FileNotFoundError(path)
        files.append(path)
    return commands, files, reports, fetch


def _dry(args: argparse.Namespace) -> None:
    if args.step == "step1":
        commands = [
            [
                sys.executable,
                "scripts/eval_retrieval.py",
                "--source",
                args.source,
                "--model",
                args.model,
                "--device",
                "cuda",
                "--name",
                args.name,
                "--candidate-mode",
                args.candidate_mode,
            ]
        ]
        if args.query_file:
            commands[0].extend(("--query-file", f"/content/{args.query_file.as_posix()}"))
        reports = [f"outputs/eval/{args.name}.json"]
        inputs = [f"data/sources/{args.source}"]
    elif args.step == "step2":
        commands = [[sys.executable, "scripts/train_teacher.py", *(args.teacher_args or [])]]
        reports, inputs = (
            [args.teacher_result.as_posix()],
            ["data/prepared/contrastive_train.jsonl"],
        )
    else:
        commands = [
            [
                sys.executable,
                "scripts/verify_tokenizer.py",
                "--export-hf",
                "artifacts/bn-bpe-28k-hf",
            ],
            [sys.executable, "scripts/distill_student.py", *(args.distill_args or [])],
            [sys.executable, "scripts/train_student_contrastive.py", *(args.student_args or [])],
        ]
        reports = [args.distill_result.as_posix(), args.student_result.as_posix()]
        inputs = ["data/prepared/contrastive_train.jsonl", "data/prepared/distill_corpus.jsonl"]
    print(f"step: {args.step}; gpu: {args.gpu}; inputs: {' '.join(inputs)}")
    print("commands: " + " && ".join(shlex.join(command) for command in commands))
    print(
        f"colab: new --session <bangla-12hex> --gpu {args.gpu} -> upload <8MiB-parts> -> "
        "exec --timeout 0 -> download <result-parts> -> stop"
    )
    print(
        "local results: " + ", ".join(f"outputs/colab/{args.run_name}/{name}" for name in reports)
    )


def _files(paths: list[Path]) -> list[Path]:
    found: set[Path] = set()
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_symlink():
            raise ValueError(f"refusing symlink: {path}")
        candidates = [path] if path.is_file() else list(path.rglob("*"))
        for candidate in candidates:
            if candidate.is_symlink():
                raise ValueError(f"refusing symlink: {candidate}")
            if candidate.is_file() and not any(
                part in SKIP_DIRS or part == ".env" or part.startswith(".env.")
                for part in candidate.relative_to(ROOT).parts
            ):
                found.add(candidate)
    return sorted(found)


def _chunks(path: Path, directory: Path, prefix: str) -> list[Path]:
    result = []
    with path.open("rb") as source:
        number = 0
        while data := source.read(CHUNK_BYTES):
            part = directory / f"{prefix}-{number:04d}.part"
            part.write_bytes(data)
            result.append(part)
            number += 1
    return result


def _bootstrap(payload: dict) -> str:
    script = """import hashlib,json,pathlib,subprocess,sys,tarfile
p=json.loads(PAYLOAD)
def sha(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
root=pathlib.Path("/content/bangla-embeddings");root.mkdir(parents=True,exist_ok=True)
archive=pathlib.Path("/content/input.tar.gz")
with archive.open("wb") as out:
 for part in p["parts"]:
  with open("/content/"+part,"rb") as src:
   while b:=src.read(1048576):out.write(b)
if sha(archive)!=p["sha"]:raise RuntimeError("input archive checksum mismatch")
with tarfile.open(archive,"r:gz") as tar:tar.extractall(root,filter="data")
deps=p["packages"]
subprocess.run([sys.executable,"-m","pip","install",*deps],check=True)
for cmd in p["commands"]:subprocess.run(cmd,cwd=root,check=True)
for name in p["reports"]:
 path=root/name
 if not path.is_file():raise FileNotFoundError(str(path))
 json.loads(path.read_text())
for name in p["fetch"]:
 if not (root/name).exists():raise FileNotFoundError(name)
archive=pathlib.Path("/content/results.tar.gz")
with tarfile.open(archive,"w:gz") as tar:
 for name in p["reports"]+p["fetch"]:
  path=root/name
  if path.is_file():tar.add(path,arcname=name,recursive=False)
  else:
   for f in path.rglob("*"):
    if f.is_file():tar.add(f,arcname=f.relative_to(root).as_posix(),recursive=False)
parts=[]
with archive.open("rb") as src:
 i=0
 while block:=src.read(CHUNK):
  name=f"result-{i:04d}.part";pathlib.Path("/content",name).write_bytes(block);parts.append(name);i+=1
pathlib.Path("/content/result-index.json").write_text(json.dumps({"parts":len(parts),"sha256":sha(archive)}))
"""
    return script.replace("PAYLOAD", repr(json.dumps(payload))).replace("CHUNK", str(CHUNK_BYTES))


def _run(args: argparse.Namespace) -> None:
    commands, required, reports, fetch = _plan(args)
    result_dir = ROOT / "outputs/colab" / args.run_name
    if result_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing results: {result_dir}")
    paths = _files(required + [ROOT / name for name in args.include])
    session = "bangla-" + uuid.uuid4().hex[:12]
    temp = Path(tempfile.mkdtemp(prefix="bangla-colab-"))
    created = False
    error: BaseException | None = None
    try:
        package = temp / "input.tar.gz"
        with tarfile.open(package, "w:gz") as archive:
            for path in paths:
                archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
        chunks = _chunks(package, temp, "input")
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        packages = (
            project.get("dependencies", [])
            + project.get("optional-dependencies", {}).get("eval", [])
            + args.pip_package
        )
        payload = {
            "sha": sha256_file(package),
            "parts": [path.name for path in chunks],
            "commands": [["python3", *command[1:]] for command in commands],
            "reports": reports,
            "fetch": fetch,
            "packages": packages,
        }
        bootstrap = temp / "bootstrap.py"
        bootstrap.write_text(_bootstrap(payload), encoding="utf-8")
        subprocess.run(
            [str(args.colab_bin), "new", "--session", session, "--gpu", args.gpu], check=True
        )
        created = True
        for chunk in chunks:
            subprocess.run(
                [str(args.colab_bin), "upload", "--session", session, str(chunk), chunk.name],
                check=True,
            )
        subprocess.run(
            [
                str(args.colab_bin),
                "exec",
                "--session",
                session,
                "--file",
                str(bootstrap),
                "--timeout",
                "0",
            ],
            check=True,
        )
        remote_index = temp / "result-index.json"
        subprocess.run(
            [
                str(args.colab_bin),
                "download",
                "--session",
                session,
                "result-index.json",
                str(remote_index),
            ],
            check=True,
        )
        metadata = json.loads(remote_index.read_text())
        if not isinstance(metadata.get("parts"), int) or metadata["parts"] <= 0:
            raise ValueError("invalid remote result index")
        result_archive = temp / "results.tar.gz"
        with result_archive.open("wb") as output:
            for number in range(metadata["parts"]):
                chunk = temp / f"result-{number:04d}.part"
                subprocess.run(
                    [str(args.colab_bin), "download", "--session", session, chunk.name, str(chunk)],
                    check=True,
                )
                with chunk.open("rb") as source:
                    shutil.copyfileobj(source, output)
        if sha256_file(result_archive) != metadata.get("sha256"):
            raise ValueError("remote result archive checksum mismatch")
        extracted = temp / "results"
        extracted.mkdir()
        with tarfile.open(result_archive, "r:gz") as archive:
            for member in archive.getmembers():
                if (
                    not member.isfile()
                    or PurePosixPath(member.name).is_absolute()
                    or ".." in PurePosixPath(member.name).parts
                ):
                    raise ValueError(f"unsafe result member: {member.name}")
            archive.extractall(extracted, filter="data")
        for name in reports:
            path = extracted / name
            if not path.is_file():
                raise FileNotFoundError(f"missing JSON result: {name}")
            json.loads(path.read_text())
        for name in fetch:
            if not (extracted / name).exists():
                raise FileNotFoundError(f"missing fetched artifact: {name}")
        result_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = result_dir.parent / f".{args.run_name}-{uuid.uuid4().hex}"
        shutil.copytree(extracted, staging)
        staging.replace(result_dir)
        print(f"Retrieved results: {result_dir}")
    except BaseException as exc:
        error = exc
        raise
    finally:
        if created:
            try:
                subprocess.run([str(args.colab_bin), "stop", "--session", session], check=True)
            except Exception as exc:
                if error is None:
                    raise
                print(f"Colab cleanup failed: {exc}", file=sys.stderr)
        shutil.rmtree(temp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    _validate(args, parser)
    try:
        if args.dry_run:
            _dry(args)
        else:
            _run(args)
    except (
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
