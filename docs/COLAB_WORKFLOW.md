# Remote GPU workflow (Colab & Modal)

Run data preparation, leakage checks, and unit tests locally from the repository root:

```sh
uv run python scripts/generate_banglish_views.py
uv run python scripts/build_training_splits.py
uv run python scripts/sanitize_training_inputs.py --check \
  --distill data/prepared/distill_corpus.jsonl \
  --parallel data/prepared/parallel_distill.jsonl \
  --anchors data/prepared/teacher_anchors.jsonl \
  --contrastive data/prepared/contrastive_train.jsonl
```

## Google Colab (`scripts/colab_run.py`)

`scripts/colab_run.py` manages Colab GPU VMs over `colab ssh` with deterministic, SHA-256-verified 7.5 MiB chunked transfers and detached jobs that survive WebSocket drops.

1. **Provision a session** (creates the VM, uploads the code/data bundle, and installs the pinned `/content/venv` matching the Modal image; safe to re-run):

```sh
uv run python scripts/colab_run.py up --session bnc-1 --gpu l4
```

2. **Push extra files or checkpoints** (repo-relative paths):

```sh
uv run python scripts/colab_run.py push --session bnc-1 checkpoints/student-x
```

3. **Run detached commands and follow logs** (`wait` keeps the Colab kernel busy so idle reclamation does not kill long jobs):

```sh
uv run python scripts/colab_run.py start --session bnc-1 --name eval-x --cmd \
  'python -m scripts.benchmark_suite --suite full --model checkpoints/student-x \
   --pooling mean --query-prefix "query: " --passage-prefix "passage: " \
   --device cuda --dtype bf16 --max-length 512 --batch-size 256 --tag x'
uv run python scripts/colab_run.py wait --session bnc-1 --name eval-x
uv run python scripts/colab_run.py status --session bnc-1 --name eval-x
uv run python scripts/colab_run.py tail --session bnc-1 --name eval-x -n 100
```

4. **Pull outputs/checkpoints and stop the VM**:

```sh
uv run python scripts/colab_run.py pull --session bnc-1 outputs/benchmarks/x.json outputs/benchmarks
uv run python scripts/colab_run.py down --session bnc-1
```

Optional environment variables (`WANDB_BASE_URL`, `WANDB_ENTITY`, `WANDB_PROJECT`, `WANDB_API_KEY`, `HF_TOKEN`) are forwarded to remote jobs when set locally; if `WANDB_API_KEY` is unset, `colab_run.py` checks `~/.netrc` for the W&B host and skips W&B auth if absent.

## Modal (`scripts/modal_run.py`) and experiment recipes (`scripts/hillclimb.sh`)

`scripts/modal_run.py` runs commands on Modal (`l4`, `a100`, `h100`, `cpu`) against the shared `bangla-embed` volume with the same pinned environment (`torch==2.14.1`, `transformers==5.26.0`, `banglatok==0.6.2`):

```sh
modal run scripts/modal_run.py::sync
modal run --detach scripts/modal_run.py::run --gpu h100 --cmd 'bash scripts/hillclimb.sh train j-ens-base-long4'
modal run scripts/modal_run.py::run --gpu l4 --cmd 'bash scripts/hillclimb.sh soup j-ens-base-long4 0.5'
modal volume get --force bangla-embed outputs/benchmarks/hc03-j-ens-base-long4-soup5.json outputs/benchmarks/
```

`scripts/hillclimb.sh` orchestrates leakage verification, two-stage distillation, contrastive polish, checkpoint interpolation (`scripts/soup_checkpoints.py`), and frozen full-suite evaluation. Both `colab_run.py` and `modal_run.py` exclude non-commercial `research-only` data sources.
