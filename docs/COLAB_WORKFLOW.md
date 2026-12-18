# Remote GPU workflow with Colab

Run data preparation, leakage checks, and unit tests locally from the repository root:

```sh
uv run python scripts/build_v4_dataset.py --output-dir data/prepared/hillclimb-v4-clean
uv run python scripts/fetch_esci_en.py
uv run python scripts/build_v5_dataset.py --output-dir data/prepared/hillclimb-v5-clean
uv run python scripts/fetch_swim_ir_bn.py --output data/prepared/kd-r1/contrastive_swim.jsonl --sample 50000
uv run python scripts/build_esci_graded.py --output data/prepared/kd-r1/contrastive_esci_graded.jsonl
uv run python scripts/sanitize_training_inputs.py --check \
  --distill data/prepared/hillclimb-v5-clean/distill_corpus.jsonl \
  --parallel data/prepared/hillclimb-v5-clean/parallel_distill.jsonl \
  --anchors data/prepared/hillclimb-v5-clean/teacher_anchors.jsonl \
  --contrastive data/prepared/hillclimb-v5-clean/contrastive_train.jsonl
```

## Google Colab with `scripts/colab_run.py`

`scripts/colab_run.py` manages Colab GPU VMs over `colab ssh`. It transfers files in deterministic 7.5 MiB chunks verified by SHA-256. Its detached jobs keep running when the WebSocket connection drops.

1. **Provision a session.** This step creates the VM, uploads the code and data bundle, and installs the pinned `/content/venv` (`torch==2.14.1`, `transformers==5.26.0`, `banglatok==0.6.2`). You can re-run it safely.

```sh
uv run python scripts/colab_run.py up --session bnc-1 --gpu l4
```

2. **Push extra files or checkpoints.** Paths are relative to the repository root. For `hc07`-style reranker KD and `v5-clean` distillation runs, push the base checkpoint, `data/prepared/hillclimb-v5-clean`, `data/prepared/kd-r1`, `data/sources/miracl-bn-train`, and your run script:

```sh
uv run python scripts/colab_run.py push --session bnc-1 \
  models/bangla-embed-28k-compact data/prepared/hillclimb-v5-clean \
  data/prepared/kd-r1 data/sources/miracl-bn-train outputs/colab/hc07
```

3. **Run detached commands and follow logs.** `wait` keeps the Colab kernel busy, so Colab does not reclaim the idle VM during long jobs.

```sh
uv run python scripts/colab_run.py start --session bnc-1 --name eval-x --cmd \
  'python -m scripts.benchmark_suite --suite full --model checkpoints/student-x \
   --pooling mean --query-prefix "query: " --passage-prefix "passage: " \
   --device cuda --dtype bf16 --max-length 512 --batch-size 256 --tag x'
uv run python scripts/colab_run.py wait --session bnc-1 --name eval-x
uv run python scripts/colab_run.py status --session bnc-1 --name eval-x
uv run python scripts/colab_run.py tail --session bnc-1 --name eval-x -n 100
```

4. **Pull outputs and checkpoints, then stop the VM.**

```sh
uv run python scripts/colab_run.py pull --session bnc-1 outputs/benchmarks/x.json outputs/benchmarks
uv run python scripts/colab_run.py down --session bnc-1
```

`colab_run.py` forwards the optional environment variables `WANDB_BASE_URL`, `WANDB_ENTITY`, `WANDB_PROJECT`, `WANDB_API_KEY`, and `HF_TOKEN` to remote jobs when they are set locally. If `WANDB_API_KEY` is unset, `colab_run.py` looks for the W&B host in `~/.netrc` and skips W&B auth when the entry is absent.

## Current training recipe (`hc07`: dual-teacher distillation + listwise reranker KD + souping)

On a Colab Pro **L4 (23 GB, 2.73 CU/hr)**, the winning `hc07-r2-soup-3way` pipeline runs:

1. **Reranker ceiling gate** (`outputs/colab/hc07/rerank_ceiling.py`, ~18 min): verify `BAAI/bge-reranker-v2-m3` top-30 reranking beats the dense target (`0.8978` Bangla mean vs `bge-m3` `0.8490`).
2. **Hard-negative mining & reranker scoring** (`scripts/score_reranker.py`, ~54 min): mine top-8 hard negatives from leak-checked `miracl-bn-corpus` and score Bengali (~408k pairs) + graded Amazon ESCI (~366k pairs) with `--false-negative-margin -100`.
3. **Stage-1 dense ensemble continuation** (`scripts/distill_student.py`, ~2.7 s/step at `max_length=512`, `bs=16`, `ga=8`): `0.4 * e5-large + 0.6 * bge-m3` on `hillclimb-v5-clean` (`distill_corpus.jsonl` + `parallel_distill.jsonl`), `2,000` steps.
4. **Specialist listwise KL KD** (`scripts/train_student_contrastive.py --teacher-scores stored --listwise-kd-weight 1.0`):
   - **Bengali specialist (`bn-kd2`):** `KDT=4.0`, `INW=0.05`, 4x upsampled human BN (`miracl`/`mrtydi`/`tydiqa`), `max_length=384`, `bs=8`, `ga=8`, `lr=1.5e-5`, `1,000` steps (~4.6 s/step).
   - **English product specialist (`en-kd2`):** `KDT=2.0`, `INW=0.05`, `max_length=256`, `bs=16`, `ga=4`, `lr=1.5e-5`, `1,100` steps (~2.6 s/step).
5. **3-way checkpoint souping & full-suite eval** (`scripts/soup_checkpoints.py` + `scripts/benchmark_suite.py --suite full`, ~10 min/eval), then pull reports/checkpoints and run `colab_run.py down`.

`colab_run.py` uploads only its listed bundle paths (plus explicit `push` paths), so non-commercial `research-only` data sources never reach the VM. Legacy Stage-1/Stage-2 experiment recipes remain in `scripts/hillclimb.sh`.
