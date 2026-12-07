# Colab GPU workflow

Run preparation and leakage checks locally from the repository root:

```sh
uv run python scripts/generate_banglish_views.py
uv run python scripts/build_training_splits.py
uv run python scripts/colab_run.py --dry-run
```

The dry run is offline and prints the inputs, commands, transfer phases, and local report path without reading staged data or contacting Colab. For a real baseline run, make sure Colab CLI authentication and a GPU-capable account are configured, then run:

```sh
uv run python scripts/colab_run.py step1 --gpu T4 --source miracl-bn-dev --name e5-base-miracl-bn
```

Use `--colab-bin /path/to/colab` when the installed CLI is not at its default path. A session is created only after local inputs and checksums validate, and is stopped after success or failure. Each run writes downloaded, parsed JSON reports under `outputs/colab/<run-name>/`; the evaluator's report is `outputs/eval/<name>.json` in the remote package and is retrieved into that run directory.

The synthetic Tier 1b control is diagnostic only, not natural Banglish. Keep it separate from the human-retyped Tier 1 benchmark:

```sh
uv run python scripts/colab_run.py step1 --source miracl-bn-dev \
  --query-file data/eval_synthetic/miracl-bn-dev-synthetic-banglish.jsonl \
  --name synthetic-banglish --run-name tier-1b-synthetic
```

WANDS evaluation uses the prepared held-out query assignment and the full staged WANDS qrels/documents; its query IDs select only the held-out rows:

```sh
uv run python scripts/colab_run.py step1 --source wands-en \
  --query-file data/prepared/wands_split/wands_eval/queries.jsonl \
  --name wands-heldout --run-name wands-eval
```

WANDS assignments are query folds, not retrieval training rows. Use `data/prepared/contrastive_train.jsonl` for training.

The training steps require these entry points to exist in the checkout: `scripts/train_teacher.py`, `scripts/distill_student.py`, and `scripts/train_student_contrastive.py`. Supply their real argument vectors as JSON arrays and their real JSON report paths; the wrapper intentionally does not invent trainer flags:

```sh
TEACHER_ARGS='[]'
TEACHER_REPORT=outputs/train_teacher.json
uv run python scripts/colab_run.py step2 --teacher-args "$TEACHER_ARGS" \
  --teacher-result "$TEACHER_REPORT" --fetch checkpoints/teacher

DISTILL_ARGS='[]'
STUDENT_ARGS='[]'
DISTILL_REPORT=outputs/distill_student.json
STUDENT_REPORT=outputs/train_student_contrastive.json
uv run python scripts/colab_run.py step3 --distill-args "$DISTILL_ARGS" \
  --student-args "$STUDENT_ARGS" --distill-result "$DISTILL_REPORT" \
  --student-result "$STUDENT_REPORT" --include checkpoints/teacher
```

Step 2 retrieves the teacher checkpoint requested with `--fetch`; Step 3 packages it with `--include`, runs tokenizer export and student distillation before contrastive training, then retrieves both JSON reports. Step 2/3 require `data/prepared/manifest.json` and verify prepared corpus checksums before leasing a GPU. Choose a GPU available to the Colab subscription; accelerator availability and runtime duration are controlled by Colab. No raw source datasets or evaluation artifacts are uploaded for training steps.
