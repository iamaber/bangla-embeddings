#!/usr/bin/env bash
# Hillclimb experiment recipes, run remotely through scripts/modal_run.py.
#   train EXP   (H100): leakage check, distill s1 + s2, contrastive polish
#   eval EXP STAGE (L4): frozen benchmark protocol on checkpoints/EXP-STAGE
set -euo pipefail
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E5_BASE=intfloat/multilingual-e5-base
E5_BASE_REV=d128750597153bb5987e10b1c3493a34e5a4502a
BGE_M3_REV=5617a9f61b028005a4858fdac845db406aefb181
ENSEMBLE=(--teacher "$E5_BASE" --teacher-revision "$E5_BASE_REV" --teacher-pooling mean
    --teacher BAAI/bge-m3 --teacher-revision "$BGE_M3_REV" --teacher-pooling cls)
PROJECT=bangla-embeddings
B=64

experiment() {
    LOSS=(--mse-weight 1 --cos-weight 1 --sim-weight 0.25); S1_STEPS=2200; S2_STEPS=2000; PRESET=compact
    case "$1" in
        a-data) D=data/prepared/hillclimb-modal-03; TEACHER=(--teacher "$E5_BASE" --teacher-revision "$E5_BASE_REV") ;;
        e-long) D=data/prepared/hillclimb-modal-03; TEACHER=(--teacher "$E5_BASE" --teacher-revision "$E5_BASE_REV")
            S1_STEPS=4400; S2_STEPS=4000 ;;
        g-long4) D=data/prepared/hillclimb-modal-03; TEACHER=(--teacher "$E5_BASE" --teacher-revision "$E5_BASE_REV")
            S1_STEPS=8800; S2_STEPS=8000 ;;
        h-long8) D=data/prepared/hillclimb-modal-03; TEACHER=(--teacher "$E5_BASE" --teacher-revision "$E5_BASE_REV")
            S1_STEPS=17600; S2_STEPS=16000 ;;
        # bge-m3 teacher, PCA + Procrustes projected onto the student's starting axes.
        i-bge-fix) D=data/prepared/hillclimb-modal-03
            TEACHER=(--teacher BAAI/bge-m3 --teacher-revision "$BGE_M3_REV" --teacher-pooling cls) ;;
        # Equal-weight e5-base + bge-m3 target, projected the same way.
        i-ens) D=data/prepared/hillclimb-modal-03; TEACHER=("${ENSEMBLE[@]}") ;;
        i-ens-long4) D=data/prepared/hillclimb-modal-03; TEACHER=("${ENSEMBLE[@]}")
            S1_STEPS=8800; S2_STEPS=8000 ;;
        # 12-layer student (all e5-base layers), same ensemble target.
        j-ens-base) D=data/prepared/hillclimb-modal-03; TEACHER=("${ENSEMBLE[@]}"); PRESET=base ;;
        j-ens-base-long4) D=data/prepared/hillclimb-modal-03; TEACHER=("${ENSEMBLE[@]}"); PRESET=base
            S1_STEPS=8800; S2_STEPS=8000 ;;
        # 12-layer student with the e5-base teacher alone: separates depth from the ensemble target.
        k-base) D=data/prepared/hillclimb-modal-03; TEACHER=(--teacher "$E5_BASE" --teacher-revision "$E5_BASE_REV")
            PRESET=base ;;
        *) printf 'unknown experiment: %s\n' "$1" >&2; exit 2 ;;
    esac
}

# A stage is done when its checkpoint has a manifest; a partial directory is discarded.
fresh() {
    local dir="checkpoints/$1"
    if [[ -f "$dir/training_manifest.json" ]]; then
        printf 'skip %s: already trained\n' "$1"
        return 1
    fi
    rm -rf "$dir"
}

distill() {
    local exp=$1 stage=$2 steps=$3 lr=$4 warmup=$5 seed=$6
    shift 6
    fresh "$exp-$stage" || return 0
    python -m scripts.distill_student --preset "$PRESET" "${TEACHER[@]}" "$@" \
        --distill-data "$D/distill_corpus.jsonl" --parallel-data "$D/parallel_distill.jsonl" \
        --data-manifest "$D/manifest.json" --balance-sources --prefix-mode e5_mixed \
        "${LOSS[@]}" --epochs 20 --max-steps "$steps" \
        --device cuda --batch-size "$B" --grad-accum-steps "$((128 / B))" --max-length 256 \
        --lr "$lr" --warmup-steps "$warmup" --seed "$seed" --precision bf16 --log-every 50 \
        --output-dir "checkpoints/$exp-$stage" \
        --wandb-project "$PROJECT" --wandb-group "$exp" --wandb-name "$exp-$stage"
}

train() {
    local exp=$1
    experiment "$exp"
    python -m scripts.verify_tokenizer
    python -m scripts.sanitize_training_inputs --check \
        --distill "$D/distill_corpus.jsonl" --parallel "$D/parallel_distill.jsonl" \
        --anchors "$D/teacher_anchors.jsonl" --contrastive "$D/contrastive_train.jsonl"
    distill "$exp" s1 "$S1_STEPS" 1.0e-4 150 42 --init-from "$E5_BASE" --init-from-revision "$E5_BASE_REV"
    distill "$exp" s2 "$S2_STEPS" 6.0e-5 100 43 --resume-from "checkpoints/$exp-s1"
    polish "$exp" 250 final
}

# Contrastive polish of EXP-s2 for STEPS optimizer steps into EXP-STAGE.
polish() {
    local exp=$1 steps=$2 stage=$3
    experiment "$exp"
    fresh "$exp-$stage" || return 0
    python -m scripts.train_student_contrastive --student "checkpoints/$exp-s2" \
        --train-data "$D/contrastive_train.jsonl" --english-anchor "$D/teacher_anchors.jsonl" \
        --margin-mse-weight 0 --prefix-mode e5 --data-manifest "$D/manifest.json" --balance-sources \
        --epochs 4 --max-steps "$steps" --device cuda --batch-size "$B" --grad-accum-steps "$((64 / B))" \
        --max-length 256 --lr 1.5e-5 --warmup-steps 30 --english-retention-weight 0.5 \
        --precision bf16 --log-every 50 --output-dir "checkpoints/$exp-$stage" \
        --wandb-project "$PROJECT" --wandb-group "$exp" --wandb-name "$exp-$stage"
}

evaluate() {
    local exp=$1 stage=$2
    python -m scripts.benchmark_suite --suite full --model "checkpoints/$exp-$stage" \
        --pooling mean --query-prefix 'query: ' --passage-prefix 'passage: ' --device cuda \
        --dtype bf16 --max-length 512 --batch-size 256 --tag "hc03-$exp-$stage" \
        --wandb-project "$PROJECT" --wandb-group "$exp"
}

# Interpolate EXP-s2 (alpha 0) toward EXP-SECOND (alpha 1, default final), then evaluate it.
soup() {
    local exp=$1 alpha=$2 second=${3:-final} stage="soup${2#0.}"
    [[ "$second" == final ]] || stage="$stage-$second"
    if fresh "$exp-$stage"; then
        python -m scripts.soup_checkpoints --first "checkpoints/$exp-s2" \
            --second "checkpoints/$exp-$second" --alpha "$alpha" --output-dir "checkpoints/$exp-$stage"
    fi
    evaluate "$exp" "$stage"
}

case "${1:-}" in
    train) train "$2" ;;
    polish) polish "$2" "$3" "pol$3" ;;
    eval) evaluate "$2" "$3" ;;
    soup) soup "$2" "$3" "${4:-final}" ;;
    *) printf 'usage: %s {train EXP|polish EXP STEPS|eval EXP STAGE|soup EXP ALPHA [SECOND]}\n' "$0" >&2
        exit 2 ;;
esac
