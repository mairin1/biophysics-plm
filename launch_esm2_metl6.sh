#!/usr/bin/env bash
#SBATCH --job-name=esm2-train
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --time=06:00:00
#SBATCH --mem=40G
#SBATCH --output=logs/esm2_%j.out
#SBATCH --error=logs/esm2_%j.err

set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)"
conda activate esm2-run

manifest_dir="${MANIFEST_DIR:-results/esm2_metl6/full_validation/manifest}"
run_root="${RUN_ROOT:-results/esm2_metl6/runs}"

# A single meaningful run is the default.
# For a short three-condition screen:
#   CONDITIONS="GENTLE L2SP PARTIAL" sbatch launch_esm2_metl6.sh
conditions="${CONDITIONS:-GENTLE}"
read -r -a condition_list <<< "$conditions"

if (( ${#condition_list[@]} == 0 )); then
    echo "No conditions supplied." >&2
    exit 2
fi

# Reserve time for final validation, checkpoint serialization, and scheduler
# variation. With one condition this gives 5 hours of training; with three,
# it gives 100 minutes each.
session_minutes="${SESSION_MINUTES:-360}"
reserve_minutes="${RESERVE_MINUTES:-60}"
usable_train_seconds=$(( (session_minutes - reserve_minutes) * 60 ))
per_condition_train_seconds=$(( usable_train_seconds / ${#condition_list[@]} ))

if (( per_condition_train_seconds <= 0 )); then
    echo "Training budget is nonpositive." >&2
    exit 2
fi

# ESM-2 650M defaults.
microbatch_size="${MICROBATCH_SIZE:-1}"
effective_batch_size="${EFFECTIVE_BATCH_SIZE:-64}"
validation_batch_size="${VALIDATION_BATCH_SIZE:-4}"
precision="${PRECISION:-bf16}"
shuffle_buffer="${SHUFFLE_BUFFER:-20000}"
seed="${SEED:-1337}"

encoder_lr="${ENCODER_LR:-1e-5}"
gentle_encoder_lr="${GENTLE_ENCODER_LR:-2e-6}"
head_lr="${HEAD_LR:-1e-3}"
l2sp_lambda="${L2SP_LAMBDA:-0.1}"

# 0 means “no explicit optimizer-step limit”; the wall-clock budget remains on.
# After a short profiling run, set this to a measured, reproducible cap.
max_optimizer_steps="${MAX_OPTIMIZER_STEPS:-0}"
checkpoint_every_steps="${CHECKPOINT_EVERY_STEPS:-250}"

mkdir -p "$run_root"

local_only_args=()
if [[ "${LOCAL_FILES_ONLY:-0}" == "1" ]]; then
    local_only_args+=(--local-files-only)
fi

echo "Conditions: ${condition_list[*]}"
echo "Per-condition training budget: ${per_condition_train_seconds}s"
echo "Optimizer-step cap: ${max_optimizer_steps}"

for condition in "${condition_list[@]}"; do
    condition_lower="$(printf '%s' "$condition" | tr '[:upper:]' '[:lower:]')"
    run_dir="${run_root}/${condition_lower}_seed${seed}"

    if [[ -e "$run_dir" ]]; then
        echo "Refusing to overwrite existing run directory: $run_dir" >&2
        exit 2
    fi

    echo "=== Starting ${condition} ==="

    python -u -m experiments.esm2_metl6.train \
        --manifest-dir "$manifest_dir" \
        --run-dir "$run_dir" \
        --condition "$condition" \
        --microbatch-size "$microbatch_size" \
        --effective-batch-size "$effective_batch_size" \
        --validation-batch-size "$validation_batch_size" \
        --shuffle-buffer "$shuffle_buffer" \
        --precision "$precision" \
        --seed "$seed" \
        --encoder-lr "$encoder_lr" \
        --gentle-encoder-lr "$gentle_encoder_lr" \
        --head-lr "$head_lr" \
        --l2sp-lambda "$l2sp_lambda" \
        --max-train-seconds "$per_condition_train_seconds" \
        --max-optimizer-steps "$max_optimizer_steps" \
        --checkpoint-every-optimizer-steps "$checkpoint_every_steps" \
        "${local_only_args[@]}"
done