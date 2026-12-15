#!/bin/bash
source .env
set -x
# Without this the job's exit status is tee's, so a crash still ends as COMPLETED (gradalign 26362913, Dec 12).
set -o pipefail

device="${1:-0}"
model_name="${2:-Qwen3-0.6B}"
num_steps="${3:-10}"
output_dir="${4:-outputs/type1b_experiment}"
target_modules="${5:-q_proj,v_proj}"
lora_type="${6:-default}"
dataset_config="${7:-wikitext-2-raw-v1}"
# Any args after the 7 positional ones are passed straight through to the python script, e.g.
# --rowcapture_rank 8 --colcapture_rank 4 --rowcapture_lr 5e-4 --colcapture_lr 1e-4
extra_args=("${@:8}")

mkdir -p "$output_dir"
CUDA_VISIBLE_DEVICES=$device uv run python experiment_type_1/type1b_effective_updates.py \
    --model_name "$model_name" \
    --num_steps "$num_steps" \
    --output_dir "$output_dir" \
    --dataset "wikitext" \
    --dataset_config "$dataset_config" \
    --target_modules "$target_modules" \
    --lora_type "$lora_type" \
    --batch_size 1 \
    --seq_length 256 \
    --lr 1e-4 \
    --lora_rank 8 \
    --lora_alpha 16 \
    --seed 42 \
    --smooth_window 32 \
    "${extra_args[@]}" \
    2>&1 | tee "$output_dir/run.log"
