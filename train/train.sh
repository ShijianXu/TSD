#!/bin/bash
# Launch temporal self-distillation (TSD) training from a config in configs/.
#
# Usage:
#   bash train.sh configs/llada_gsm8k_L256.yaml [extra self_distill_train.py args]
#
# configs/rft_*.yaml run the RFT baseline (rft_train.py) instead of TSD.
# All paper runs used 2 GPUs (accelerate_2gpu.yaml): per-device batch 4 x 2 GPUs x 4 grad-accum
# steps. On a different GPU count, adjust gradient_accumulation_steps to keep the global batch.
# Env overrides: OUTPUT_DIR (default checkpoints/<config name>), MASTER_PORT (default 29500).
set -e
cd "$(dirname "$0")"

CONFIG=${1:?usage: bash train.sh configs/<name>.yaml [extra args]}
shift
NAME=$(basename "$CONFIG" .yaml)
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/$NAME}
MASTER_PORT=${MASTER_PORT:-29500}
SCRIPT=self_distill_train.py
[[ $NAME == rft_* ]] && SCRIPT=rft_train.py

accelerate launch \
    --config_file accelerate_2gpu.yaml \
    --main_process_port "$MASTER_PORT" \
    "$SCRIPT" \
    --config "$CONFIG" \
    --run_name "$NAME" \
    --output_dir "$OUTPUT_DIR" \
    "$@"
