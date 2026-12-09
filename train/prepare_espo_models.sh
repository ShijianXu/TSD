#!/bin/bash
# Build the ESPO base models used by configs/espo_*.yaml (run once, before training or eval).
#
#   - GSAI-ML/ESPO-Countdown ships as a LoRA adapter on LLaDA-8B-Instruct -> merge it into the base.
#   - GSAI-ML/ESPO-Code ships as full weights without tokenizer files -> attach LLaDA's tokenizer.
#
# TSD trains a fresh LoRA on top of `model_path`, so both must be plain full checkpoints.
set -e
cd "$(dirname "$0")"

OUT=checkpoints/base_models

python merge_lora_checkpoint.py \
    --base_model_path GSAI-ML/LLaDA-8B-Instruct \
    --lora_path GSAI-ML/ESPO-Countdown \
    --output_dir "$OUT/espo_countdown_llada"

python prepare_full_checkpoint.py \
    --model_path GSAI-ML/ESPO-Code \
    --tokenizer_path GSAI-ML/LLaDA-8B-Instruct \
    --output_dir "$OUT/espo_code_llada"
