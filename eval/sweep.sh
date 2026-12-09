#!/bin/bash
# Accuracy-vs-NFE sweep: evaluate one model (optionally + a TSD LoRA checkpoint) on one benchmark
# across canvas lengths and Fast-dLLM confidence thresholds, then score every setting.
#
# Usage (env vars):
#   DATASET=gsm8k \
#   CHECKPOINT=../train/checkpoints/llada_gsm8k_L256/checkpoint-1500 \
#   bash sweep.sh
#
#   DATASET      gsm8k | math | countdown | sudoku | humaneval | humanevalplus | mbpp   (required)
#   MODEL_PATH   base model (default GSAI-ML/LLaDA-8B-Instruct)
#   CHECKPOINT   TSD LoRA checkpoint dir; omit to evaluate the base model itself
#   GEN_LENGTHS  canvas lengths (default "128 256 512"); block length is always 32
#   THRESHOLDS   confidence thresholds (default "0.5 0.6 0.7 0.8 0.9 0.95 0.99")
#   REMASKING    fast_dllm (default) | fast_dllm_entropy | low_confidence
#                (low_confidence ignores THRESHOLDS and uses gen_length/2 fixed steps)
#   NUM_GPUS     data-parallel ranks (default 2)
#   OUT          output root (default eval_results/<dataset>_<run tag>)
#   EXTRA_ARGS   passed through to eval.py (e.g. "--limit 16" for a quick smoke test)
#
# Settings whose output dir already holds NUM_GPUS generation files are skipped, so an
# interrupted sweep can simply be relaunched.
set -e
cd "$(dirname "$0")"

DATASET=${DATASET:?set DATASET}
MODEL_PATH=${MODEL_PATH:-GSAI-ML/LLaDA-8B-Instruct}
CHECKPOINT=${CHECKPOINT:-}
GEN_LENGTHS=${GEN_LENGTHS:-"128 256 512"}
THRESHOLDS=${THRESHOLDS:-"0.5 0.6 0.7 0.8 0.9 0.95 0.99"}
REMASKING=${REMASKING:-fast_dllm}
NUM_GPUS=${NUM_GPUS:-2}
MASTER_PORT=${MASTER_PORT:-29600}

if [ -n "$CHECKPOINT" ]; then
  TAG="$(basename "$(dirname "$CHECKPOINT")")_$(basename "$CHECKPOINT")"
else
  TAG="$(basename "$MODEL_PATH")"
fi
OUT=${OUT:-eval_results/${DATASET}_${TAG}}

run_eval () {  # $1=gen_length  $2=threshold (fast_dllm*) or steps (low_confidence)  $3=out dir
  local LEN="$1" KNOB="$2" DIR="$3"
  mkdir -p "$DIR"
  if [ "$(ls "$DIR"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- $DIR already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$LEN" -gt 256 ] && BS=4
  local DECODE=(--remasking "$REMASKING" --threshold "$KNOB")
  [ "$REMASKING" = low_confidence ] && DECODE=(--remasking low_confidence --diffusion_steps "$KNOB")
  echo "================ $DATASET | $TAG | L=$LEN | $REMASKING $KNOB ================"
  torchrun --nproc_per_node "$NUM_GPUS" --master_port "$MASTER_PORT" eval.py \
    --dataset "$DATASET" --batch_size "$BS" --gen_length "$LEN" --block_length 32 \
    "${DECODE[@]}" --model_path "$MODEL_PATH" ${CHECKPOINT:+--checkpoint_path "$CHECKPOINT"} \
    --output_dir "$DIR" $EXTRA_ARGS
}

for LEN in $GEN_LENGTHS; do
  if [ "$REMASKING" = low_confidence ]; then
    run_eval "$LEN" $(( LEN / 2 )) "$OUT/L$LEN/steps$(( LEN / 2 ))"
  else
    for THR in $THRESHOLDS; do
      run_eval "$LEN" "$THR" "$OUT/L$LEN/thr$THR"
    done
  fi
done

python score.py "$OUT"
