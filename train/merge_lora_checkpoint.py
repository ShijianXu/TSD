"""
One-off utility: merge a standalone LoRA adapter (e.g. GSAI-ML/ESPO-Countdown, which ships as a
LoRA on top of GSAI-ML/LLaDA-8B-Instruct rather than a full fine-tuned checkpoint) into its base
model and save the result as a single full-FT checkpoint directory.

This lets a merged ESPO checkpoint be treated exactly like diffusion-reasoning/gdsd_countdown_llada
in self_distill_train.py: passed as `model_path`, with a fresh LoRA trained on top of it for
self-distillation (self_distill_train.py always builds a new LoraConfig from scratch and does not
support loading an existing adapter to continue training it).

Usage:
    python merge_lora_checkpoint.py \
        --base_model_path GSAI-ML/LLaDA-8B-Instruct \
        --lora_path GSAI-ML/ESPO-Countdown \
        --output_dir /path/to/merged_checkpoints/espo_countdown_llada
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    print(f"Loading base model {args.base_model_path} ...")
    model = AutoModel.from_pretrained(
        args.base_model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path, trust_remote_code=True)

    print(f"Loading LoRA adapter {args.lora_path} and merging into base model ...")
    model = PeftModel.from_pretrained(model, args.lora_path, torch_dtype=torch.bfloat16)
    model = model.merge_and_unload()

    print(f"Saving merged checkpoint to {args.output_dir} ...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
