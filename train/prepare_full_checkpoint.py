"""
One-off utility: attach a tokenizer to a full fine-tuned checkpoint that was released without one
(e.g. GSAI-ML/ESPO-Code, a full FT checkpoint -- not a LoRA, unlike GSAI-ML/ESPO-Countdown -- whose
repo ships config.json/modeling_llada.py/*.safetensors but no tokenizer.json/tokenizer_config.json/
special_tokens_map.json), and save the result as a single self-contained checkpoint directory.

self_distill_train.py loads both AutoModel.from_pretrained(config.model_path) AND
AutoTokenizer.from_pretrained(config.model_path) from the SAME model_path, so a checkpoint missing
tokenizer files can't be pointed at directly -- this copies the tokenizer over from the base model
it was fine-tuned from, once, so the result can be used as `model_path` like any other checkpoint.

Usage:
    python prepare_full_checkpoint.py \
        --model_path GSAI-ML/ESPO-Code \
        --tokenizer_path GSAI-ML/LLaDA-8B-Instruct \
        --output_dir /path/to/merged_checkpoints/espo_code_llada
"""

import argparse

import torch
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    print(f"Loading model {args.model_path} ...")
    model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16)

    print(f"Loading tokenizer {args.tokenizer_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)

    print(f"Saving combined checkpoint to {args.output_dir} ...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
