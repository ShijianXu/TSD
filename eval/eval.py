import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel

from generate import generate
from generation_unified import generate_unified
from gsm8k import GSM8KDataset
from math500 import MATH500Dataset
from countdown import CTDDataset
from sudoku import SudokuDataset
from human_eval import HumanEvalDataset
from human_eval_plus import HumanEvalPlusDataset
from mbpp import MBPPDataset


DATASET_MAP = {
    "gsm8k": GSM8KDataset,
    "math": MATH500Dataset,
    "countdown": CTDDataset,
    "sudoku": SudokuDataset,
    "humaneval": HumanEvalDataset,
    "humanevalplus": HumanEvalPlusDataset,
    "mbpp": MBPPDataset,
}


def init_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def setup_ddp():
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_ddp():
    dist.destroy_process_group()


def evaluate(
    model,
    tokenizer,
    dataloader,
    gen_length=128,
    temperature=0.0,
    cfg_scale=0.0,
    steps=64,
    block_length=32,
    remasking="low_confidence",
    threshold=None,
    save_trace=False,
):
    model.eval()
    total_processed = torch.tensor(0, device=model.device)
    wall_times = []
    all_generations = []
    device = model.device
    is_dream = getattr(model.config, "model_type", "").lower() == "dream"
    model_kwargs = dict(model_type="Dream", mask_id=model.config.mask_token_id) if is_dream else {}

    for batch in tqdm(dataloader, disable=(dist.get_rank() != 0)):
        start_time = time.time()
        input_ids = batch["input_ids"].to(device)
        gt_answers = batch["answers"]
        questions = batch["questions"]
        prompts = batch["prompts"]

        # generate() is LLaDA-only, so Dream always uses generate_unified
        if remasking in ("fast_dllm", "fast_dllm_entropy") or is_dream:
            res = generate_unified(
                model,
                input_ids,
                remasking=remasking,
                thres=threshold,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=temperature,
                return_trace=save_trace,
                **model_kwargs,
            )
            out = res.sequences
            nfes = res.steps_taken.tolist()  # per-example denoising steps == NFE
            nfe_blocks = res.steps_per_block.tolist()
            if save_trace:
                gen_ids = out[:, -gen_length:].tolist()
                tr = {k: v.tolist() for k, v in res.trace.items()}
        else:
            out = generate(
                model,
                input_ids,
                tokenizer,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=temperature,
                cfg_scale=cfg_scale,
                remasking=remasking,
            )
            nfes = [steps] * out.shape[0]  # fixed-step: NFE == diffusion_steps
            nfe_blocks = [None] * out.shape[0]

        generated_texts = tokenizer.batch_decode(out[:, -gen_length:], skip_special_tokens=False)
        example_result = [
            {
                "question": questions[j],
                "prompt_input": prompts[j],
                "generations": generated_texts[j],
                "ground_truth": gt_answers[j],
                "nfe": int(nfes[j]),
                "nfe_per_block": nfe_blocks[j],
            }
            for j in range(len(gt_answers))
        ]
        if save_trace:
            for j, ex in enumerate(example_result):
                ex["token_ids"] = gen_ids[j]
                ex["commit_step"] = tr["commit_step"][j]
                ex["commit_conf"] = [round(c, 5) for c in tr["commit_conf"][j]]
                ex["first_conf"] = [round(c, 5) for c in tr["first_conf"][j]]
        all_generations.extend(example_result)
        total_processed += len(generated_texts)
        wall_times.append(time.time() - start_time)

        # Print individual results
        if dist.get_rank() == 0:
            idx = random.randint(0, len(questions) - 1)
            print(f"Question: {questions[idx]}")
            print("-" * 50)
            print("Generation:")
            print(generated_texts[idx])
            print("-" * 50)
            print(f"Ground truth: {gt_answers[idx]}")

    avg_wall_time = sum(wall_times) / len(wall_times)
    all_nfes = [g["nfe"] for g in all_generations]
    metrics = {
        "wall_time": avg_wall_time,
        "generations": all_generations,
        "total_processed": total_processed.item(),
        "mean_nfe": (sum(all_nfes) / len(all_nfes)) if all_nfes else None,
    }
    return metrics


class CustomDistributedSampler(DistributedSampler):
    """
    From torch docs:
    drop_last (bool, optional): if ``True``, then the sampler will drop the
            tail of the data to make it evenly divisible across the number of
            replicas. If ``False``, the sampler will add extra indices to make
            the data evenly divisible across the replicas

    We want drop_last = False, but don't want to have extra padding indices. Hence using a custom sampler.
    """

    def __init__(
        self,
        dataset,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
        drop_last=False,
    ) -> None:
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]")

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.drop_last = drop_last

        if self.drop_last and len(self.dataset) % self.num_replicas != 0:
            self.num_samples = math.ceil((len(self.dataset) - self.num_replicas) / self.num_replicas)
            self.total_size = self.num_samples * self.num_replicas
        else:
            # If we don't drop the last batch, we need to calculate the number of samples per rank.
            self.total_size = len(self.dataset)
            self.num_samples = len(self.dataset) // self.num_replicas + int(
                rank < (self.total_size % self.num_replicas)
            )

        self.shuffle = shuffle
        self.seed = seed


if __name__ == "__main__":
    init_seed(42)

    # Note: This evaluation script saves only model generations. A separate parser is used later to extract
    # predictions and calculate metrics.

    local_rank = setup_ddp()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--few_shot", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["gsm8k", "math", "countdown", "sudoku", "game24", "humaneval", "humanevalplus", "mbpp"],
        default="gsm8k",
    )
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--checkpoint_path", type=str, default="")
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--block_length", type=int, default=32)
    parser.add_argument("--diffusion_steps", type=int, default=64)
    parser.add_argument("--add_reasoning", action="store_true")
    parser.add_argument("--dont_save", action="store_true")
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--dont_use_box", action="store_true")
    parser.add_argument(
        "--remasking", type=str, default="low_confidence",
        choices=["low_confidence", "random", "fast_dllm", "fast_dllm_entropy"],
        help="decoding strategy; fast_dllm = confidence-threshold (Fast-dLLM), "
             "fast_dllm_entropy = entropy-threshold (dParallel native); both use --threshold",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.9,
        help="confidence threshold for remasking=fast_dllm",
    )
    parser.add_argument(
        "--save_trace", action="store_true",
        help="save token ids and per-token commit step/confidence (generate_unified only)",
    )
    parser.add_argument(
        "--limit", type=int, default=-1,
        help="cap #eval examples for a smoke test (-1 = full set)",
    )
    args = parser.parse_args()

    # args.diffusion_steps = args.gen_length // 2
    num_evals = {
        "gsm8k": -1,
        "math": -1,
        "countdown": 256,
        "sudoku": 256,
        "humaneval": -1,
        "humanevalplus": -1,
        "mbpp": -1,
    }

    model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(
        local_rank
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    if args.checkpoint_path:
        model = PeftModel.from_pretrained(model, args.checkpoint_path, torch_dtype=torch.bfloat16).to(
            local_rank
        )

        if dist.get_world_size() > 1:
            dist.barrier()  # Make sure all processes are ready
            for param in model.parameters():
                dist.broadcast(param.data, src=0)
            print(f"Rank {local_rank}: Parameters synchronized")

    _subsample = args.limit if (args.limit and args.limit > 0) else num_evals[args.dataset]
    dataset = DATASET_MAP[args.dataset](
        tokenizer,
        subsample=_subsample,
        num_examples=args.few_shot,
        add_reasoning=True,  # prefill for all models
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=CustomDistributedSampler(dataset, shuffle=False),
        collate_fn=dataset.collate_fn,
    )

    if len(args.checkpoint_path):
        model_name = args.checkpoint_path.split("/")
        model_name = model_name[-2] + "_" + model_name[-1]
    else:
        model_name = "instruct" if "Instruct" in args.model_path else "base"

    if args.few_shot > 0:
        model_name = model_name + f"_fs{args.few_shot}"

    if len(args.suffix) > 0:
        model_name = model_name + f"_{args.suffix}"

    os.makedirs(args.output_dir, exist_ok=True)
    if args.remasking == "fast_dllm":
        decode_tag = f"fastdllm-thr{args.threshold}"
    elif args.remasking == "fast_dllm_entropy":
        decode_tag = f"fastdllm-ent-thr{args.threshold}"
    else:
        decode_tag = str(args.diffusion_steps)
    filename = f"{args.output_dir}/{args.dataset}_{model_name}_{args.gen_length}_{decode_tag}_{dist.get_rank()}_generations.json"
    print(f"Saving generations to {filename}")

    metrics = evaluate(
        model,
        tokenizer,
        dataloader,
        gen_length=args.gen_length,
        block_length=args.block_length,
        steps=args.diffusion_steps,
        remasking=args.remasking,
        threshold=args.threshold,
        save_trace=args.save_trace,
    )

    if not args.dont_save:
        with open(filename, "w") as f:
            json.dump(
                {
                    "generations": metrics["generations"],
                    "metrics": {
                        "wall_time": metrics["wall_time"],
                        "total_processed": metrics["total_processed"],
                        "mean_nfe": metrics["mean_nfe"],
                    },
                    "model_path": args.model_path,
                    "checkpoint_path": args.checkpoint_path,
                    "gen_length": args.gen_length,
                    "diffusion_steps": args.diffusion_steps,
                    "block_length": args.block_length,
                    "remasking": args.remasking,
                    "threshold": args.threshold,
                },
                f,
                indent=2,
            )

    cleanup_ddp()
