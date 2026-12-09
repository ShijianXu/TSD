"""Wall-clock latency/throughput benchmark for Fast-dLLM threshold decoding (single GPU, TSD LoRA unmerged).

Usage:
  python bench_latency.py --task gsm8k --n 200 --tsd_checkpoint /path/to/checkpoint-2000 --out_dir latency_results/gsm8k
  python bench_latency.py --summarize latency_results/gsm8k   # re-score / re-summarize only
"""
import argparse
import contextlib
import io
import json
import os
import platform
import socket
import statistics
import time

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

from generation_unified import generate_unified
from gsm8k import GSM8KDataset
from human_eval import HumanEvalDataset

DATASETS = {"gsm8k": GSM8KDataset, "humaneval": HumanEvalDataset}
MODEL_PATHS = {"base": "GSAI-ML/LLaDA-8B-Instruct", "dparallel": "Zigeng/dParallel-LLaDA-8B-instruct"}
EOS_IDS = (126081, 126348)  # <|endoftext|>, <|eot_id|>


def sync():
    torch.cuda.synchronize()


def load_model(name, checkpoint, device, merge=False):
    path = MODEL_PATHS.get(name, MODEL_PATHS["base"])
    model = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
    if checkpoint:
        # bf16 merge rounds away small LoRA deltas; unmerged = the model the paper evaluates
        model = PeftModel.from_pretrained(model, checkpoint, torch_dtype=torch.bfloat16)
        if merge:
            model = model.merge_and_unload()
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return model.eval(), tok, path


@torch.no_grad()
def probe_forward(model, device, prompt_len, gen_len, iters=20):
    """Seconds per forward (incl. softmax) on a fixed random input, at bs 1 and 8."""
    out = {}
    g = torch.Generator().manual_seed(0)
    for bs in (1, 8):
        x = torch.randint(0, 120000, (bs, prompt_len + gen_len), generator=g).to(device)
        for _ in range(3):
            model(x).logits.softmax(-1)
        sync()
        t = time.perf_counter()
        for _ in range(iters):
            model(x).logits.softmax(-1)
        sync()
        out[f"bs{bs}"] = (time.perf_counter() - t) / iters
    return out


def eff_len(ids, gen_len):
    for i, t in enumerate(ids):
        if t in EOS_IDS:
            return i
    return gen_len


@torch.no_grad()
def run_setting(model, tok, dataset, idxs, bs, thr, args, device):
    rows, batch_times, batch_fwds = [], [], []
    for s in range(0, len(idxs), bs):
        batch = dataset.collate_fn([dataset[i] for i in idxs[s:s + bs]])
        input_ids = batch["input_ids"].to(device)
        sync()
        t0 = time.perf_counter()
        res = generate_unified(model, input_ids, remasking="fast_dllm", thres=thr,
                               gen_length=args.gen_length, block_length=args.block_length, temperature=0.0)
        sync()
        dt = time.perf_counter() - t0
        gen = res.sequences[:, -args.gen_length:]
        texts = tok.batch_decode(gen, skip_special_tokens=False)
        nfes = res.steps_taken.tolist()
        # forwards actually run for the batch = per block, the slowest element
        fwd = int(res.steps_per_block.max(dim=0).values.sum().item())
        batch_times.append(dt)
        batch_fwds.append(fwd)
        for j, i in enumerate(idxs[s:s + bs]):
            rows.append(dict(idx=int(dataset.subsample[i]), question=batch["questions"][j], prompt_input=batch["prompts"][j],
                             generations=texts[j], ground_truth=batch["answers"][j], nfe=int(nfes[j]),
                             answer_tokens=eff_len(gen[j].tolist(), args.gen_length),
                             batch_id=s // bs, latency=dt if bs == 1 else None))
    return rows, batch_times, batch_fwds


def score(task, data):
    with contextlib.redirect_stdout(io.StringIO()):
        if task == "gsm8k":
            from parse_and_get_acc import parse_gsm_answers
            items = parse_gsm_answers(json_data=data)[2]
        else:
            from parser_json import parse_humaneval_answers
            items = parse_humaneval_answers(json_data=data)[2]
    return [bool(it["is_correct"]) for it in items]


def summarize(out_dir):
    rows = []
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith("_generations.json"):
            continue
        fp = os.path.join(out_dir, fn)
        d = json.load(open(fp))
        if "correct" not in d["generations"][0]:
            for g, c in zip(d["generations"], score(d["task"], d)):
                g["correct"] = c
            json.dump(d, open(fp, "w"), indent=1)
        g = d["generations"]
        tot_time, tot_tok = sum(d["batch_times"]), sum(x["answer_tokens"] for x in g)
        sizes = np.bincount([x["batch_id"] for x in g])
        per_answer = [x["latency"] for x in g] if d["batch_size"] == 1 else [t / k for t, k in zip(d["batch_times"], sizes)]
        rows.append(dict(
            task=d["task"], model=d["model"], bs=d["batch_size"], thr=d["threshold"], n=len(g),
            acc=100 * np.mean([x["correct"] for x in g]), nfe=np.mean([x["nfe"] for x in g]),
            answer_tokens=np.mean([x["answer_tokens"] for x in g]),
            mean_s_per_answer=tot_time / len(g), median_s_per_answer=statistics.median(per_answer),
            tokens_per_s=tot_tok / tot_time, tpf=tot_tok / sum(x["nfe"] for x in g),
            s_per_fwd=tot_time / sum(d["batch_fwds"]), gpu=d["env"]["gpu"]))
    import pandas as pd
    df = pd.DataFrame(rows).sort_values(["bs", "model", "thr"])
    df.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(df.round(3).to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(DATASETS), default="gsm8k")
    ap.add_argument("--n", type=int, default=-1, help="#problems (random, fixed seed); -1 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["base", "dparallel", "tsd"])
    ap.add_argument("--tsd_checkpoint", default="")
    ap.add_argument("--merge", action="store_true", help="merge the TSD LoRA in bf16 (rounds away small deltas; saved as model 'tsd_merged')")
    ap.add_argument("--thr_bs1", type=float, nargs="*", default=[0.8, 0.9, 0.95, 0.99])
    ap.add_argument("--thr_bs8", type=float, nargs="*", default=[0.9, 0.99])
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--gen_length", type=int, default=256)
    ap.add_argument("--block_length", type=int, default=32)
    ap.add_argument("--out_dir", default="latency_results")
    ap.add_argument("--summarize", default="", help="only (re)score + summarize this dir")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    env = dict(gpu=torch.cuda.get_device_name(0), host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"),
               torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version())
    print(env, flush=True)
    probe_fp = os.path.join(args.out_dir, "probes.json")
    probes = json.load(open(probe_fp))["probes"] if os.path.exists(probe_fp) else []

    for name in args.models:
        ckpt = args.tsd_checkpoint if name == "tsd" else ""
        if name == "tsd" and not ckpt:
            raise ValueError("--tsd_checkpoint required for model 'tsd'")
        model, tok, path = load_model(name, ckpt, device, merge=args.merge)
        tag = "tsd_merged" if name == "tsd" and args.merge else name
        dataset = DATASETS[args.task](tok, subsample=-1, num_examples=0, add_reasoning=True)
        n = len(dataset) if args.n < 0 else args.n
        idxs = sorted(np.random.default_rng(args.seed).choice(len(dataset), n, replace=False).tolist())
        plen = int(np.median([dataset.collate_fn([dataset[i]])["input_ids"].shape[1] for i in idxs]))
        p = probe_forward(model, device, plen, args.gen_length)
        probes.append(dict(model=tag, when="load", prompt_len=plen, **p))
        print(f"[{tag}] probe s/forward: {p}", flush=True)

        for bs, thrs in ((1, args.thr_bs1), (8, args.thr_bs8)):
            if not thrs:
                continue
            run_setting(model, tok, dataset, idxs[:bs * args.warmup], bs, 0.9, args, device)  # warm-up
            for thr in thrs:
                fn = os.path.join(args.out_dir, f"{args.task}_{tag}_bs{bs}_thr{thr}_generations.json")
                if os.path.exists(fn):
                    print(f"skip existing {fn}")
                    continue
                rows, bt, bf = run_setting(model, tok, dataset, idxs, bs, thr, args, device)
                json.dump(dict(task=args.task, model=tag, model_path=path, checkpoint_path=ckpt, batch_size=bs,
                               threshold=thr, gen_length=args.gen_length, block_length=args.block_length, seed=args.seed,
                               env=env, batch_times=bt, batch_fwds=bf, generations=rows), open(fn, "w"), indent=1)
                print(f"[{tag}] bs={bs} thr={thr}: {sum(bt):.1f}s total, {sum(bt) / len(rows):.3f}s/answer, "
                      f"NFE {np.mean([r['nfe'] for r in rows]):.1f}, {sum(bt) / sum(bf) * 1000:.1f} ms/forward", flush=True)
        if name == args.models[-1]:
            p = probe_forward(model, device, plen, args.gen_length)
            probes.append(dict(model=tag, when="end", prompt_len=plen, **p))
            print(f"[{tag}] end probe s/forward: {p}", flush=True)
        del model
        torch.cuda.empty_cache()

    json.dump(dict(env=env, probes=probes), open(probe_fp, "w"), indent=1)
    summarize(args.out_dir)


if __name__ == "__main__":
    main()
