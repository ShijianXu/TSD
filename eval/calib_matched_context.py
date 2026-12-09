"""Matched-context token accuracy & calibration: base vs TSD on masked GSM8K reference solutions.

Same prompt + same masked reference canvas -> one forward per model; metrics on masked positions.
Base = TSD PeftModel with adapter disabled (unmerged LoRA, as evaluated in the paper).

Usage: python calib_matched_context.py --checkpoint CKPT [--n 1319] [--out_dir calib_results/gsm8k_L256]
"""
import argparse
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

from gsm8k import GSM_SYSTEM_PROMPT

MASK_ID = 126336
EOT_ID, EOS_ID = 126348, 126081  # <|eot_id|>, <|endoftext|>
CANVAS, BLOCK = 256, 32
RATIOS = (0.25, 0.5, 0.75, 0.9)
THRS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def reference_text(answer):
    """GSM8K gold answer -> eval output format (prompt already ends with '<reasoning>')."""
    body, final = answer.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    final = final.strip().replace(",", "")
    return f"\n{body}\n</reasoning>\n<answer>\n\\boxed{{{final}}}\n</answer>"


def build_example(tok, q, a):
    msgs = [{"role": "user", "content": GSM_SYSTEM_PROMPT + "\n\n" + q}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + "<reasoning>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    r_ids = tok(reference_text(a), add_special_tokens=False)["input_ids"][: CANVAS - 1] + [EOT_ID]
    n_content = len(r_ids)
    r_ids = r_ids + [EOS_ID] * (CANVAS - n_content)
    return p_ids, r_ids, n_content


def make_masks(rng, n_content):
    """Yield (scheme, ratio, block, mask[CANVAS], eval[CANVAS]); eval = positions scored."""
    for r in RATIOS:
        m = rng.random(CANVAS) < r
        yield "uniform", r, -1, m, m.copy()
    for b in range((n_content + BLOCK - 1) // BLOCK):
        s, e = b * BLOCK, (b + 1) * BLOCK
        for r in RATIOS:
            m = np.zeros(CANVAS, bool)
            m[s:e] = rng.random(BLOCK) < r
            m[e:] = True  # future blocks masked, as in semi-AR decoding
            ev = np.zeros(CANVAS, bool)
            ev[s:e] = m[s:e]
            yield "block", r, b, m, ev


@torch.no_grad()
def forward(model, batch, device):
    ids = torch.tensor(batch, device=device)  # same-question batch: equal lengths, no padding
    logits = model(ids).logits[:, -CANVAS:].float()
    p = F.softmax(logits, dim=-1)
    conf, pred = p.max(-1)
    return conf.cpu().numpy(), pred.cpu().numpy()


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    tot = 0.0
    for k in range(bins):
        s = idx == k
        if s.any():
            tot += s.sum() * abs(conf[s].mean() - correct[s].mean())
    return tot / max(len(conf), 1)


def summarize(rec, model):
    rows = []
    keys = sorted({(s, r) for s, r in zip(rec["scheme"], rec["ratio"])})
    for scheme, r in keys:
        for content_only in (True, False):
            sel = (rec["scheme"] == scheme) & (rec["ratio"] == r)
            if content_only:
                sel &= rec["is_content"]
            c, y = rec[f"{model}_conf"][sel], rec[f"{model}_correct"][sel]
            row = dict(model=model, scheme=scheme, ratio=r, positions="content" if content_only else "all",
                       n=int(sel.sum()), acc=float(y.mean()), conf=float(c.mean()), ece=float(ece(c, y)))
            for t in THRS:
                hi = c > t
                row[f"frac@{t}"] = float(hi.mean())  # share of masked tokens committable at lambda
                row[f"prec@{t}"] = float(y[hi].mean()) if hi.any() else float("nan")  # acc of those tokens
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=-1)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="calib_results/gsm8k_L256")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda"

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.checkpoint, torch_dtype=torch.bfloat16).to(device).eval()

    ds = load_dataset("gsm8k", "main", split="test")
    n = len(ds) if args.n < 0 else min(args.n, len(ds))
    rng = np.random.default_rng(args.seed)

    # Build all (input, ref, mask) items once; both models see identical inputs.
    items = []
    for qi in range(n):
        p_ids, r_ids, n_content = build_example(tok, ds[qi]["question"], ds[qi]["answer"])
        r = np.array(r_ids)
        for scheme, ratio, b, m, ev in make_masks(rng, n_content):
            items.append(dict(qi=qi, scheme=scheme, ratio=ratio, block=b, inp=p_ids + np.where(m, MASK_ID, r).tolist(),
                              ref=r, ev=ev, n_content=n_content))
    print(f"{n} questions, {len(items)} masked inputs")

    out = {k: [] for k in ("qi", "scheme", "ratio", "block", "pos", "is_content")}
    for name in ("base", "tsd"):
        out[f"{name}_conf"], out[f"{name}_correct"] = [], []
    chunks = []
    for qi in range(n):
        q_items = [it for it in items if it["qi"] == qi]
        chunks += [q_items[s:s + args.batch_size] for s in range(0, len(q_items), args.batch_size)]
    done = 0
    for ci, chunk in enumerate(chunks):
        batch = [it["inp"] for it in chunk]
        with model.disable_adapter():
            bc, bp = forward(model, batch, device)
        tc, tp = forward(model, batch, device)
        for i, it in enumerate(chunk):
            pos = np.flatnonzero(it["ev"])
            ref = it["ref"][pos]
            out["qi"].append(np.full(len(pos), it["qi"]))
            out["scheme"].append(np.full(len(pos), it["scheme"]))
            out["ratio"].append(np.full(len(pos), it["ratio"]))
            out["block"].append(np.full(len(pos), it["block"]))
            out["pos"].append(pos)
            out["is_content"].append(pos < it["n_content"])
            out["base_conf"].append(bc[i, pos].astype(np.float16))
            out["base_correct"].append(bp[i, pos] == ref)
            out["tsd_conf"].append(tc[i, pos].astype(np.float16))
            out["tsd_correct"].append(tp[i, pos] == ref)
        done += len(chunk)
        if ci % 50 == 0:
            print(f"{done}/{len(items)}", flush=True)

    rec = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(os.path.join(args.out_dir, "positions.npz"), **rec)
    rec["base_conf"] = rec["base_conf"].astype(np.float32)
    rec["tsd_conf"] = rec["tsd_conf"].astype(np.float32)
    rows = summarize(rec, "base") + summarize(rec, "tsd")
    json.dump(dict(args=vars(args), n_questions=n, rows=rows), open(os.path.join(args.out_dir, "summary.json"), "w"),
              indent=1)

    print(f"\n{'scheme':>7} {'r':>4} {'model':>5} | {'acc':>5} {'conf':>5} {'ece':>5} | "
          f"{'frac@.9':>7} {'prec@.9':>7} | {'frac@.99':>8} {'prec@.99':>8}")
    for row in sorted((r for r in rows if r["positions"] == "content"), key=lambda r: (r["scheme"], r["ratio"])):
        print(f"{row['scheme']:>7} {row['ratio']:>4} {row['model']:>5} | {row['acc']:.3f} {row['conf']:.3f} "
              f"{row['ece']:.3f} | {row['frac@0.9']:7.3f} {row['prec@0.9']:7.3f} | "
              f"{row['frac@0.99']:8.3f} {row['prec@0.99']:8.3f}")


if __name__ == "__main__":
    main()
