<div align="center">
  <h1>Temporal Self-Distillation: Faster Inference in Discrete Diffusion Language Models</h1>
  <!-- TODO: paper link -->
</div>

Diffusion language models (dLLMs) can generate several tokens in parallel, but their accuracy drops
sharply when parallel decoding is pushed too far. Temporal Self-Distillation (TSD) is an on-policy
post-training method that makes aggressive parallel decoding work. For each masked position, TSD
trains the model's prediction at an earlier denoising step to match its own prediction at the step
where that token is committed. Earlier predictions then anticipate the final output, so a
confidence-threshold decoder such as Fast-dLLM can commit more tokens per forward pass. The teacher is
the model itself, so TSD needs no offline teacher data and applies to both base and RL-post-trained
models.

<p align="center">
  <img src="assets/tsd_pipeline.png" width="90%" alt="TSD overview: a rollout trajectory, the early-step prediction distilled toward the commitment-time prediction, and the verifier gate">
</p>

One training step works as follows:

1. Sample a rollout for a prompt with Fast-dLLM at a fixed confidence threshold λ, and record the
   step at which each position is committed together with the model's prediction at that step.
2. Pick one denoising step uniformly at random. For every position still masked at that step, compute
   the divergence D (JSD in the main experiments) between the model's current prediction and its
   stop-gradient prediction at commitment time.
3. Weight the loss by a verifier score $V(x^0)$ of the final answer, so failed rollouts do not reinforce
   their predictions. On math and code, length-aware weighting also down-weights correct rollouts that
   are longer than a target length.

We apply TSD to three families of base models:

| Base model | Benchmarks |
|---|---|
| [LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) | GSM8K, MATH-500, HumanEval, MBPP, LiveCodeBench |
| GDSD, RL-post-trained LLaDA ([Countdown](https://huggingface.co/diffusion-reasoning/gdsd_countdown_llada), [Sudoku](https://huggingface.co/diffusion-reasoning/gdsd_sudoku_llada)) | Countdown, Sudoku |
| ESPO, RL-post-trained LLaDA ([Countdown](https://huggingface.co/GSAI-ML/ESPO-Countdown), [Code](https://huggingface.co/GSAI-ML/ESPO-Code)) | Countdown, HumanEval, MBPP |

## Setup

```bash
conda env create -f env.yml
conda activate tsd
```

All training runs in the paper used 2 GPUs (A100 or H200).

## Repository layout

```
train/
  self_distill_train.py      # entry point
  self_distill_trainer.py    # TSD trainer
  rft_train.py               # RFT baseline
  rft_trainer.py
  diffu_grpo_config.py       # base config (from d1's diffu-GRPO)
  data_utils.py, reward_func.py, math500_utils.py
  configs/                   # one yaml per run (see tables below)
  train.sh                   # launcher
  prepare_espo_models.sh     # builds the ESPO base checkpoints (run once)
eval/
  eval.py                    # generation, records NFE
  sweep.sh                   # accuracy-vs-NFE sweep over canvas lengths x thresholds
  score.py                   # accuracy (pass@1 for code) + mean NFE per setting
  bench_latency.py           # wall-clock latency on a single GPU
```

## Training

```bash
cd train
bash train.sh configs/llada_gsm8k_L256.yaml
```

The model is fine-tuned with a LoRA adapter (rank 64). Each step uses 8 prompts with 4 rollouts each (4 sequences
per GPU x 2 GPUs x 4 gradient-accumulation steps). On a different GPU count, adjust
`gradient_accumulation_steps` to keep this batch. Training length is set by `max_steps` or
`num_train_epochs` in each config.

| Config | Base model | Train data | Evaluated on |
|---|---|---|---|
| `llada_gsm8k_L256` | LLaDA-8B-Instruct | GSM8K train | GSM8K |
| `llada_math_L256` | LLaDA-8B-Instruct | MATH train | MATH-500 |
| `llada_code_L256` | LLaDA-8B-Instruct | KodCode-Light-RL-10K | HumanEval, MBPP, LiveCodeBench |
| `gdsd_countdown_L128` | GDSD-Countdown | Countdown (TinyZero) | Countdown |
| `gdsd_sudoku_L256` | GDSD-Sudoku | 4x4 Sudoku | Sudoku |
| `espo_countdown_L128`, `espo_countdown_L256` | ESPO-Countdown | Countdown (TinyZero) | Countdown |
| `espo_code_L256` | ESPO-Code | KodCode-Light-RL-10K | HumanEval, MBPP |

Ablations and controls:

| Config | What it tests |
|---|---|
| `llada_code_L256_nolengrade` | Raw-reward weighting instead of length-aware weighting (code) |
| `gdsd_countdown_L256` | Countdown trained with a 256-token canvas instead of 128 |
| `rft_llada_gsm8k_L256` | RFT control: TSD's data, rollouts, rewards and length weighting, but the standard masked-diffusion loss (checkpoints 1000/2000/3000) |

`L128` / `L256` is the canvas length (maximum completion length) of the training rollouts. The ESPO
configs expect the prepared base models, which you build once with:

```bash
cd train
bash prepare_espo_models.sh   # writes train/checkpoints/base_models/espo_{countdown,code}_llada
```

## Evaluation

All models, baselines included, are decoded with Fast-dLLM confidence-threshold decoding (greedy, seed
42, block length 32). Sweeping the threshold gives one accuracy-vs-NFE curve per model, where NFE is
the mean number of forward passes per answer. `eval/sweep.sh` runs this sweep over canvas lengths
128/256/512 and thresholds 0.5–0.99, then prints accuracy and mean NFE for each setting:

```bash
cd eval

# TSD checkpoint
DATASET=gsm8k CHECKPOINT=../train/checkpoints/llada_gsm8k_L256/checkpoint-2000 bash sweep.sh

# Baseline: the base model itself under the same decoder
DATASET=gsm8k bash sweep.sh

# TSD on another base model: pass the MODEL_PATH that the config trained on
DATASET=sudoku MODEL_PATH=diffusion-reasoning/gdsd_sudoku_llada \
  CHECKPOINT=../train/checkpoints/gdsd_sudoku_L256/checkpoint-2000 bash sweep.sh
```

Supported `DATASET`s: `gsm8k`, `math` (MATH-500), `countdown`, `sudoku`, `humaneval`, `humanevalplus`, `mbpp`.
Other options, set as env vars:
- `GEN_LENGTHS`, `THRESHOLDS`, `NUM_GPUS`.
- `REMASKING`: `low_confidence` for fixed-step decoding (gen_length/2 steps), or `fast_dllm_entropy`
  for an entropy-based threshold. The paper uses the default `fast_dllm`.
- `EXTRA_ARGS`: passed to `eval.py`, e.g. `--limit 16` for a quick test, or `--save_trace` to store the
  step and confidence at which each token was committed.

Each generation file records the NFE per sample and per block. To re-score existing outputs, run
`python score.py <output dir>`.

The baselines in the paper use the same script:

| Baseline | `MODEL_PATH` |
|---|---|
| LLaDA-8B-Instruct | `GSAI-ML/LLaDA-8B-Instruct` (default) |
| dParallel | `Zigeng/dParallel-LLaDA-8B-instruct` |
| GDSD | `diffusion-reasoning/gdsd_countdown_llada`, `diffusion-reasoning/gdsd_sudoku_llada` |
| ESPO | `../train/checkpoints/base_models/espo_{countdown,code}_llada` |

Code benchmarks execute model-generated programs to run the unit tests, so run them in a sandboxed environment.

### Latency

`bench_latency.py` measures wall-clock time per answer for the base model, dParallel and a TSD checkpoint
on one GPU (batch size 1 at thresholds 0.8/0.9/0.95/0.99, batch size 8 at 0.9/0.99). The paper reports
batch size 1 on an A100-40GB.

```bash
cd eval
python bench_latency.py --task gsm8k --n 200 \
  --tsd_checkpoint ../train/checkpoints/llada_gsm8k_L256/checkpoint-2000 --out_dir latency_results/gsm8k
python bench_latency.py --task humaneval \
  --tsd_checkpoint ../train/checkpoints/llada_code_L256/checkpoint-2000 --out_dir latency_results/humaneval
```

The TSD adapter is kept unmerged, as in all other evaluations: merging a LoRA into bf16 weights rounds
away part of the update. Results are written to `<out_dir>/summary.csv`.


```bash
cd eval
python calib_matched_context.py --checkpoint ../train/checkpoints/llada_gsm8k_L256/checkpoint-2000 \
  --out_dir calib_results/gsm8k_L256
```

### Not included

This release does not include the LiveCodeBench evaluation, the SDTT baseline, or the experiments on
the uniform-state model Duo.

## Acknowledgements

This codebase builds on [d1](https://github.com/dllm-reasoning/d1) (diffu-GRPO training and evaluation
harness, Apache-2.0) and uses [Fast-dLLM](https://github.com/NVlabs/Fast-dLLM) confidence-threshold
decoding. We thank the authors of [LLaDA](https://github.com/ML-GSAI/LLaDA), ESPO, GDSD and
[dParallel](https://github.com/czg1225/dParallel) for releasing their models.

## Citation

```bibtex
@article{xu2026temporal,
  title={Temporal Self-Distillation: Faster Inference in Discrete Diffusion Language Models},
  author={Xu, Shijian and Miele, Andrea and Jazbec, Metod and Roth, Volker and Nalisnick, Eric and Bogunovic, Ilija},
  journal={arXiv preprint arXiv:2609.15177},
  year={2026}
}
```
