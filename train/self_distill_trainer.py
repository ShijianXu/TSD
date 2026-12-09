"""
SelfDistillTrainer: Trajectory-Internal Self-Distillation for Masked Diffusion LMs.

Core idea:
  At each masked position i, the model's prediction becomes sharper as more context
  is committed along the reverse process. The "commitment softmax" p_i^com — the
  model's prediction at i right before it is unmasked — serves as a teacher for all
  earlier (noisier) predictions at the same position on the same trajectory.

  The loss is weighted by V(y^0): raw correctness by default (only correct rollouts
  contribute), or signed group-relative advantages with sd_raw_rewards=False. The teacher
  needs no extra forwards: every p_i^com is cached from the rollout's forward pass.

Monte Carlo (MC) variant:
  Sample one diffusion step t per rollout. Run ONE gradient-enabled forward on
  trajectory_states[t], matching the NFE cost of wd1 / standard GRPO. The loss is the
  mean over sampled t (no scaling by T).
"""

import numpy as np
import warnings
from typing import Any, Callable, Optional, Union

import torch
import torch.nn.functional as F
import wandb
import os

from transformers import PreTrainedModel, PreTrainedTokenizerBase, TrainerCallback, Trainer
from datasets import Dataset, IterableDataset
from trl import GRPOTrainer
from trl.trainer.grpo_config import GRPOConfig
from trl.extras.profiling import profiling_decorator, profiling_context
from transformers.utils import is_peft_available
from torch import nn
from trl.import_utils import is_rich_available
from accelerate.utils import gather, gather_object
from trl.data_utils import is_conversational, maybe_apply_chat_template
from trl.models import unwrap_model_for_generation
from trl.trainer.utils import (
    print_prompt_completions_sample,
)

if is_peft_available():
    from peft import PeftConfig

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

# Number of top-K logits to cache per position for the commitment softmax.
DEFAULT_TOP_K_CACHE = 32


class SelfDistillTrainer(GRPOTrainer):
    """
    Self-Distillation Trainer for Masked Diffusion Language Models.

    Inherits directly from GRPOTrainer (TRL) and overrides generation and loss
    with a trajectory-internal KL distillation objective.

    New arguments (passed via DiffuGRPOConfig or sub-classed config):
        sd_top_k_cache (int): Top-K logits to cache for commitment softmax (default 32).
        sd_lambda (float): Weight on self-distillation loss relative to reward signal.
                           Set to 1.0 to use SD loss only (no PPO-clip term).
        sd_use_mc (bool): Use Monte Carlo step sampling (default True, recommended).
        sd_raw_rewards (bool): Self-distillation weight V(y^0). True (default) weights the KL
                           by the raw correctness reward {0, 2} (non-negative; only correct
                           rollouts contribute). False weights by signed group-relative
                           advantages (rewards - group mean), so below-average rollouts get an
                           anti-distillation gradient that counters entropy/length collapse.
        sd_divergence (str): 'kl' (default, reverse-KL KL(student||teacher), mode-seeking) or
                           'jsd' (generalized Jensen-Shannon, Agarwal et al. 2024; symmetric/
                           bounded). For 'jsd', sd_jsd_beta is SDPO's alpha coefficient.
        sd_jsd_beta (float): JSD mixing coefficient (default 0.5 = symmetric JSD).
        sd_teacher_reg (str): Teacher regularization (SDPO arXiv:2601.20802 §2.3, ported from
                           lasgroup/SDPO). 'none' (default) caches the raw self-teacher (original
                           behaviour). 'trust-region' caches, during generation, a teacher whose
                           logits are lerp(ref, student, sd_teacher_mix) = (1-mix)*p_init_logits
                           + mix*p_student_logits, with the frozen initial model (LoRA adapter
                           disabled). Keeps the teacher sharp and anchored to init so it cannot
                           drift with the student into collapse. One extra forward per gen step.
        sd_teacher_mix (float): Trust-region mixing coefficient (SDPO mix_coef, default 0.05).
                           Small => teacher ~ frozen init model; 1.0 => raw self-teacher.
    """

    def __init__(
        self,
        model,
        reward_funcs,
        args=None,
        train_dataset=None,
        eval_dataset=None,
        processing_class=None,
        reward_processing_classes=None,
        callbacks=None,
        optimizers=(None, None),
        peft_config=None,
        sd_top_k_cache: int = DEFAULT_TOP_K_CACHE,
        sd_lambda: float = 1.0,
        sd_use_mc: bool = True,
        sd_raw_rewards: bool = True,
        sd_divergence: str = "kl",
        sd_jsd_beta: float = 0.5,
        sd_teacher_reg: str = "none",
        sd_teacher_mix: float = 0.05,
        sd_train_threshold: float = 0.9,
        sd_mc_samples: int = 1,
        sd_length_penalty: float = 0.0,
        sd_length_target: int = 160,
        sd_reward_weighting: bool = True,
    ):
        super().__init__(
            model=model,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config,
        )
        self.sd_top_k_cache = sd_top_k_cache
        self.sd_lambda = sd_lambda
        self.sd_use_mc = sd_use_mc
        self.sd_raw_rewards = sd_raw_rewards
        if sd_divergence not in ("kl", "jsd"):
            raise ValueError(f"sd_divergence must be 'kl' or 'jsd', got {sd_divergence!r}")
        self.sd_divergence = sd_divergence
        self.sd_jsd_beta = sd_jsd_beta
        if sd_teacher_reg not in ("none", "trust-region"):
            raise ValueError(
                f"sd_teacher_reg must be 'none' or 'trust-region', got {sd_teacher_reg!r}"
            )
        self.sd_teacher_reg = sd_teacher_reg
        self.sd_teacher_mix = sd_teacher_mix

        # Confidence threshold for fast_dllm rollout decoding (args.remasking == "fast_dllm").
        self.sd_train_threshold = sd_train_threshold
        # Dream predicts token i+1 at position i; see _logits
        self.is_dream = getattr(model.config, "model_type", "").lower() == "dream"
        model_mask_id = getattr(model.config, "mask_token_id", None)
        if model_mask_id is not None and self.args.mask_id != model_mask_id:
            raise ValueError(f"model needs mask_id={model_mask_id}, got {self.args.mask_id}")

        # Number of MC timestep draws t per gradient update, averaged in compute_loss. 
        # K=1 (default): one draw per update. 
        # K>1: K independent draws averaged into a lower-variance estimate of E_t[loss_t] at K SD-forward+backward passes/update. 
        # sd_mc_samples=1 + num_iterations>1 same trajectory reused, but different t each update, inner off-policy updates.
        # sd_mc_samples=4 + num_iterations=1 => 4 independent t draws per update, inner on-policy updates.
        self.sd_mc_samples = max(1, int(sd_mc_samples))

        # down-weighted rollouts longer than sd_length_target
        # Only active with sd_raw_rewards=true; 0.0 (default) is a no-op.
        self.sd_length_penalty = float(sd_length_penalty)
        self.sd_length_target = int(sd_length_target)

        # Ablation: drop the reward signal from the SD loss entirely. 
        # True (default): sd_weights is the raw-correctness/advantage V(y^0) as before. 
        # False: sd_weights is overridden to 1.0 for every rollout (including wrong rollouts) in compute_loss
        self.sd_reward_weighting = sd_reward_weighting

        if self.num_iterations > 1:
            warnings.warn(
                "SelfDistillTrainer: num_iterations > 1 is supported but each iteration "
                "re-samples a new MC step t, so the trajectory data is reused across iterations. "
                "Consider num_iterations=1 (optionally with sd_mc_samples>1 to keep the "
                "per-trajectory t-coverage) for cleaner on-policy semantics."
            )

    # ------------------------------------------------------------------
    # Helpers brought in from DiffuGRPOTrainer (diffusion-specific utils).
    # forward_process / _get_per_token_logps are NOT needed here.
    # ------------------------------------------------------------------

    def _logits(self, model, x):
        """Logits where position j predicts token j (shifts Dream's outputs)."""
        logits = model(x).logits
        if self.is_dream:
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return logits

    def add_gumbel_noise(self, logits, temperature, dtype):
        """
        The Gumbel max is a method for sampling categorical distributions.
        According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
        Thus, we use float64.
        """
        if temperature == 0.0:
            return logits       # Skip noise when temperature is 0
        logits = logits.to(dtype)
        noise = torch.rand_like(logits, dtype=dtype)
        gumbel_noise = (-torch.log(noise)) ** temperature
        return logits.exp() / gumbel_noise

    def get_num_transfer_tokens(self, mask_index, steps):
        """
        Precompute the number of tokens to transition at each step.
        """
        mask_num = mask_index.sum(dim=1, keepdim=True)
        base = mask_num // steps
        remainder = mask_num % steps

        # Create tensor once and modify in-place
        num_transfer_tokens = base.expand(-1, steps).clone()

        # Handle remainder more efficiently
        if remainder.sum() > 0:
            indices = torch.arange(steps, device=mask_index.device)
            mask = indices.unsqueeze(0) < remainder
            num_transfer_tokens[mask] += 1
            
        return num_transfer_tokens.to(torch.int64)

    def _prepare_inputs(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        """
        Buffer generated completions across num_iterations inner updates so that
        generation (the expensive part) only runs once every num_iterations steps.
        """
        mode = "eval" if self.control.should_evaluate else "train"
        if mode == "train":
            if self.state.global_step % self.num_iterations == 0:
                inputs = self._generate_and_score_completions(inputs)
                self._buffered_inputs[self._step % self.args.gradient_accumulation_steps] = inputs
            else:
                inputs = self._buffered_inputs[self._step % self.args.gradient_accumulation_steps]
            self._step += 1
        else:
            inputs = self._generate_and_score_completions(inputs)
        return inputs

    # ------------------------------------------------------------------
    # Modified generation: caches commitment softmaxes + trajectory states
    # ------------------------------------------------------------------

    def generate_with_trajectory(
        self,
        model,
        prompt,
        steps=128,
        gen_length=128,
        block_length=128,
        temperature=0.0,
        cfg_scale=0.0,
        remasking="low_confidence",
        mask_id=126336,
        top_k_cache=DEFAULT_TOP_K_CACHE,
        threshold=0.9,
    ):
        """
        Drop-in replacement for `generate()` that additionally returns:

        trajectory_states: LongTensor [T+1, bs, seq_len]
            Full token-id states at each diffusion step (integers, cheap to store).
            trajectory_states[0]  = initial all-masked canvas  (= y^T in paper)
            trajectory_states[s]  = state after s denoising steps
            trajectory_states[T]  = final output               (= y^0 in paper)

        commit_softmax_values: FloatTensor [bs, gen_length, top_k_cache]
        commit_softmax_indices: LongTensor  [bs, gen_length, top_k_cache]
            Top-K softmax values/indices of p_i^com for each completion position i.
            p_i^com = the model's softmax at position i at the step when i was committed.

        commit_steps: LongTensor [bs, gen_length]
            The code-step index at which each completion position was committed.
            Positions never committed (shouldn't happen) are left as -1.

        block_of_step: LongTensor [T]
            The block index active at each denoising step. For fixed-step decoding this
            equals step // steps_per_block, but for fast_dllm decoding the number of steps
            per block is data-dependent, so the SD loss must read the block from here rather
            than dividing. Shared across the batch (lockstep stepping).

        remasking:
            'low_confidence'/'random' -> fixed-step decoding (exactly steps_per_block steps
            per block, fixed #tokens committed per step). 'fast_dllm' -> confidence-threshold
            decoding: commit every masked position whose (sampled-token) confidence exceeds
            `threshold`, with a per-row argmax fallback so >=1 token commits each step; the
            number of steps per block is therefore variable.
        """
        if self.sd_teacher_reg == "trust-region" and cfg_scale > 0.0:
            raise NotImplementedError(
                "trust-region teacher is not implemented together with cfg_scale > 0."
            )
        with torch.amp.autocast('cuda', enabled=True):
            bs = prompt.shape[0]
            dtype = model.dtype
            prompt_len = prompt.shape[1]
            seq_len = prompt_len + gen_length
            device = model.device

            x = torch.full((bs, seq_len), mask_id, dtype=torch.long, device=device)
            x[:, :prompt_len] = prompt.clone()

            assert gen_length % block_length == 0
            num_blocks = gen_length // block_length
            steps_per_block = max(1, steps // num_blocks)

            # trajectory_states[0] = initial state (all completion positions masked)
            trajectory_states = [x.clone()]

            # Storage for commitment softmaxes (top-K approximation)
            commit_softmax_values = torch.zeros(
                bs, gen_length, top_k_cache, device=device, dtype=torch.float32
            )
            commit_softmax_indices = torch.zeros(
                bs, gen_length, top_k_cache, device=device, dtype=torch.long
            )
            commit_steps = torch.full((bs, gen_length), -1, dtype=torch.long, device=device)

            global_step = 0
            block_of_step = []  # block index active at each denoising step (len == T)

            for num_block in range(num_blocks):
                start_idx = prompt_len + num_block * block_length
                end_idx = prompt_len + (num_block + 1) * block_length

                block_mask_index = x[:, start_idx:end_idx] == mask_id
                if remasking == "fast_dllm":
                    # Confidence-threshold decoding: the number of steps is data-dependent.
                    # Each step commits >=1 token per row (argmax fallback), so a block of
                    # block_length tokens is fully decoded in at most block_length steps.
                    num_transfer_tokens = None
                    max_block_steps = block_length
                else:
                    num_transfer_tokens = self.get_num_transfer_tokens(block_mask_index, steps_per_block)
                    max_block_steps = steps_per_block

                for i in range(max_block_steps):
                    torch.cuda.empty_cache()
                    mask_index = x == mask_id

                    with torch.amp.autocast('cuda', enabled=self.args.fp16):
                        # --- Forward pass (same as parent generate) ---
                        if cfg_scale > 0.0:
                            prompt_position = torch.arange(seq_len, device=device) < prompt_len
                            un_x = x.clone()
                            un_x[:, prompt_position] = mask_id
                            x_ = torch.cat([x, un_x], dim=0)
                            logits = self._logits(model, x_)
                            logits, un_logits = torch.chunk(logits, 2, dim=0)
                            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                        else:
                            logits = self._logits(model, x)  # [bs, seq_len, V]

                        # Commitment softmax for completion positions (before committing)
                        # p_i^com = softmax(logits[:, prompt_len+i, :]) at this step
                        completion_logits = logits[:, prompt_len:, :].float()       # [bs, gen_len, V]
                        if self.sd_teacher_reg == "trust-region":
                            # SDPO trust-region teacher (arXiv:2601.20802 §2.3): 
                            #   teacher_logits = lerp(ref, student, mix) = (1-mix)*ref + mix*student
                            # One extra forward per step.
                            with self.accelerator.unwrap_model(model).disable_adapter():
                                ref_logits = self._logits(model, x)                        # [bs, seq_len, V]
                            teacher_logits = torch.lerp(
                                ref_logits[:, prompt_len:, :].float(),
                                completion_logits,
                                self.sd_teacher_mix,
                            )                                                       # [bs, gen_len, V]
                            completion_softmax = F.softmax(teacher_logits, dim=-1)  # regularized teacher
                            del ref_logits, teacher_logits
                        else:
                            completion_softmax = F.softmax(completion_logits, dim=-1)   # self-teacher

                        # --- Sampling ---
                        # use fp32 noise as in eval; bf16 distorts T>0 sampling
                        logits_with_noise = self.add_gumbel_noise(
                            logits[:, prompt_len:], temperature=temperature, dtype=torch.float32
                        )                                                   # [bs, gen_len, V]
                        if self.is_dream:
                            # Dream's lm_head is padded past the tokenizer (152064 vs 151667); those ids don't decode
                            logits_with_noise[..., len(self.processing_class):] = -np.inf
                        x0 = x.clone()
                        x0[:, prompt_len:] = torch.argmax(logits_with_noise, dim=-1)  # [bs, seq_len]
                        del logits_with_noise

                        if remasking in ("low_confidence", "fast_dllm"):
                            p = F.softmax(logits.to(dtype), dim=-1)         # [bs, seq_len, V]
                            x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)  # [bs, seq_len], prob of sampled token
                        elif remasking == "random":
                            x0_p = torch.rand(x0.shape, device=device)
                        else:
                            raise NotImplementedError(remasking)

                        # get confidence at masked positions only
                        x0_p[:, end_idx:] = -np.inf
                        x0 = torch.where(mask_index, x0, x)
                        confidence = torch.where(
                            mask_index, x0_p, torch.full_like(x0_p, -np.inf)
                        )

                        # Determine which tokens to transfer from x0 to x.
                        transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                        if remasking == "fast_dllm":
                            # Fast-dLLM: commit every masked position whose confidence exceeds `threshold`. 
                            # If a row has none above threshold but still has masked positions, commit its single highest-confidence one.
                            for j in range(bs):
                                conf_j = confidence[j]
                                above = conf_j > threshold
                                if above.any():
                                    transfer_index[j] = above
                                elif torch.isfinite(conf_j).any():
                                    transfer_index[j, torch.argmax(conf_j)] = True
                        else:
                            # Fixed-step low_confidence / random: commit the top-k most confident
                            # masked positions, with k = num_transfer_tokens[j, i].
                            for j in range(bs):
                                num_tokens = num_transfer_tokens[j, i].item()
                                if num_tokens > 0:
                                    _, sel = torch.topk(confidence[j], k=num_tokens)
                                    transfer_index[j, sel] = True

                        # --- Cache p_i^com for positions being committed NOW ---
                        # transfer_index[:, prompt_len:] marks which completion positions
                        # are being committed at this step => their commitment softmax
                        # is the current completion_softmax at those positions.
                        completion_transfer = transfer_index[:, prompt_len:]  # [bs, gen_len]
                        if top_k_cache > 0:
                            topk_vals, topk_idx = torch.topk(
                                completion_softmax, k=top_k_cache, dim=-1
                            )  # both [bs, gen_len, top_k]
                            for b in range(bs):
                                pos = completion_transfer[b].nonzero(as_tuple=True)[0]
                                if len(pos) > 0:
                                    commit_softmax_values[b, pos] = topk_vals[b, pos]   # Cache top-K softmax values for these positions
                                    commit_softmax_indices[b, pos] = topk_idx[b, pos]   # Cache top-K indices for these positions
                                    commit_steps[b, pos] = global_step              # Cache the step at which these positions are committed 

                        # Update x with sampled tokens at transfer_index positions
                        # then go to next step of diffusion process
                        x[transfer_index] = x0[transfer_index]
                        del x0, confidence, transfer_index

                    # Save token-id state AFTER this denoising step
                    trajectory_states.append(x.clone())
                    block_of_step.append(num_block)
                    global_step += 1

                    # Fast-dLLM: stop early once every row has fully decoded this block.
                    if remasking == "fast_dllm" and not (x[:, start_idx:end_idx] == mask_id).any():
                        break

            # Stack to [T+1, bs, seq_len]
            trajectory_states = torch.stack(trajectory_states, dim=0)
            block_of_step = torch.tensor(block_of_step, dtype=torch.long, device=device)  # [T]

            return (
                x, trajectory_states, commit_softmax_values, commit_softmax_indices,
                commit_steps, block_of_step,
            )

    # ------------------------------------------------------------------
    # Override _generate_and_score_completions to use new generate
    # ------------------------------------------------------------------

    def _generate_and_score_completions(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device

        prompts = [x["prompt"] for x in inputs]
        prompts_text = [
            maybe_apply_chat_template(example, self.processing_class)["prompt"]
            for example in inputs
        ]
        prompt_inputs = self.processing_class(
            text=prompts_text,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        prompt_inputs = Trainer._prepare_inputs(self, prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        gen_length = self.args.max_completion_length
        block_length = self.args.block_length
        steps = self.args.diffusion_steps
        temperature = self.args.temperature or 0.0
        cfg_scale = self.args.cfg_scale

        # ---------- Generation with trajectory caching ----------
        with unwrap_model_for_generation(self.model_wrapped, self.accelerator) as unwrapped_model:
            generation_batch_size = self.args.generation_batch_size
            # fast_dllm uses a data-dependent denoising schedule shared across the batch
            # (block_of_step / commit_steps are per-step indices). Splitting the per-device
            # batch into multiple generation sub-batches would give them inconsistent
            # schedules that cannot be concatenated, so require a single sub-batch.
            if self.args.remasking == "fast_dllm" and prompt_ids.size(0) > generation_batch_size:
                raise ValueError(
                    "fast_dllm rollout decoding needs the whole per-device batch generated "
                    f"in one call (shared denoising schedule). Set generation_batch_size "
                    f">= per-device batch ({prompt_ids.size(0)}); got {generation_batch_size}."
                )
            all_final_ids = []
            all_traj_states = []
            all_commit_vals = []
            all_commit_idx = []
            all_commit_steps = []
            all_block_of_step = []

            # Generation needs no gradients; the SD loss re-runs ONE forward with grad in _sd_loss_at_step. 
            # Without no_grad here, PyTorch retains activations for all T denoising steps (~T * 340 MB for 8B model).
            with torch.no_grad():
                for i in range(0, prompt_ids.size(0), generation_batch_size):
                    end_i = min(i + generation_batch_size, prompt_ids.size(0))
                    batch_prompt_ids = prompt_ids[i:end_i]

                    final_ids, traj_states, c_vals, c_idx, c_steps, blk_of_step = (
                        self.generate_with_trajectory(
                            model=unwrapped_model,
                            prompt=batch_prompt_ids,
                            steps=steps,
                            gen_length=gen_length,
                            block_length=block_length,
                            temperature=temperature,
                            cfg_scale=cfg_scale,
                            remasking=self.args.remasking,
                            mask_id=self.args.mask_id,
                            top_k_cache=self.sd_top_k_cache,
                            threshold=self.sd_train_threshold,
                        )
                    )
                    all_final_ids.append(final_ids)         # [bs_i, seq_len]
                    all_traj_states.append(traj_states)     # [T+1, bs_i, seq_len]
                    all_commit_vals.append(c_vals)          # [bs_i, gen_len, top_k]
                    all_commit_idx.append(c_idx)            # [bs_i, gen_len, top_k]
                    all_commit_steps.append(c_steps)        # [bs_i, gen_len]
                    all_block_of_step.append(blk_of_step)   # [T]

                    del batch_prompt_ids
                    torch.cuda.empty_cache()

        prompt_completion_ids = torch.cat(all_final_ids, dim=0)   # [bs, seq_len]

        # Trajectory: cat along batch dim for each time step
        # all_traj_states[i] has shape [T+1, bs_i, seq_len]; cat on dim=1
        trajectory_states = torch.cat(all_traj_states, dim=1)     # [T+1, bs, seq_len]
        commit_softmax_values = torch.cat(all_commit_vals, dim=0)  # [bs, gen_len, top_k]
        commit_softmax_indices = torch.cat(all_commit_idx, dim=0)  # [bs, gen_len, top_k]
        commit_steps = torch.cat(all_commit_steps, dim=0)          # [bs, gen_len]
        # block_of_step is shared across the batch (lockstep schedule). Fixed-step sub-batches
        # all share the same schedule; fast_dllm is single-sub-batch (guarded above). Take the
        # first; all_traj_states having been cat-able on dim=1 already implies equal T.
        block_of_step = all_block_of_step[0]                        # [T]

        # ---------- Extract completions ----------
        prompt_length = prompt_ids.size(1)
        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]

        # Mask tokens after first EOS (EOS itself kept).
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        seq_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (seq_indices <= eos_idx.unsqueeze(1)).int()

        # ---------- Reward computation ----------
        completions_text = self.processing_class.batch_decode(
            completion_ids, skip_special_tokens=True
        )
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):
                reward_func_name = f"reward {reward_func.config._name_or_path.split('/')[-1]}"
            else:
                reward_func_name = reward_func.__name__
            with profiling_context(self, reward_func_name):
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                if reward_func_name == "coding_reward_func":
                    reward_kwargs["cwd_path"] = os.path.join(
                        self.args.output_dir, "execution_files"
                    )
                output_reward_func = reward_func(
                    prompts=prompts,
                    completions=completions,
                    step=self._step,
                    run_name=self.args.output_dir,
                    **reward_kwargs,
                )
                output_reward_func = [
                    r if r is not None else torch.nan for r in output_reward_func
                ]
                rewards_per_func[:, i] = torch.tensor(
                    output_reward_func, dtype=torch.float32, device=device
                )

        rewards_per_func = gather(rewards_per_func)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        # ---------- Group-relative advantages (as in d1's diffu-GRPO) ----------
        # Mean-centred GRPO advantage (no std normalisation, matching d1's diffu-GRPO),
        # computed on the gathered composite reward so each group spans all generations of a
        # prompt. Used as the signed self-distillation weight V(y^0) when sd_raw_rewards=False.
        mean_grouped_rewards = (
            rewards.view(-1, self.num_generations)
            .mean(dim=1)
            .repeat_interleave(self.num_generations, dim=0)
        )
        advantages = rewards - mean_grouped_rewards  # [total_bs], signed

        # ---------- Correctness-only reward for distillation weighting ----------
        # Find the correctness reward function (binary 0/1). If none has "correctness"
        # in its name (e.g. single-reward tasks like countdown/sudoku), fall back to
        # the composite reward as it is already purely correctness.
        correctness_idx = None
        for i, rf in enumerate(self.reward_funcs):
            fname = rf.__name__ if not isinstance(rf, nn.Module) else rf.config._name_or_path
            if "correctness" in fname:
                correctness_idx = i
                break
        if correctness_idx is not None:
            correctness_rewards = rewards_per_func[:, correctness_idx]
        else:
            correctness_rewards = rewards  # single-reward task, already correctness

        # For logging only
        std_grouped = rewards.view(-1, self.num_generations).std(dim=1)
        std_grouped = std_grouped.repeat_interleave(self.num_generations, dim=0)
        zero_std_count = (std_grouped < 1e-6).sum().item()
        zero_std_ratio = zero_std_count / std_grouped.size(0) if std_grouped.size(0) > 0 else 0.0

        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        correctness_rewards = correctness_rewards[process_slice]  # [bs]
        advantages = advantages[process_slice]  # [bs], signed

        # ---------- Length-graded SD weight ----------
        # Down-weight correct rollouts longer than sd_length_target: factor 1.0 up to the target,
        # then linear to (1 - sd_length_penalty) at the canvas cap, floored at 0. Penalty 0 = off.
        length_factor_mean = 1.0
        if getattr(self, "sd_length_penalty", 0.0) > 0.0 and self.sd_raw_rewards:
            gen_len = completion_mask.size(1)
            lengths = completion_mask.sum(dim=1).float()                      # [bs], up to first EOS
            target = float(self.sd_length_target)
            excess = (lengths - target).clamp(min=0.0)                        # [bs]
            denom = max(1.0, float(gen_len) - target)
            length_factor = (1.0 - self.sd_length_penalty * excess / denom).clamp(min=0.0)  # [bs]
            correctness_rewards = correctness_rewards * length_factor
            length_factor_mean = length_factor.mean().item()

        # ---------- Logging ----------
        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode].setdefault("sd_length_factor", []).append(length_factor_mean)
        completion_length = (
            self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        )
        self._metrics[mode]["completion_length"].append(completion_length)
        self._metrics[mode]["zero_std_ratio"].append(zero_std_ratio)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):
                fname = reward_func.config._name_or_path.split("/")[-1]
            else:
                fname = reward_func.__name__
            self._metrics[mode][f"rewards/{fname}"].append(
                torch.nanmean(rewards_per_func[:, i]).item()
            )
        self._metrics[mode]["reward"].append(rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped.mean().item())

        # Mean NFE per rollout = last commit step + 1.
        nfe_per_rollout = commit_steps.max(dim=1).values.float() + 1.0          # [bs]
        mean_nfe = self.accelerator.gather_for_metrics(nfe_per_rollout).mean().item()
        self._metrics[mode].setdefault("nfe", []).append(mean_nfe)

        if self.log_completions and self.state.global_step % self.args.logging_steps == 0:
            prompts_to_log = gather_object(prompts_text)
            completions_to_log = gather_object(completions_text)
            if self.accelerator.is_main_process:
                if is_rich_available():
                    print_prompt_completions_sample(
                        prompts_to_log,
                        completions_to_log,
                        rewards.tolist(),
                        self.state.global_step,
                    )
                if (
                    self.args.report_to
                    and "wandb" in self.args.report_to
                    and wandb.run is not None
                ):
                    import pandas as pd
                    table = {
                        "step": [str(self.state.global_step)] * len(rewards),
                        "prompt": prompts_to_log,
                        "completion": completions_to_log,
                        "reward": rewards.tolist(),
                    }
                    wandb.log({"completions": wandb.Table(dataframe=pd.DataFrame(table))})

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "correctness_rewards": correctness_rewards,         # [bs], raw correctness {0,2}
            "advantages": advantages,                           # [bs], signed group-relative
            # Trajectory data for self-distillation
            "trajectory_states": trajectory_states,            # [T+1, bs, seq_len]
            "commit_softmax_values": commit_softmax_values,    # [bs, gen_len, top_k]
            "commit_softmax_indices": commit_softmax_indices,  # [bs, gen_len, top_k]
            "commit_steps": commit_steps,                      # [bs, gen_len]
            "block_of_step": block_of_step,                    # [T]
        }

    # ------------------------------------------------------------------
    # Self-distillation loss (MC variant)
    # ------------------------------------------------------------------

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Monte Carlo trajectory-internal self-distillation loss.

        For each rollout:
          1. Sample one diffusion step t_b ~ U{0, T-1} independently per sample.
          2. Run ONE gradient-enabled forward on trajectory_states[t_b, b] (the state
             BEFORE denoising step t, i.e. y^{t+1} in paper notation).
          3. For every completion position i that:
               - is still masked at trajectory_states[t]   (commit_steps[i] > t)
               - has a valid commitment teacher             (commit_steps[i] >= 0)
               - is within the completion                   (up to the first EOS)
               - is in the same block as t
             compute D(student_pred_i, sg[p_i^com]), D = KL or JSD per sd_divergence.
          4. Weight by V(y^0) and average. With sd_raw_rewards=True this is the raw
             correctness reward (2.0 correct, 0.0 wrong), so only correct rollouts
             contribute. With sd_raw_rewards=False it is the signed group-relative
             advantage, so below-average rollouts contribute a negative (anti-distillation)
             gradient and all rollouts shape the update.

        Gradient signal is dense: at each sampled t, all still-masked positions of
        contributing rollouts are used, placing more signal on early decisions
        (many positions masked).
        """
        if return_outputs:
            raise ValueError("SelfDistillTrainer does not support returning outputs")

        prompt_ids = inputs["prompt_ids"]                          # [bs, prompt_len]
        completion_mask = inputs["completion_mask"]              # [bs, gen_len]
        correctness_rewards = inputs["correctness_rewards"]      # [bs], raw correctness {0,2}
        advantages = inputs["advantages"]                        # [bs], signed group-relative

        # Self-distillation weight V(y^0)
        # Either raw correctness {0,2} or signed group-relative advantage.
        sd_weights = correctness_rewards if self.sd_raw_rewards else advantages
        
        # Ablation: no reward-weighted multiplication -- every rollout weighted 1.0, regardless
        # of correctness/advantage. See __init__ docstring for sd_reward_weighting.
        raw_rewards_for_step = self.sd_raw_rewards
        if not self.sd_reward_weighting:
            sd_weights = torch.ones_like(sd_weights)
            raw_rewards_for_step = False  # don't gate contributing positions by weights != 0

        trajectory_states = inputs["trajectory_states"]          # [T+1, bs, seq_len]
        commit_softmax_values = inputs["commit_softmax_values"]  # [bs, gen_len, top_k]
        commit_softmax_indices = inputs["commit_softmax_indices"]# [bs, gen_len, top_k]
        commit_steps = inputs["commit_steps"]                    # [bs, gen_len]
        # Block index of each step; needed for fast_dllm (variable steps per block)
        block_of_step = inputs.get("block_of_step", None)        # [T] or None

        T = trajectory_states.shape[0] - 1   # total number of denoising steps
        bs, gen_len = commit_steps.shape
        prompt_len = prompt_ids.shape[1]
        device = prompt_ids.device

        block_length = self.args.block_length
        num_blocks = max(1, gen_len // block_length)
        steps_per_block = max(1, T // num_blocks)

        # --- MC estimate of E_t[loss_t]: average over K = sd_mc_samples draws of t per rollout ---
        dead_frac = None
        if self.sd_use_mc and self.args.remasking == "fast_dllm" and block_of_step is not None:
            # Steps where a rollout has already finished its block give no gradient ("dead");
            # their fraction is logged as a diagnostic.
            _, dead_frac = self._valid_step_mask(
                commit_steps, completion_mask, block_of_step, T, block_length
            )

        if self.sd_use_mc:
            step_losses = []
            step_policy_kls = []
            for _ in range(self.sd_mc_samples):
                t_sampled = torch.randint(0, T, (bs,), device=device)  # [bs]
                step_loss, step_policy_kl = self._sd_loss_at_step(
                    model, trajectory_states, commit_softmax_values, commit_softmax_indices,
                    commit_steps, completion_mask, sd_weights, prompt_len, t_sampled,
                    steps_per_block, block_length, raw_rewards_for_step, block_of_step,
                )
                step_losses.append(step_loss)
                step_policy_kls.append(step_policy_kl)
            # Mean (not sum) over K = sd_mc_samples draws; K graphs held until backward (~K x memory)
            loss = torch.stack(step_losses).mean()
            policy_kl_mean = torch.stack(step_policy_kls).mean()
        else:
            # Full sum over all t (expensive, for ablation only)
            # Sum over all steps (no MC) — O(T) forwards with gradients
            total_loss = torch.tensor(0.0, device=device, requires_grad=True)
            total_policy_kl = torch.tensor(0.0, device=device)
            for t_val in range(T):
                t_vec = torch.full((bs,), t_val, device=device)
                step_loss, step_policy_kl = self._sd_loss_at_step(
                    model, trajectory_states, commit_softmax_values, commit_softmax_indices,
                    commit_steps, completion_mask, sd_weights, prompt_len, t_vec,
                    steps_per_block, block_length, raw_rewards_for_step, block_of_step,
                )
                total_loss = total_loss + step_loss
                total_policy_kl = total_policy_kl + step_policy_kl
            # loss = total_loss
            loss = total_loss / T  # Average over steps to keep scale consistent
            policy_kl_mean = total_policy_kl / T

        # --- Logging ---
        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode].setdefault("sd_loss", []).append(
            self.accelerator.gather_for_metrics(loss.detach()).mean().item()
        )
        self._metrics[mode].setdefault("sd_weight_mean", []).append(
            self.accelerator.gather_for_metrics(sd_weights.detach().float()).mean().item()
        )
        if dead_frac is not None:
            # Fraction of (rollout, step) pairs with no gradient under uniform t
            self._metrics[mode].setdefault("sd_dead_rollout_frac", []).append(dead_frac)
        # KL(student || frozen ref) over still-masked positions; 0 when beta == 0
        self._metrics[mode].setdefault("sd_policy_kl", []).append(
            self.accelerator.gather_for_metrics(policy_kl_mean.detach()).mean().item()
        )

        return loss

    def _valid_step_mask(self, commit_steps, completion_mask, block_of_step, T, block_length):
        """Mark which denoising steps give each rollout a nonzero SD gradient.

        Args:
            commit_steps (LongTensor [bs, gen_len]): step at which each position was committed (-1 if never).
            completion_mask (Tensor [bs, gen_len]): 1 for positions up to the first EOS.
            block_of_step (LongTensor [T]): block index active at each step.
            T (int): total number of denoising steps.
            block_length (int): tokens per block.

        Returns:
            valid_step (BoolTensor [bs, T]): True if rollout b still has a masked position in step t's block.
            dead_frac (float): fraction of (b, t) pairs that are False.
        """
        device = commit_steps.device
        bs, gen_len = commit_steps.shape
        num_blocks = max(1, gen_len // block_length)
        pos_block = torch.arange(gen_len, device=device) // block_length  # [gen_len]

        # commit step per completion position; -1 for non-completion / never-committed positions.
        cs = commit_steps.clone()
        cs[~completion_mask.bool()] = -1
        cs[commit_steps < 0] = -1
        block_max = torch.full((bs, num_blocks), -1, dtype=torch.long, device=device)
        for k in range(num_blocks):
            sel = pos_block == k
            if sel.any():
                block_max[:, k] = cs[:, sel].max(dim=1).values  # [bs]; -1 if block empty

        steps = torch.arange(T, device=device)                  # [T]
        bmc_at_step = block_max[:, block_of_step[:T]]            # [bs, T]: block-max for each step
        valid_step = bmc_at_step > steps.unsqueeze(0)           # [bs, T] bool
        dead_frac = (1.0 - valid_step.float().mean()).item()
        return valid_step, dead_frac

    def _sd_loss_at_step(
        self,
        model,
        trajectory_states,      # [T+1, bs, seq_len]
        commit_softmax_values,  # [bs, gen_len, top_k]
        commit_softmax_indices, # [bs, gen_len, top_k]
        commit_steps,           # [bs, gen_len]
        completion_mask,        # [bs, gen_len]
        weights,                # [bs], V(y^0): raw correctness {0,2} or signed advantages
        prompt_len: int,
        t: torch.Tensor,        # [bs] — per-sample step index
        steps_per_block: int,   # steps allocated per block (fixed-step only)
        block_length: int,      # tokens per block
        raw_rewards: bool = True,  # True: weights are raw correctness; False: signed advantages
        block_of_step: torch.Tensor = None,  # [T] per-step block index (required for fast_dllm)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """SD loss on the state before step t[b] (trajectory_states[t[b], b]).

        Supervises positions still masked at t, with a teacher, inside the completion, and in
        t's block (later blocks are all-mask at t, so their context wouldn't match the teacher's).

        Returns:
            loss: SD divergence + beta * KL(student || ref); the backward target.
            policy_kl_raw: unweighted KL(student || ref), for logging (0 if beta == 0).
        """
        device = trajectory_states.device
        bs, gen_len = commit_steps.shape

        # Gather per-sample state: state[b] = trajectory_states[t[b], b]
        state = trajectory_states[t, torch.arange(bs, device=device)]  # [bs, seq_len]

        # Forward with gradients
        logits = self._logits(model, state)  # [bs, seq_len, vocab]
        completion_logits = logits[:, prompt_len:, :].float()  # [bs, gen_len, vocab]
        student_log_softmax = F.log_softmax(completion_logits, dim=-1)  # [bs, gen_len, vocab]

        in_completion = completion_mask.bool()  # up to first EOS

        # --- beta * KL(student || frozen init) over all still-masked completion positions ---
        # Regularizes the policy itself (sd_teacher_reg only regularizes the teacher); skipped if beta == 0.
        policy_kl_contrib = student_log_softmax.sum() * 0.0  # zero, DDP-safe default (beta-weighted)
        policy_kl_raw = policy_kl_contrib.detach()  # unweighted KL(student||ref), for logging only
        if self.beta != 0.0:
            with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
                ref_logits = self._logits(model, state)  # [bs, seq_len, vocab]
            ref_log_softmax = F.log_softmax(
                ref_logits[:, prompt_len:, :].float(), dim=-1
            )  # [bs, gen_len, vocab]
            student_probs_full = student_log_softmax.exp()
            kl_per_position = (
                student_probs_full * (student_log_softmax - ref_log_softmax)
            ).sum(dim=-1)  # [bs, gen_len], KL(student || ref)
            still_masked = state[:, prompt_len:] == self.args.mask_id  # [bs, gen_len]
            policy_mask = still_masked & in_completion
            num_policy = policy_mask.float().sum().clamp(min=1.0)
            policy_kl_mean = (kl_per_position * policy_mask.float()).sum() / num_policy
            policy_kl_contrib = policy_kl_contrib + self.beta * policy_kl_mean
            policy_kl_raw = policy_kl_mean.detach()

        # Block of each sampled t (division only valid for fixed-step decoding)
        if block_of_step is not None:
            t_block = block_of_step[t]  # [bs]
        else:
            t_block = t // steps_per_block  # [bs]

        # Which block does each completion position belong to?
        pos_block = torch.arange(gen_len, device=device) // block_length  # [gen_len]

        # Restrict to positions in the same block as t: avoids cross-block context mismatch
        same_block = (pos_block.unsqueeze(0) == t_block.unsqueeze(1))  # [bs, gen_len]

        # Valid positions: masked at this step, teacher available, same block as t
        valid_mask = (
            (commit_steps > t.unsqueeze(1))  # [bs,1] broadcast: still masked at t[b]
            & (commit_steps >= 0)            # teacher exists (was committed at some step)
            & in_completion                  # within completion (or whole canvas if include_padding)
            & same_block                     # same block as sampled step t
        )  # [bs, gen_len]

        if not valid_mask.any():
            # Return a graph-connected zero: a detached one makes this rank skip backward and hangs DDP
            return policy_kl_contrib, policy_kl_raw

        # --- Teacher: cached commit softmax, top-K only (not renormalized) ---
        # Divergences below sum over these K tokens; mass outside top-K is ignored.
        teacher_probs = commit_softmax_values.float()                       # [bs, gen_len, top_k]
        teacher_log_probs = torch.log(teacher_probs.clamp(min=1e-10))       # [bs, gen_len, top_k]

        # Student log-probs / probs at the teacher's top-K token positions (carry gradient).
        student_log_probs_topk = torch.gather(
            student_log_softmax,              # [bs, gen_len, vocab]
            dim=-1,
            index=commit_softmax_indices,     # [bs, gen_len, top_k]
        )  # [bs, gen_len, top_k]
        student_probs_topk = student_log_probs_topk.exp()               # [bs, gen_len, top_k]

        # --- Per-position divergence on the top-K support ---
        if self.sd_divergence == "jsd":
            # Generalized JSD (Agarwal et al. 2024), b = sd_jsd_beta (not the policy-KL beta):
            #   M = b*teacher + (1-b)*student
            #   JSD = b*KL(teacher||M) + (1-b)*KL(student||M)
            b = self.sd_jsd_beta
            m_probs = b * teacher_probs + (1.0 - b) * student_probs_topk
            m_log_probs = torch.log(m_probs.clamp(min=1e-10))
            kl_teacher_m = (teacher_probs * (teacher_log_probs - m_log_probs)).sum(dim=-1)
            kl_student_m = (student_probs_topk * (student_log_probs_topk - m_log_probs)).sum(dim=-1)
            div_per_position = b * kl_teacher_m + (1.0 - b) * kl_student_m  # [bs, gen_len]
        else:
            # Reverse-KL KL(student || teacher), weighted by student probs (original behaviour).
            div_per_position = (
                student_probs_topk * (student_log_probs_topk - teacher_log_probs)
            ).sum(dim=-1)  # [bs, gen_len]

        # --- Weight by V(y^0), average over contributing positions ---
        # raw_rewards=True : weights {0,2}; average over valid positions of correct rollouts.
        # raw_rewards=False: signed advantages; average over all valid positions.
        div_weighted = div_per_position * weights.float().unsqueeze(1)  # [bs, gen_len]
        div_masked = div_weighted * valid_mask.float()

        if raw_rewards:
            contrib_mask = valid_mask & (weights != 0).unsqueeze(1)
        else:
            contrib_mask = valid_mask
        num_valid = contrib_mask.float().sum().clamp(min=1.0)
        loss = div_masked.sum() / num_valid

        return loss + policy_kl_contrib, policy_kl_raw
