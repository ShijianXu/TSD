"""RFT baseline: TSD's rollouts, verifier and length-aware weights V(y^0), but the standard MDM loss on y^0."""

import torch
import torch.nn.functional as F
from trl.extras.profiling import profiling_decorator

from self_distill_trainer import SelfDistillTrainer


class RFTTrainer(SelfDistillTrainer):
    """Rejection-sampling fine-tuning control; only compute_loss differs from SelfDistillTrainer."""

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Reward-weighted MDM loss on y^0, averaged over sd_mc_samples mask draws."""
        if return_outputs:
            raise ValueError("RFTTrainer does not support returning outputs")

        prompt_ids = inputs["prompt_ids"]                  # [bs, prompt_len]
        completion_ids = inputs["completion_ids"]          # [bs, gen_len]
        completion_mask = inputs["completion_mask"]        # [bs, gen_len]

        # Same weights as TSD: raw correctness x length factor, or signed advantages
        weights = inputs["correctness_rewards"] if self.sd_raw_rewards else inputs["advantages"]
        raw_rewards = self.sd_raw_rewards
        if not self.sd_reward_weighting:
            weights = torch.ones_like(weights)
            raw_rewards = False

        losses, policy_kls = [], []
        for _ in range(self.sd_mc_samples):
            loss_k, kl_k = self._mdm_loss(
                model, prompt_ids, completion_ids, completion_mask, weights, raw_rewards
            )
            losses.append(loss_k)
            policy_kls.append(kl_k)
        loss = torch.stack(losses).mean()
        policy_kl_mean = torch.stack(policy_kls).mean()

        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode].setdefault("mdm_loss", []).append(
            self.accelerator.gather_for_metrics(loss.detach()).mean().item()
        )
        self._metrics[mode].setdefault("sd_weight_mean", []).append(
            self.accelerator.gather_for_metrics(weights.detach().float()).mean().item()
        )
        self._metrics[mode].setdefault("sd_policy_kl", []).append(
            self.accelerator.gather_for_metrics(policy_kl_mean.detach()).mean().item()
        )
        return loss

    def _mdm_loss(self, model, prompt_ids, completion_ids, completion_mask, weights, raw_rewards):
        """One MC draw of the MDM loss + beta * KL(student || frozen init); returns (loss, raw KL)."""
        device = completion_ids.device
        bs, gen_len = completion_ids.shape
        prompt_len = prompt_ids.size(1)

        # Forward process: t ~ U(eps, 1), mask each completion token w.p. t
        eps = 1e-3
        t = (1 - eps) * torch.rand(bs, device=device) + eps                        # [bs]
        masked = torch.rand(bs, gen_len, device=device) < t.unsqueeze(1)           # [bs, gen_len]
        noisy = torch.where(masked, torch.full_like(completion_ids, self.args.mask_id), completion_ids)
        state = torch.cat([prompt_ids, noisy], dim=1)                              # [bs, seq_len]

        logits = self._logits(model, state)
        log_softmax = F.log_softmax(logits[:, prompt_len:, :].float(), dim=-1)     # [bs, gen_len, vocab]
        in_completion = completion_mask.bool()  # up to first EOS, as in TSD

        # beta * KL(student || frozen init) over masked positions, as in TSD
        policy_kl_contrib = log_softmax.sum() * 0.0  # zero, DDP-safe default
        policy_kl_raw = policy_kl_contrib.detach()
        if self.beta != 0.0:
            with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
                ref_logits = self._logits(model, state)
            ref_log_softmax = F.log_softmax(ref_logits[:, prompt_len:, :].float(), dim=-1)
            kl_per_position = (log_softmax.exp() * (log_softmax - ref_log_softmax)).sum(dim=-1)
            policy_mask = (masked & in_completion).float()
            policy_kl_mean = (kl_per_position * policy_mask).sum() / policy_mask.sum().clamp(min=1.0)
            policy_kl_contrib = policy_kl_contrib + self.beta * policy_kl_mean
            policy_kl_raw = policy_kl_mean.detach()

        # (1/t) * sum of masked-token NLL, normalized by supervised length per rollout
        nll = -log_softmax.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)    # [bs, gen_len]
        sup = (masked & in_completion).float()
        per_rollout = (nll * sup).sum(1) / t / in_completion.float().sum(1).clamp(min=1.0)  # [bs]

        # Weight by V(y^0); with raw rewards average over contributing rollouts only
        weighted = per_rollout * weights.float()
        if raw_rewards:
            n = (weights != 0).float().sum().clamp(min=1.0)
        else:
            n = torch.tensor(float(bs), device=device)
        loss = weighted.sum() / n

        return loss + policy_kl_contrib, policy_kl_raw
