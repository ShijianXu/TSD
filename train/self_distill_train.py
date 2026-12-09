"""
Training script for SelfDistillTrainer.

Usage:
    accelerate launch self_distill_train.py \
        --model_path /path/to/llada \
        --dataset gsm8k \
        --output_dir ./output/sd_gsm8k \
        --diffusion_steps 128 \
        --max_completion_length 256 \
        --num_generations 8 \
        --per_device_train_batch_size 8 \
        --learning_rate 1e-6 \
        --sd_top_k_cache 32 \
        --sd_lambda 1.0 \
        --sd_use_mc true
"""

import torch
import os
import warnings
from dataclasses import dataclass, field

from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from trl import TrlParser, ModelConfig
from peft import LoraConfig

from self_distill_trainer import SelfDistillTrainer

from diffu_grpo_config import DiffuGRPOConfig
from reward_func import (
    xmlcount_reward_func,
    soft_format_reward_func,
    strict_format_reward_func,
    int_reward_func,
    correctness_reward_func,
    countdown_reward_func,
    correctness_reward_func_math,
    sudoku_reward_func,
    boxed_and_answer_tags_format_reward,
    reward_len,
    coding_reward_func,
)
from data_utils import (
    get_gsm8k_questions,
    get_countdown_questions,
    get_sudoku_questions,
    set_random_seed,
    get_math_questions,
    get_code_questions,
)


@dataclass
class SelfDistillConfig(DiffuGRPOConfig):
    """Extends DiffuGRPOConfig with self-distillation specific args."""

    sd_top_k_cache: int = field(
        default=32,
        metadata={
            "help": (
                "Number of top-K logits to cache per position for commitment softmax. "
                "32 gives ~13 MB/rollout vs ~200 MB for full vocab (bf16)."
            )
        },
    )
    sd_lambda: float = field(
        default=1.0,
        metadata={
            "help": (
                "Weight on the self-distillation loss. 1.0 = pure SD loss. "
                "Future: could blend with PPO-clip (sd_lambda < 1)."
            )
        },
    )
    sd_use_mc: bool = field(
        default=True,
        metadata={
            "help": (
                "Use Monte Carlo step sampling (sample one t per rollout). "
                "True (default): NFE = 1 forward with grad, same as wd1/GRPO. "
                "False: sum over all T steps — O(T) forwards, for ablation only."
            )
        },
    )
    sd_mc_samples: int = field(
        default=1,
        metadata={
            "help": (
                "Number of MC timestep draws t per gradient update (only used when sd_use_mc=True), "
                "averaged into the SD loss. 1 (default): one draw/update — byte-identical to before. "
                "K>1: K independent draws averaged -> K-times lower-variance estimate of E_t[loss_t] "
                "at K SD-forward+backward passes/update (~K x SD-forward activation memory). "
                "Pairs with num_iterations=1 for an ON-policy update that keeps the per-trajectory "
                "t-coverage that num_iterations>1 gets by reusing one generation across off-policy "
                "inner steps. On-policy control: num_iterations=1 + sd_mc_samples=4."
            )
        },
    )
    sd_raw_rewards: bool = field(
        default=True,
        metadata={
            "help": (
                "Weight V(y^0) on the self-distillation KL. "
                "True (default, original behaviour): weight by the raw correctness reward "
                "{0, 2} — non-negative, so only correct rollouts contribute. "
                "False: weight by group-relative advantages (rewards - group mean), reusing "
                "the GRPO advantage computation of d1's diffu-GRPO. Signed advantages "
                "let below-average rollouts push the policy away (anti-distillation), which "
                "counters the entropy/length collapse seen with raw-reward gating."
            )
        },
    )
    sd_teacher_reg: str = field(
        default="none",
        metadata={
            "help": (
                "Teacher regularization (SDPO arXiv:2601.20802 §2.3, ported from lasgroup/SDPO). "
                "'none' (default): cache the raw self-teacher (original behaviour). "
                "'trust-region': during generation, cache a teacher whose logits are "
                "lerp(ref, student, sd_teacher_mix) = (1-mix)*p_init + mix*p_student, using the "
                "frozen initial model (LoRA adapter disabled). Keeps the teacher sharp and "
                "anchored to init so it cannot drift with the student into collapse. "
                "Adds one extra forward per diffusion step during generation."
            )
        },
    )
    sd_teacher_mix: float = field(
        default=0.05,
        metadata={
            "help": (
                "Trust-region mixing coefficient (SDPO mix_coef / teacher_update_rate). "
                "teacher_logits = (1 - sd_teacher_mix) * ref_logits + sd_teacher_mix * student_logits. "
                "Small (e.g. 0.05) => teacher ~ frozen init model (strong anchor); "
                "1.0 => raw self-teacher. Only used when sd_teacher_reg='trust-region'."
            )
        },
    )
    sd_divergence: str = field(
        default="kl",
        metadata={
            "help": (
                "Distillation divergence. 'kl' (default): reverse-KL KL(student||teacher), "
                "mode-seeking (original behaviour). 'jsd': generalized Jensen-Shannon "
                "(Agarwal et al. 2024) — symmetric and bounded, more stable for on-policy "
                "distillation."
            )
        },
    )
    sd_jsd_beta: float = field(
        default=0.5,
        metadata={
            "help": (
                "JSD mixing coefficient beta when sd_divergence='jsd'. "
                "M = beta*teacher + (1-beta)*student; "
                "loss = beta*KL(teacher||M) + (1-beta)*KL(student||M). "
                "beta=0.5 is the symmetric Jensen-Shannon divergence."
            )
        },
    )
    sd_train_threshold: float = field(
        default=0.9,
        metadata={
            "help": (
                "Confidence threshold for fast_dllm rollout decoding during training "
                "(only used when remasking='fast_dllm'). Each denoising step commits every "
                "masked position whose sampled-token confidence exceeds this value, with a "
                "per-row argmax fallback (>=1 commit/step). Higher => more conservative "
                "(closer to fixed-step), lower => more aggressive (fewer steps). Ignored for "
                "remasking='low_confidence'/'random'."
            )
        },
    )
    sd_robust_correctness: bool = field(
        default=False,
        metadata={
            "help": (
                "Correctness reward scoring. False (default): strict exact-string-match between "
                "the <answer> content and the bare-number ground truth (reproduces prior runs). "
                "True: robust numeric extraction matching the eval scorer "
                "(eval/parse_and_get_acc): \\boxed -> <answer> -> regex number -> numeric compare, "
                "so verbose-but-correct answers ('142 questions per day', '$117') score correctly. "
                "Important at L=256 (natural verbose answers), also usable at L=128. Plumbed to "
                "reward_func.py via the SD_ROBUST_CORRECTNESS env var (set below)."
            )
        },
    )
    sd_length_penalty: float = field(
        default=0.0,
        metadata={
            "help": (
                "Length-graded raw-reward SD weight (L=256 NFE fix). Only active with "
                "sd_raw_rewards=true. 0.0 (default): no-op. lambda>0: multiply the raw {0,2} "
                "correctness SD weight by max(0, 1 - lambda * max(0, len - sd_length_target) / "
                "(canvas - sd_length_target)), so over-long rollouts are down-weighted as SD "
                "teachers. Keeps the raw-reward SD sharpening that yields low NFE, but redirects it "
                "toward SHORT-correct rollouts -- recreating the L=128 tight-canvas condition via "
                "reward. lambda=1.0 => a rollout at the canvas cap gets weight 0."
            )
        },
    )
    sd_length_target: int = field(
        default=160,
        metadata={
            "help": (
                "Token length below which the length-graded SD weight (sd_length_penalty) applies "
                "no penalty (factor 1.0). Roughly the natural concise-answer length; GSM8K L=128 "
                "achieves ~130 correctly, so 160 leaves a little reasoning room at L=256. Only used "
                "when sd_length_penalty>0."
            )
        },
    )
    sd_reward_weighting: bool = field(
        default=True,
        metadata={
            "help": (
                "Weight the self-distillation loss by V(y^0) (raw correctness / advantages, "
                "per sd_raw_rewards). True (default, original behaviour): reward-weighted SD loss. "
                "False: ablation that drops the reward signal entirely -- every valid position of "
                "every rollout (correct or wrong) is weighted 1.0, so training is pure "
                "trajectory-internal divergence with no reward-weighted multiplication."
            )
        },
    )


def main(config: SelfDistillConfig, model_config: ModelConfig):
    set_random_seed(config.seed)

    # Surface the robust-correctness flag to reward_func.correctness_reward_func, which reads it
    # from the environment (reward functions don't receive the config object).
    if config.sd_robust_correctness:
        os.environ["SD_ROBUST_CORRECTNESS"] = "1"

    # --- Dataset & reward functions ---
    if config.dataset == "gsm8k":
        dataset = get_gsm8k_questions("train")
        reward_functions = [
            xmlcount_reward_func,
            soft_format_reward_func,
            strict_format_reward_func,
            int_reward_func,
            correctness_reward_func,
        ]
    elif config.dataset == "countdown":
        dataset = get_countdown_questions("train")
        reward_functions = [countdown_reward_func]
    elif config.dataset == "sudoku":
        dataset = get_sudoku_questions()
        reward_functions = [sudoku_reward_func]
    elif config.dataset == "math":
        dataset = get_math_questions("train")
        reward_functions = [
            correctness_reward_func_math,
            boxed_and_answer_tags_format_reward,
        ]
    elif config.dataset == "code":
        dataset = get_code_questions()
        reward_functions = [xmlcount_reward_func, coding_reward_func]
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")

    dataset = dataset.shuffle(seed=config.seed)
    if config.dataset in ["countdown", "sudoku"]:
        train_set = dataset.select(range(0, len(dataset) - 500))
    else:
        train_set = dataset

    # --- Model & tokenizer ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bnb_config = None
    if model_config.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModel.from_pretrained(
        config.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config,
    ).to(device)

    tokenizer = AutoTokenizer.from_pretrained(config.model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=model_config.lora_dropout,
    )

    # --- Trainer ---
    common_kwargs = dict(
        args=config,
        model=model,
        peft_config=peft_config,
        reward_funcs=reward_functions,
        train_dataset=train_set,
        processing_class=tokenizer,
        sd_top_k_cache=config.sd_top_k_cache,
        sd_lambda=config.sd_lambda,
        sd_use_mc=config.sd_use_mc,
    )
    trainer = SelfDistillTrainer(
        **common_kwargs,
        sd_raw_rewards=config.sd_raw_rewards,
        sd_divergence=config.sd_divergence,
        sd_jsd_beta=config.sd_jsd_beta,
        sd_teacher_reg=config.sd_teacher_reg,
        sd_teacher_mix=config.sd_teacher_mix,
        sd_train_threshold=config.sd_train_threshold,
        sd_mc_samples=config.sd_mc_samples,
        sd_length_penalty=config.sd_length_penalty,
        sd_length_target=config.sd_length_target,
        sd_reward_weighting=config.sd_reward_weighting,
    )

    if config.save_steps % config.num_iterations != 0:
        warnings.warn(
            f"save_steps ({config.save_steps}) is not divisible by num_iterations "
            f"({config.num_iterations})."
        )

    trainer.train()


if __name__ == "__main__":
    parser = TrlParser((SelfDistillConfig, ModelConfig))
    config, model_config = parser.parse_args_and_config()
    main(config=config, model_config=model_config)
