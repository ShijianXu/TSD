"""
Unified generation for masked diffusion language models (LLaDA / Dream).

A single functional implementation supporting six pass@k sampling strategies,
selected via the ``remasking`` argument:

  - ``"AR"``:             autoregressive left-to-right (one token per step)
  - ``"low_confidence"``: fixed-step, unmask the highest-confidence tokens first
  - ``"random"``:         fixed-step, unmask random positions
  - ``"TLC"``:            confidence-proportional stochastic unmasking
  - ``"fast_dllm"``:      confidence-threshold unmasking
  - ``"TCT"``:            stochastic confidence-threshold unmasking
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F


class GenerationResult(NamedTuple):
    sequences: torch.Tensor  # Generated sequences (B, prompt_L + gen_length)
    steps_taken: torch.Tensor  # Number of denoising steps per batch item (B,)
    steps_per_block: torch.Tensor | None = None  # Denoising steps per block (B, num_blocks)
    trace: dict | None = None  # return_trace: per-position commit_step / commit_conf / first_conf (B, L)


def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0.0:
        return logits
    logits = logits.to(torch.float32)
    noise = torch.rand_like(logits)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


@torch.no_grad()
def generate_unified(
    model,
    prompt: torch.Tensor,
    remasking: str,
    # Strategy-specific parameters
    thres: float | torch.Tensor | None = None,  # required for "fast_dllm", "TCT"
    steps: int
    | None = None,  # required for "low_confidence", "random"; optional for "TLC"
    temperature_pos: float = 1.0,  # position-sampling temperature for "TLC", "TCT"
    # Common parameters
    gen_length: int = 128,
    block_length: int = 32,
    temperature: float = 0.0,
    mask_id: int = 126336,
    model_type: str | None = None,
    attention_mask: torch.Tensor | None = None,
    return_trace: bool = False,
) -> GenerationResult:
    """Generate completions with the requested remasking strategy."""

    # Validate inputs
    if remasking in ("fast_dllm", "TCT", "fast_dllm_entropy"):
        if thres is None:
            raise ValueError(f"thres must be provided for remasking='{remasking}'")
    elif remasking in ("low_confidence", "random"):
        if steps is None:
            raise ValueError(f"steps must be provided for remasking='{remasking}'")
    elif remasking in ("TLC", "AR"):
        pass  # TLC: steps optional (defaults to 1 token/step); AR: no extra params
    else:
        raise ValueError(f"Unknown remasking strategy: {remasking}")

    B, prompt_L = prompt.shape
    L = gen_length

    x = torch.full((B, L + prompt_L), mask_id, dtype=torch.long, device=prompt.device)
    x[:, :prompt_L] = prompt

    if attention_mask is not None:
        _attn_mask = torch.ones((B, L + prompt_L), dtype=torch.float, device=x.device)
        _attn_mask[:, :prompt_L] = attention_mask.float()
        if model_type == "Dream":
            _attn_mask = _attn_mask.unsqueeze(1).unsqueeze(-2) * _attn_mask.unsqueeze(
                1
            ).unsqueeze(-1)
        # Handle DDP-wrapped models
        model_dtype = model.module.dtype if hasattr(model, "module") else model.dtype
        _attn_mask = _attn_mask.to(model_dtype)
    else:
        _attn_mask = None

    steps_taken = torch.zeros((B,), dtype=torch.int32, device=x.device)

    num_blocks = L // block_length
    steps_per_block = torch.zeros((B, num_blocks), dtype=torch.int32, device=x.device)
    if return_trace:
        commit_step = torch.full((B, L), -1, dtype=torch.int32, device=x.device)
        commit_conf = torch.zeros((B, L), dtype=torch.float32, device=x.device)
        first_conf = torch.zeros((B, L), dtype=torch.float32, device=x.device)

    def _decode_block_slice(num_block: int) -> slice:
        return slice(num_block * block_length, (num_block + 1) * block_length)

    # max_steps caps the number of denoising steps per element; tokens_per_step
    # is how many positions the fixed-step strategies unmask each step.
    max_steps = L
    tokens_per_step = 1  # default for TLC
    if remasking in ("low_confidence", "random"):
        assert steps is not None and steps > 0 and steps <= L
        tokens_per_step = L // steps
        max_steps = steps
    elif remasking == "TLC" and steps is not None and steps > 0:
        tokens_per_step = L // steps
        max_steps = steps

    for num_block in range(num_blocks):
        block_slice = _decode_block_slice(num_block)
        block_index = torch.zeros(L, dtype=torch.bool, device=x.device)
        block_index[block_slice] = True

        for it in range(block_length):
            generation_part = x[:, prompt_L:]
            mask_index = (generation_part == mask_id) & (
                steps_taken < max_steps
            ).unsqueeze(-1)
            block_mask_index = mask_index[:, block_index]  # (B, BL)

            if (~block_mask_index).all():
                break

            model_output = model(x, attention_mask=_attn_mask)

            # Dream predicts token i+1 at position i, so generated tokens at
            # [P, P+1, ..., P+L-1] use logits at [P-1, P, ..., P+L-2].
            if model_type == "Dream":
                logits = model_output.logits[:, prompt_L - 1 : -1]
            else:
                logits = model_output.logits[:, prompt_L:]

            logits_with_noise = add_gumbel_noise(logits, temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            probs = F.softmax(logits, dim=-1)

            if remasking == "fast_dllm":
                unmask = _fast_dllm_unmask(
                    block_mask_index, probs, x0, block_slice, thres
                )
            elif remasking == "fast_dllm_entropy":
                unmask = _fast_dllm_entropy_unmask(
                    block_mask_index, probs, block_slice, thres
                )
            elif remasking == "TCT":
                unmask = _tct_unmask(
                    block_mask_index, probs, x0, block_slice, thres, temperature_pos
                )
            elif remasking in ("low_confidence", "random"):
                unmask = _fixed_step_unmask_decisions(
                    block_mask_index, probs, x0, block_slice, tokens_per_step, remasking
                )
            elif remasking == "TLC":
                unmask = _tlc_unmask(
                    block_mask_index,
                    probs,
                    x0,
                    block_slice,
                    tokens_per_step,
                    temperature_pos,
                )
            elif remasking == "AR":
                unmask = _ar_unmask(mask_index)

            if return_trace:
                conf = torch.gather(probs, -1, x0.unsqueeze(-1)).squeeze(-1).float()
                if it == 0:
                    first_conf[:, block_slice] = conf[:, block_slice]
                newly = unmask & mask_index
                commit_step = torch.where(newly, steps_taken.unsqueeze(-1), commit_step)
                commit_conf = torch.where(newly, conf, commit_conf)

            x[:, prompt_L:] = torch.where(unmask, x0, generation_part)

            # Count a step only for batch elements that had masked positions.
            stepped = block_mask_index.any(dim=-1).int()
            steps_taken += stepped
            steps_per_block[:, num_block] += stepped

    trace = (
        dict(commit_step=commit_step, commit_conf=commit_conf, first_conf=first_conf)
        if return_trace
        else None
    )
    return GenerationResult(
        sequences=x, steps_taken=steps_taken, steps_per_block=steps_per_block, trace=trace
    )


def _ar_unmask(mask_index: torch.Tensor) -> torch.Tensor:
    """Unmask only the left-most masked position for each batch item.

    Standard left-to-right autoregressive generation within the diffusion
    framework: one token at a time, always the first masked position.
    """
    B, _ = mask_index.shape
    device = mask_index.device

    unmask = torch.zeros_like(mask_index, dtype=torch.bool)
    has_masked = mask_index.any(dim=-1)
    first_masked_idx = mask_index.int().argmax(dim=-1)

    batch_indices = torch.arange(B, device=device)
    unmask[batch_indices[has_masked], first_masked_idx[has_masked]] = True
    return unmask


def _fixed_step_unmask_decisions(
    block_mask_index: torch.Tensor,
    probs: torch.Tensor,
    x0: torch.Tensor,
    block_slice: slice,
    tokens_per_step: int,
    mode: str,
) -> torch.Tensor:
    """Unmask ``tokens_per_step`` positions per step, chosen by confidence
    (``low_confidence``) or at random (``random``)."""
    B = block_mask_index.shape[0]
    block_size = block_slice.stop - block_slice.start

    if mode == "low_confidence":
        confidence_block = torch.gather(
            probs[:, block_slice], dim=-1, index=x0[:, block_slice].unsqueeze(-1)
        ).squeeze(-1)
    elif mode == "random":
        confidence_block = torch.rand((B, block_size), device=x0.device)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    confidence_masked = torch.where(block_mask_index, confidence_block, -torch.inf)

    num_masked_block = block_mask_index.sum(dim=-1)
    k = torch.clamp(num_masked_block, max=tokens_per_step)
    max_k = k.max().item()

    if max_k == 0:
        return torch.zeros(
            (probs.shape[0], probs.shape[1]), dtype=torch.bool, device=probs.device
        )

    _, topk_indices = torch.topk(confidence_masked, k=max_k, dim=-1)

    positions = torch.arange(max_k, device=x0.device).unsqueeze(0).expand(B, -1)
    valid_mask = positions < k.unsqueeze(-1)

    unmask_local = torch.zeros_like(block_mask_index, dtype=torch.bool)
    unmask_local.scatter_(1, topk_indices, valid_mask)

    unmask = torch.zeros(
        (probs.shape[0], probs.shape[1]), dtype=torch.bool, device=probs.device
    )
    unmask[:, block_slice] = unmask_local
    return unmask


def _tlc_unmask(
    block_mask_index: torch.Tensor,
    probs: torch.Tensor,
    x0: torch.Tensor,
    block_slice: slice,
    tokens_per_step: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Sample unmasking positions proportionally to the confidence of sampled tokens.

    Builds a distribution over masked positions where probability is proportional
    to the confidence of the sampled token, then samples ``tokens_per_step``
    positions without replacement.

    :param temperature: position-sampling temperature. T=1 samples proportionally
        to confidence; T>1 flattens (more uniform); T<1 sharpens; T->0 is argmax.
    """
    B = block_mask_index.shape[0]
    device = probs.device

    confidence_block = torch.gather(
        probs[:, block_slice], dim=-1, index=x0[:, block_slice].unsqueeze(-1)
    ).squeeze(-1)

    num_masked_block = block_mask_index.sum(dim=-1)
    k = torch.clamp(num_masked_block, max=tokens_per_step)
    max_k = int(k.max().item())

    if max_k == 0:
        return torch.zeros(
            (probs.shape[0], probs.shape[1]), dtype=torch.bool, device=device
        )

    # Temperature scaling: w^(1/T) = exp(log(w)/T). Clamp to avoid log(0).
    log_confidence = torch.log(confidence_block.clamp(min=1e-10))
    if temperature != 1.0:
        log_confidence = log_confidence / temperature
    scaled_confidence = torch.exp(log_confidence)

    sampling_weights = torch.where(
        block_mask_index, scaled_confidence, torch.zeros_like(scaled_confidence)
    )

    # multinomial needs >= max_k non-zero weights per row; pad rows with fewer
    # masked positions with tiny weights on the unmasked slots.
    num_nonzero = (sampling_weights > 0).sum(dim=-1, keepdim=True)
    needs_padding = num_nonzero < max_k
    if needs_padding.any():
        padding = torch.where(
            needs_padding & (sampling_weights == 0),
            torch.full_like(sampling_weights, 1e-20),
            torch.zeros_like(sampling_weights),
        )
        sampling_weights = sampling_weights + padding

    sampled_indices = torch.multinomial(
        sampling_weights, num_samples=max_k, replacement=False
    )

    # Keep the first k valid samples per row that land on masked positions.
    positions = torch.arange(max_k, device=device).unsqueeze(0).expand(B, -1)
    within_budget = positions < k.unsqueeze(-1)
    from_masked = torch.gather(block_mask_index, 1, sampled_indices)
    valid_mask = within_budget & from_masked

    unmask_local = torch.zeros_like(block_mask_index, dtype=torch.bool)
    unmask_local.scatter_(1, sampled_indices, valid_mask)

    unmask = torch.zeros(
        (probs.shape[0], probs.shape[1]), dtype=torch.bool, device=device
    )
    unmask[:, block_slice] = unmask_local
    return unmask


def _fast_dllm_unmask(
    block_mask_index: torch.Tensor,
    probs: torch.Tensor,
    x0: torch.Tensor,
    block_slice: slice,
    thres: float | torch.Tensor,
) -> torch.Tensor:
    """Unmask masked positions whose sampled-token confidence exceeds ``thres``,
    with an argmax fallback so at least one token is unmasked per step."""
    confidence = torch.squeeze(
        torch.gather(probs, dim=-1, index=torch.unsqueeze(x0, -1)), -1
    )

    confidence_masked = confidence[:, block_slice].clone()
    confidence_masked[~block_mask_index] = -torch.inf

    unmask_local = confidence_masked > thres
    # Per-row argmax fallback: every row that still has masked positions but
    # selected nothing this step unmasks its single most-confident masked
    # position. Doing this per row (not once for the whole batch) makes the
    # result independent of batch size; for batch size 1 the helper is only
    # reached when the row has masked positions, so this matches the original
    # single-sequence behaviour exactly.
    need_fallback = block_mask_index.any(dim=-1) & ~unmask_local.any(dim=-1)
    if need_fallback.any():
        force_idx = torch.argmax(confidence_masked, dim=-1)
        rows = need_fallback.nonzero(as_tuple=True)[0]
        unmask_local[rows, force_idx[rows]] = True

    unmask = torch.zeros(
        (probs.shape[0], probs.shape[1]), dtype=torch.bool, device=probs.device
    )
    unmask[:, block_slice] = unmask_local
    return unmask


def _fast_dllm_entropy_unmask(
    block_mask_index: torch.Tensor,
    probs: torch.Tensor,
    block_slice: slice,
    thres: float | torch.Tensor,
) -> torch.Tensor:
    """Unmask masked positions whose predictive ENTROPY is below ``thres`` (nats),
    with an argmin-entropy fallback so at least one token is unmasked per step.

    This is dParallel's native decoder (arXiv:2509.26488): the certainty-forcing
    objective minimizes predictive entropy, and inference commits low-entropy
    (high-certainty) tokens in parallel. Entropy is the only difference from the
    confidence variant ``_fast_dllm_unmask``; it does not use the sampled token x0.
    Entropy uses natural log (nats), matching the paper's threshold convention.
    """
    # Per-position entropy in nats: H = -sum_v p_v log p_v  (clamp guards log(0)).
    entropy = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)  # (B, L)

    entropy_masked = entropy[:, block_slice].clone()
    entropy_masked[~block_mask_index] = torch.inf  # non-masked positions never eligible

    unmask_local = entropy_masked < thres
    # Per-row fallback: a row that still has masked positions but selected nothing
    # this step unmasks its single LOWEST-entropy masked position (argmin). Per row
    # (not once for the whole batch) => independent of batch size, mirroring
    # _fast_dllm_unmask's per-row argmax fallback.
    need_fallback = block_mask_index.any(dim=-1) & ~unmask_local.any(dim=-1)
    if need_fallback.any():
        force_idx = torch.argmin(entropy_masked, dim=-1)
        rows = need_fallback.nonzero(as_tuple=True)[0]
        unmask_local[rows, force_idx[rows]] = True

    unmask = torch.zeros(
        (probs.shape[0], probs.shape[1]), dtype=torch.bool, device=probs.device
    )
    unmask[:, block_slice] = unmask_local
    return unmask


def _tct_unmask(
    block_mask_index: torch.Tensor,
    probs: torch.Tensor,
    x0: torch.Tensor,
    block_slice: slice,
    thres: float | torch.Tensor,
    temperature_pos: float,
) -> torch.Tensor:
    """Stochastic confidence-threshold unmasking.

    Each masked position is independently unmasked with probability
    ``sigmoid((c_i - thres) / temperature_pos)``, where ``c_i`` is the confidence
    of the sampled token. Falls back to argmax if nothing is unmasked.
    """
    confidence = torch.squeeze(
        torch.gather(probs, dim=-1, index=torch.unsqueeze(x0, -1)), -1
    )
    confidence_block = confidence[:, block_slice]

    unmask_probs = torch.sigmoid((confidence_block - thres) / temperature_pos)
    unmask_probs = torch.where(
        block_mask_index, unmask_probs, torch.zeros_like(unmask_probs)
    )

    unmask_local = torch.bernoulli(unmask_probs).bool()

    # Per-row argmax fallback (see _fast_dllm_unmask): rows that still have
    # masked positions but drew nothing this step unmask their most-confident
    # masked position, keeping results independent of batch size.
    need_fallback = block_mask_index.any(dim=-1) & ~unmask_local.any(dim=-1)
    if need_fallback.any():
        confidence_for_argmax = confidence_block.clone()
        confidence_for_argmax[~block_mask_index] = -torch.inf
        force_idx = torch.argmax(confidence_for_argmax, dim=-1)
        rows = need_fallback.nonzero(as_tuple=True)[0]
        unmask_local[rows, force_idx[rows]] = True

    unmask = torch.zeros(
        (probs.shape[0], probs.shape[1]), dtype=torch.bool, device=probs.device
    )
    unmask[:, block_slice] = unmask_local
    return unmask
