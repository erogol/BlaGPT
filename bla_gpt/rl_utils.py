"""RL utilities for BlaGPT post-training (Fix 2 logp mismatch + Fix 3 GRPO/TIS).

Implements:
- Exact temperature/top-p sampling log-probabilities shared between KV-cache rollout
  generation and teacher-forced learner scoring (POSTTRAINING 2.6).
- Sampler-vs-learner log-prob mismatch statistics (mean, abs_mean, p99_abs, max_abs).
- Stage 3 KV-cache batched rollout generator returning per-token ``log q_kv_cache``.
- Group-relative advantage normalization and clipped GRPO loss with optional
  detached per-token Truncated Importance Sampling (POSTTRAINING 2.8).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn.functional as F


def _format_temperature(
    logits: torch.Tensor, temperature: Union[float, torch.Tensor]
) -> torch.Tensor:
    if isinstance(temperature, torch.Tensor):
        t = temperature.to(device=logits.device, dtype=torch.float32)
        while t.ndim < logits.ndim:
            t = t.unsqueeze(-1)
        return t.clamp(min=1e-4)
    return torch.tensor(max(float(temperature), 1e-4), device=logits.device, dtype=torch.float32)


def compute_sampling_log_probs(
    logits: torch.Tensor,
    temperature: Union[float, torch.Tensor] = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Compute exact fp32 log-probabilities for the (temperature, top_p) sampling distribution."""
    temp = _format_temperature(logits, temperature)
    scaled = logits.float() / temp

    if float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        remove = cumprobs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        remove_orig = torch.zeros_like(remove)
        remove_orig.scatter_(-1, sorted_idx, remove)
        scaled = scaled.masked_fill(remove_orig, float("-inf"))

    return F.log_softmax(scaled, dim=-1)


def sample_from_logits_with_logp(
    logits: torch.Tensor,
    temperature: Union[float, torch.Tensor] = 1.0,
    top_p: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample next tokens from [B, V] logits and return (next_tok [B], tok_logp [B])."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, V], got {tuple(logits.shape)}")
    log_probs = compute_sampling_log_probs(logits, temperature=temperature, top_p=top_p)
    probs = log_probs.exp()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
    tok_logp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
    return next_tok, tok_logp


def compute_token_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: Union[float, torch.Tensor] = 1.0,
    top_p: float = 1.0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute fp32 per-token log-probs [B, T] and valid mask [B, T] on the sampling distribution."""
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits [B, T, V], got {tuple(logits.shape)}")
    mask = labels.ne(ignore_index)
    safe_labels = torch.where(mask, labels, torch.zeros_like(labels))

    if float(top_p) >= 1.0:
        # Memory-efficient path: fused cross_entropy avoids materializing a second [B, T, V] tensor
        temp = _format_temperature(logits, temperature)
        scaled = logits.float() / temp
        B, T, V = scaled.shape
        per_tok_nll = F.cross_entropy(
            scaled.reshape(B * T, V),
            safe_labels.reshape(B * T),
            reduction="none",
        ).reshape(B, T)
        per_tok_logp = -per_tok_nll * mask.to(per_tok_nll.dtype)
        return per_tok_logp, mask

    log_probs = compute_sampling_log_probs(logits, temperature=temperature, top_p=top_p)
    gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    per_tok_logp = torch.where(mask, gathered, torch.zeros_like(gathered))
    return per_tok_logp, mask


def compute_logp_mismatch_stats(
    logp_tf: torch.Tensor,
    logq_kv: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, float]:
    """Compute POSTTRAINING 2.6 sampler-vs-learner mismatch stats on valid completion tokens."""
    valid = mask.bool()
    n_tok = int(valid.sum().item())
    if n_tok == 0:
        return {
            "n_tokens": 0,
            "mean": 0.0,
            "abs_mean": 0.0,
            "p99_abs": 0.0,
            "max_abs": 0.0,
        }
    diff = (logp_tf.detach().float() - logq_kv.detach().float())[valid]
    abs_diff = diff.abs()
    return {
        "n_tokens": n_tok,
        "mean": float(diff.mean().item()),
        "abs_mean": float(abs_diff.mean().item()),
        "p99_abs": float(torch.quantile(abs_diff, 0.99).item()),
        "max_abs": float(abs_diff.max().item()),
    }


@torch.no_grad()
def generate_batch_cached_with_logp(
    model: torch.nn.Module,
    prompt_ids_list: Sequence[Sequence[int]],
    temperature: Union[float, Sequence[float]],
    max_new_tokens: int,
    stop_ids: Set[int],
    pad_id: int,
    device: str,
    top_p: float = 1.0,
    autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
    cache_dtype: Optional[torch.dtype] = None,
) -> Tuple[List[List[int]], List[List[float]]]:
    """Batched Stage 3 KV-cache generation recording per-token ``log q_kv_cache``.

    Returns:
        (generated_tokens, generated_logqs): parallel lists of length B.
    """
    B = len(prompt_ids_list)
    max_p = max(len(p) for p in prompt_ids_list)
    cache_len = min(int(model.config.block_size), max_p + max_new_tokens + 2)
    eff_max_new = max(1, min(max_new_tokens, cache_len - max_p - 1))

    inp = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, max_p), dtype=torch.bool, device=device)
    for i, p in enumerate(prompt_ids_list):
        L = len(p)
        inp[i, max_p - L :] = torch.tensor(p, dtype=torch.long, device=device)
        attn_mask[i, max_p - L :] = True

    if cache_dtype is None:
        if autocast_dtype is not None and str(device).startswith("cuda"):
            cache_dtype = autocast_dtype
        else:
            cache_dtype = model.transformer.wte.weight.dtype

    kv_cache = model.create_kv_cache(
        batch_size=B,
        max_seq_len=cache_len,
        device=device,
        dtype=cache_dtype,
    )

    if isinstance(temperature, (list, tuple)):
        temps_t: Union[float, torch.Tensor] = torch.tensor(
            temperature, dtype=torch.float32, device=device
        )
    else:
        temps_t = float(temperature)

    finished = torch.zeros(B, dtype=torch.bool, device=device)
    generated: List[List[int]] = [[] for _ in range(B)]
    gen_logqs: List[List[float]] = [[] for _ in range(B)]
    stop_tensor = torch.tensor(sorted(stop_ids), dtype=torch.long, device=device)

    use_cuda_ac = autocast_dtype is not None and str(device).startswith("cuda")
    if use_cuda_ac:
        with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
            logits, _, kv_cache = model(
                inp, attention_mask=attn_mask, kv_cache=kv_cache, use_cache=True
            )
    else:
        logits, _, kv_cache = model(
            inp, attention_mask=attn_mask, kv_cache=kv_cache, use_cache=True
        )

    next_tok, next_logq = sample_from_logits_with_logp(
        logits[:, -1, :], temperature=temps_t, top_p=top_p
    )

    for step in range(eff_max_new):
        is_stop = torch.isin(next_tok, stop_tensor)
        tok_cpu = next_tok.tolist()
        logq_cpu = next_logq.tolist()
        fin_cpu = finished.tolist()
        stop_cpu = is_stop.tolist()
        for i in range(B):
            if not fin_cpu[i]:
                generated[i].append(int(tok_cpu[i]))
                gen_logqs[i].append(float(logq_cpu[i]))
                if stop_cpu[i]:
                    finished[i] = True
        if bool(finished.all().item()) or step == eff_max_new - 1:
            break

        step_inp = torch.where(
            finished, torch.full_like(next_tok, pad_id), next_tok
        ).unsqueeze(1)
        step_mask = (~finished).unsqueeze(1)
        if use_cuda_ac:
            with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
                logits, _, kv_cache = model(
                    step_inp, attention_mask=step_mask, kv_cache=kv_cache, use_cache=True
                )
        else:
            logits, _, kv_cache = model(
                step_inp, attention_mask=step_mask, kv_cache=kv_cache, use_cache=True
            )
        next_tok, next_logq = sample_from_logits_with_logp(
            logits[:, -1, :], temperature=temps_t, top_p=top_p
        )

    return generated, gen_logqs


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, float]:
    """Compute group-relative advantages A_i = (r_i - mean_g) / (std_g + eps).

    Groups with std < eps receive 0 advantage (no gradient noise on constant-reward groups).
    Returns (advantages [B], frac_zero_std_groups).
    """
    r = rewards.float().reshape(-1, int(group_size))
    mean = r.mean(dim=-1, keepdim=True)
    std = r.std(dim=-1, unbiased=False, keepdim=True)
    zero_std = std < float(eps)
    adv = torch.where(zero_std, torch.zeros_like(r), (r - mean) / (std + float(eps)))
    return adv.reshape(-1), float(zero_std.float().mean().item())


def compute_grpo_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    sampler_logps: Optional[torch.Tensor] = None,
    tis_cap: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Compute fp32 GRPO clipped surrogate loss with k3 KL penalty and optional detached per-token TIS.

    Args:
        policy_logps: [B, T] current policy per-token log-probs (requires_grad=True).
        old_logps: [B, T] teacher-forced policy log-probs from rollout step (detached).
        ref_logps: [B, T] frozen reference policy per-token log-probs (detached).
        advantages: [B] or [B, 1] group-relative advantages.
        mask: [B, T] bool/float mask (1 on valid completion tokens, 0 on prompt/pad).
        clip_eps: PPO clip epsilon (default 0.2).
        kl_beta: Unbiased k3 KL penalty weight (default 0.04).
        sampler_logps: Optional [B, T] KV-cache sampler ``log q`` for per-token TIS.
        tis_cap: If > 0 and ``sampler_logps`` is provided, apply detached per-token TIS
            weight ``exp(clamp(old_logps - sampler_logps, -10, 10)).clamp(max=tis_cap)``
            (POSTTRAINING 2.8).
    """
    m = mask.to(dtype=torch.float32)
    denom = m.sum().clamp(min=1.0)

    p = policy_logps.float()
    old_p = old_logps.detach().float()
    ref_p = ref_logps.detach().float()
    adv = advantages.detach().float()
    if adv.ndim == 1:
        adv = adv.unsqueeze(-1)

    log_ratio = (p - old_p).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))

    pg1 = ratio * adv
    pg2 = clipped_ratio * adv
    pg_obj = torch.minimum(pg1, pg2)

    if float(tis_cap) > 0.0 and sampler_logps is not None:
        q = sampler_logps.detach().float()
        tis_w = torch.exp((old_p - q).clamp(-10.0, 10.0)).clamp(max=float(tis_cap))
        pg_obj = pg_obj * tis_w
        valid_tis = tis_w[m.bool()]
        tis_mean = valid_tis.mean() if valid_tis.numel() > 0 else torch.tensor(1.0, device=p.device)
        tis_p99 = (
            torch.quantile(valid_tis, 0.99)
            if valid_tis.numel() > 0
            else torch.tensor(1.0, device=p.device)
        )
    else:
        tis_mean = torch.tensor(1.0, device=p.device)
        tis_p99 = torch.tensor(1.0, device=p.device)

    log_ref_diff = (ref_p - p).clamp(-20.0, 20.0)
    kl_per_tok = torch.exp(log_ref_diff) - log_ref_diff - 1.0

    pg_loss = -(pg_obj * m).sum() / denom
    kl_loss = (kl_per_tok * m).sum() / denom
    total_loss = pg_loss + float(kl_beta) * kl_loss

    clipped = (pg2 < pg1).to(torch.float32)
    clip_frac = (clipped * m).sum() / denom

    return {
        "loss": total_loss,
        "pg_loss": pg_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "clip_frac": clip_frac.detach(),
        "tis_mean": tis_mean.detach(),
        "tis_p99": tis_p99.detach(),
    }
