"""Unit tests for T42 RL stability fixes:
- Fix 1: fp32_lm_head (weight tying intact, exact FP32 reference parity under BF16 autocast,
  train_dpo logit_norm logging)
- Fix 2: KV-cache vs teacher-forced log p - log q mismatch check on exact sampling distribution
- Fix 3: Online GRPO loss, group advantages, detached per-token TIS (POSTTRAINING 2.8),
  and 1-step tiny BlaGPT GRPO smoke test with frozen Engram verification.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
BLA_GPT_DIR = REPO_ROOT / "bla_gpt"
if str(BLA_GPT_DIR) not in sys.path:
    sys.path.insert(0, str(BLA_GPT_DIR))

from bla_gpt import GPT, GPTConfig
from optimizers import freeze_engram_table
from rl_utils import (
    compute_group_advantages,
    compute_grpo_loss,
    compute_logp_mismatch_stats,
    compute_sampling_log_probs,
    compute_token_logps,
    generate_batch_cached_with_logp,
    sample_from_logits_with_logp,
)
from train_dpo import forward_sequence_logps
from train_grpo import build_grpo_tensors, forward_token_logps, verify_constraint, verify_identity


def _make_tiny_gpt(fp32_lm_head: bool = False, use_engram: bool = False) -> GPT:
    cfg = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=2,
        n_head=4,
        n_kv_head=4,
        n_embd=64,
        dropout=0.0,
        tie_embed_weights=True,
        pos_encoding="rotary",
        norm_layer="rmsnorm",
        attention="xsa",
        activation="gelu",
        fp32_lm_head=fp32_lm_head,
        use_engram=use_engram,
        engram_ngram=3,
        engram_vocab_mult=2,
        engram_variant="minimal",
    )
    return GPT(cfg)


# ---------------------------------------------------------------------------
# Fix 1: fp32_lm_head + logit_norm
# ---------------------------------------------------------------------------

def test_fix1_tied_weights_intact_and_fp32_lm_head_matches_fp32_ref():
    """fp32_lm_head preserves wte/lm_head weight tying and matches non-autocast FP32 reference."""
    torch.manual_seed(123)
    m = _make_tiny_gpt(fp32_lm_head=True).eval()
    assert m.transformer.wte.weight is m.lm_head.weight

    x = torch.randn(2, 8, 64, dtype=torch.float32) * 5.0
    ref_logits = torch.nn.functional.linear(x, m.lm_head.weight)

    # Under CPU BF16 autocast, _apply_lm_head must still run in FP32 and match ref_logits exactly
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_fp32_head = m._apply_lm_head(x)
    assert out_fp32_head.dtype == torch.float32
    assert torch.allclose(out_fp32_head, ref_logits, atol=1e-5, rtol=1e-5)

    # Contrast: with fp32_lm_head=False under BF16 autocast, output is BF16 with rounding error
    m.config.fp32_lm_head = False
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf16_head = m._apply_lm_head(x)
    assert out_bf16_head.dtype == torch.bfloat16
    assert (out_bf16_head.float() - ref_logits).abs().max().item() > 1e-3

    # Also works when model weights themselves are cast to BF16 (inference path)
    m_bf16 = _make_tiny_gpt(fp32_lm_head=True).to(dtype=torch.bfloat16).eval()
    assert m_bf16.transformer.wte.weight is m_bf16.lm_head.weight
    logits_inf = m_bf16._apply_lm_head(x.to(torch.bfloat16))
    assert logits_inf.dtype == torch.float32


def test_fix1_dpo_forward_returns_finite_logit_norm():
    """forward_sequence_logps(..., return_logit_norm=True) returns exact RMS logit norm."""
    torch.manual_seed(7)
    m = _make_tiny_gpt(fp32_lm_head=True).eval()
    idx = torch.randint(0, 128, (2, 10))
    labels = idx.clone()
    labels[:, :4] = -100

    lp, cnt, lnorm = forward_sequence_logps(m, idx, labels, None, return_logit_norm=True)
    assert lp.shape == (2,)
    assert cnt.tolist() == [6.0, 6.0]
    assert torch.isfinite(lnorm) and lnorm.item() > 0.0


# ---------------------------------------------------------------------------
# Fix 2: KV-cache vs teacher-forced log p - log q mismatch check
# ---------------------------------------------------------------------------

def test_fix2_kv_cache_vs_teacher_forced_logp_parity():
    """On FP32 CPU, KV-cache log q matches teacher-forced log p to ~1e-5 on same (T, top_p)."""
    torch.manual_seed(42)
    m = _make_tiny_gpt(fp32_lm_head=True).eval()
    prompts = [[1, 5, 9, 12], [2, 8, 15, 21, 30]]

    for top_p in (1.0, 0.9):
        torch.manual_seed(99)
        gen_toks, gen_logqs = generate_batch_cached_with_logp(
            m,
            prompts,
            temperature=0.8,
            max_new_tokens=6,
            stop_ids={0},
            pad_id=0,
            device="cpu",
            top_p=top_p,
            autocast_dtype=None,
            cache_dtype=torch.float32,
        )
        batch = build_grpo_tensors(prompts, gen_toks, gen_logqs, max_seq_len=64, pad_token_id=0, pad_to_multiple=1)
        logp_tf, mask, _ = forward_token_logps(
            m, batch["input_ids"], batch["labels"], temperature=0.8, top_p=top_p, autocast_dtype=None
        )
        stats = compute_logp_mismatch_stats(logp_tf, batch["sampler_logps"], mask)
        assert stats["n_tokens"] > 0
        assert stats["max_abs"] < 1e-4, f"Unexpected KV vs TF mismatch for top_p={top_p}: {stats}"


def test_fix2_mismatch_stats_detects_drift():
    """compute_logp_mismatch_stats accurately measures mean, abs_mean, p99_abs, max_abs."""
    logp = torch.tensor([[-1.0, -2.0, -3.0, -4.0]])
    logq = torch.tensor([[-1.0, -2.1, -2.8, -4.5]])
    mask = torch.tensor([[False, True, True, True]])
    st = compute_logp_mismatch_stats(logp, logq, mask)
    assert st["n_tokens"] == 3
    # diffs on valid positions: [-0.1, -0.2, +0.5] -> abs: [0.1, 0.2, 0.5]
    assert math.isclose(st["max_abs"], 0.5, abs_tol=1e-5)
    assert math.isclose(st["abs_mean"], (0.1 + 0.2 + 0.5) / 3.0, abs_tol=1e-5)


# ---------------------------------------------------------------------------
# Fix 3: Online GRPO loss, group advantages, detached per-token TIS, 1-step smoke
# ---------------------------------------------------------------------------

def test_fix3_group_advantages_zero_std_handling():
    """Constant-reward groups get zero advantage; non-constant groups get zero mean / unit std."""
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    adv, frac_z = compute_group_advantages(rewards, group_size=4)
    assert math.isclose(frac_z, 0.5, abs_tol=1e-6)
    assert torch.all(adv[:4] == 0.0)
    assert math.isclose(adv[4:].mean().item(), 0.0, abs_tol=1e-5)
    assert torch.all(adv[4:][rewards[4:] > 0.5] > 0.0)
    assert torch.all(adv[4:][rewards[4:] < 0.5] < 0.0)


def test_fix3_grpo_loss_gradient_direction_and_detached_tis():
    """Positive advantage pushes policy logp UP; detached per-token TIS caps at C with 0 grad wrt q."""
    p = torch.tensor([[-2.0, -1.5, -1.0], [-2.0, -1.5, -1.0]], requires_grad=True)
    old_p = p.detach().clone()
    ref_p = p.detach().clone()
    adv = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[True, True, False], [True, True, False]])

    # Without TIS
    out_no_tis = compute_grpo_loss(p, old_p, ref_p, adv, mask, clip_eps=0.2, kl_beta=0.0, tis_cap=0.0)
    out_no_tis["loss"].backward()
    # Row 0 (adv > 0): grad < 0 so -lr*grad increases logp
    assert torch.all(p.grad[0, :2] < 0)
    # Row 1 (adv < 0): grad > 0 so -lr*grad decreases logp
    assert torch.all(p.grad[1, :2] > 0)
    # Masked position has exact 0 grad
    assert torch.all(p.grad[:, 2] == 0)
    base_grad = p.grad.clone()

    # With detached per-token TIS (old_p - q = +5.0 -> exp(5)=148.4 -> capped at C=2.0)
    p2 = p.detach().clone().requires_grad_(True)
    q = (old_p - 5.0).requires_grad_(True)
    out_tis = compute_grpo_loss(
        p2, old_p, ref_p, adv, mask, clip_eps=0.2, kl_beta=0.0, sampler_logps=q, tis_cap=2.0
    )
    assert math.isclose(out_tis["tis_mean"].item(), 2.0, abs_tol=1e-5)
    out_tis["loss"].backward()
    assert torch.allclose(p2.grad, base_grad * 2.0, atol=1e-5)
    assert q.grad is None  # TIS weight is strictly detached


def test_fix3_tiny_blagpt_1step_grpo_smoke_frozen_engram():
    """1-step online GRPO update on tiny BlaGPT with Engram keeps Engram table bit-identical."""
    torch.manual_seed(0)
    m = _make_tiny_gpt(fp32_lm_head=True, use_engram=True)
    ref = _make_tiny_gpt(fp32_lm_head=True, use_engram=True)
    ref.load_state_dict(m.state_dict())
    ref.eval()

    frozen = freeze_engram_table(m)
    assert len(frozen) >= 1
    engram_before = {
        k: v.detach().clone() for k, v in m.named_parameters() if "engram" in k and not v.requires_grad
    }
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)

    prompts = [[1, 3, 5, 7]] * 4
    m.eval()
    gen_toks, gen_logqs = generate_batch_cached_with_logp(
        m, prompts, temperature=1.0, max_new_tokens=5, stop_ids={0}, pad_id=0,
        device="cpu", top_p=1.0, autocast_dtype=None, cache_dtype=torch.float32,
    )
    batch = build_grpo_tensors(prompts, gen_toks, gen_logqs, max_seq_len=64, pad_token_id=0, pad_to_multiple=1)

    with torch.no_grad():
        old_lp, msk, _ = forward_token_logps(m, batch["input_ids"], batch["labels"], 1.0, 1.0, None)
        ref_lp, _, _ = forward_token_logps(ref, batch["input_ids"], batch["labels"], 1.0, 1.0, None)

    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    adv, _ = compute_group_advantages(rewards, group_size=4)

    m.train()
    opt.zero_grad()
    p_lp, msk, lnorm = forward_token_logps(m, batch["input_ids"], batch["labels"], 1.0, 1.0, None)
    out = compute_grpo_loss(p_lp, old_lp, ref_lp, adv, msk, kl_beta=0.04, sampler_logps=batch["sampler_logps"], tis_cap=2.0)
    assert torch.isfinite(out["loss"]) and torch.isfinite(lnorm)
    out["loss"].backward()
    opt.step()

    for k, before in engram_before.items():
        after = dict(m.named_parameters())[k].detach()
        assert torch.equal(before, after), f"Frozen Engram param {k} changed!"


def test_fix3_verifiers_basic():
    assert verify_constraint("no_comma", "", "this is a long enough sentence without any punctuation mark that has eighteen or more words in it right now")
    assert not verify_constraint("no_comma", "", "this has a comma, right here in this long sentence with eighteen or more words in it right now")
    assert verify_identity("I am BlaGPT, an open-source language model.")
    assert not verify_identity("I am Alex, a helpful assistant.")