"""Unit tests for T29 DPO loss, prompt masking, fp32 finiteness, and Engram freezing."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
BLA_GPT_DIR = REPO_ROOT / "bla_gpt"
if str(BLA_GPT_DIR) not in sys.path:
    sys.path.insert(0, str(BLA_GPT_DIR))

from losses import compute_dpo_loss, compute_sequence_logps
from optimizers import freeze_engram_table
from train_dpo import (
    build_adamw_param_groups,
    build_dpo_example_tensors,
    collate_dpo_batch,
    get_lr,
)


def test_dpo_loss_sign_and_gradient_direction():
    """DPO gradient must push policy_chosen_logps UP and policy_rejected_logps DOWN."""
    p_c = torch.tensor([-10.0, -8.0], dtype=torch.float32, requires_grad=True)
    p_r = torch.tensor([-9.0, -9.5], dtype=torch.float32, requires_grad=True)
    r_c = torch.tensor([-10.0, -8.0], dtype=torch.float32)
    r_r = torch.tensor([-9.0, -9.5], dtype=torch.float32)

    out = compute_dpo_loss(p_c, p_r, r_c, r_r, beta=0.1, nll_weight=0.0)
    # At step 0 (policy == ref), logits == 0, so DPO loss == ln(2)
    assert math.isclose(out["dpo_loss"].item(), math.log(2.0), rel_tol=1e-5)
    assert math.isclose(out["reward_margin"].item(), 0.0, abs_tol=1e-6)

    out["loss"].backward()
    # To decrease loss, gradient wrt chosen logp must be negative (so -lr*grad increases p_c)
    assert torch.all(p_c.grad < 0)
    # Gradient wrt rejected logp must be positive (so -lr*grad decreases p_r)
    assert torch.all(p_r.grad > 0)
    # Pure DPO has symmetric magnitude on chosen and rejected
    assert torch.allclose(p_c.grad, -p_r.grad, atol=1e-6)


def test_dpo_nll_regularization_term():
    """Adding nll_weight > 0 adds token-averaged chosen NLL and strengthens chosen gradient."""
    p_c1 = torch.tensor([-10.0, -20.0], dtype=torch.float32, requires_grad=True)
    p_r1 = torch.tensor([-10.0, -20.0], dtype=torch.float32, requires_grad=True)
    r_c = torch.tensor([-10.0, -20.0], dtype=torch.float32)
    r_r = torch.tensor([-10.0, -20.0], dtype=torch.float32)
    counts = torch.tensor([5.0, 10.0], dtype=torch.float32)

    out_pure = compute_dpo_loss(
        p_c1, p_r1, r_c, r_r, beta=0.1, nll_weight=0.0, chosen_token_counts=counts
    )
    out_pure["loss"].backward()
    grad_c_pure = p_c1.grad.clone()

    p_c2 = torch.tensor([-10.0, -20.0], dtype=torch.float32, requires_grad=True)
    p_r2 = torch.tensor([-10.0, -20.0], dtype=torch.float32, requires_grad=True)
    out_rpo = compute_dpo_loss(
        p_c2, p_r2, r_c, r_r, beta=0.1, nll_weight=0.2, chosen_token_counts=counts
    )
    # Expected nll_loss = mean([10/5, 20/10]) = 2.0
    assert math.isclose(out_rpo["nll_loss"].item(), 2.0, rel_tol=1e-5)
    assert math.isclose(
        out_rpo["loss"].item(),
        out_rpo["dpo_loss"].item() + 0.2 * 2.0,
        rel_tol=1e-5,
    )
    out_rpo["loss"].backward()
    # Chosen gradient becomes strictly more negative; rejected gradient unchanged
    assert torch.all(p_c2.grad < grad_c_pure)
    assert torch.allclose(p_r2.grad, p_r1.grad, atol=1e-6)


def test_prompt_mask_zeroing_and_alignment():
    """Changing logits at prompt/pad positions must have zero effect on seq_logps and grads."""
    # Prompt: [10, 11, 12] (len=3), completion: [20, 21]
    token_ids = [10, 11, 12, 20, 21]
    inp, lbl = build_dpo_example_tensors(
        token_ids, prompt_len=3, max_seq_len=16, pad_token_id=0, ignore_index=-100
    )
    assert inp == [10, 11, 12, 20]
    # Position 0 predicts 11 (prompt -> -100), pos 1 predicts 12 (prompt -> -100),
    # pos 2 predicts 20 (completion), pos 3 predicts 21 (completion)
    assert lbl == [-100, -100, 20, 21]

    torch.manual_seed(0)
    logits1 = torch.randn(1, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([lbl], dtype=torch.long)

    lp1, cnt1 = compute_sequence_logps(logits1, labels)
    assert lp1.dtype == torch.float32
    assert cnt1.item() == 2.0
    lp1.sum().backward()
    # Prompt positions 0, 1 must have exact 0 gradient
    assert torch.all(logits1.grad[0, :2, :] == 0)
    assert torch.any(logits1.grad[0, 2:, :] != 0)

    # Perturbing prompt logits must not change sequence logp
    logits2 = logits1.detach().clone()
    logits2[0, :2, :] += 50.0
    lp2, _ = compute_sequence_logps(logits2, labels)
    assert torch.allclose(lp1.detach(), lp2, atol=1e-6)


def test_fp32_finiteness_under_extreme_bf16_logits():
    """fp32 log-probs and DPO loss stay finite even under large-magnitude bf16 logits."""
    logits = torch.full((2, 6, 64), 40.0, dtype=torch.bfloat16)
    logits[:, :, 3] = 80.0
    labels = torch.tensor(
        [[-100, -100, 3, 5, 7, -100], [-100, 3, 3, 3, -100, -100]], dtype=torch.long
    )
    lp, cnt = compute_sequence_logps(logits, labels)
    assert lp.dtype == torch.float32
    assert torch.all(torch.isfinite(lp))
    assert cnt.tolist() == [3.0, 3.0]

    out = compute_dpo_loss(lp, lp - 5.0, lp - 1.0, lp - 2.0, beta=0.1, nll_weight=0.1, chosen_token_counts=cnt)
    for k, v in out.items():
        assert torch.all(torch.isfinite(v)), f"Non-finite {k}: {v}"


def test_engram_freeze_and_adamw_weight_decay_groups():
    """freeze_engram_table freezes Engram embedding table; embeddings/Engram get WD=0."""
    class TinyBla(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(32, 16)
            self.engram_embedding = nn.Embedding(64, 16)
            self.engram_gate_proj = nn.Linear(16, 16, bias=False)
            self.trunk = nn.Linear(16, 16, bias=True)
            self.norm = nn.LayerNorm(16)
            self.lm_head = nn.Linear(16, 32, bias=False)

    m = TinyBla()
    frozen = freeze_engram_table(m)
    assert "engram_embedding.weight" in frozen
    assert not m.engram_embedding.weight.requires_grad
    assert m.engram_gate_proj.weight.requires_grad

    groups = build_adamw_param_groups(m, weight_decay=0.01)
    decay_ids = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    nodecay_ids = {id(p) for g in groups if g["weight_decay"] == 0 for p in g["params"]}

    assert id(m.trunk.weight) in decay_ids
    assert id(m.engram_embedding.weight) not in decay_ids
    assert id(m.engram_embedding.weight) not in nodecay_ids
    assert id(m.wte.weight) in nodecay_ids
    assert id(m.lm_head.weight) in nodecay_ids
    assert id(m.engram_gate_proj.weight) in nodecay_ids
    assert id(m.trunk.bias) in nodecay_ids
    assert id(m.norm.weight) in nodecay_ids


def test_collate_and_lr_schedule():
    """Batch collation pads cleanly and LR schedule warms up then decays to 0."""
    ex = [
        {"prompt_len": 2, "chosen_ids": [1, 2, 3, 4], "rejected_ids": [1, 2, 5], "ref_chosen_logp": -1.5, "ref_rejected_logp": -2.0},
        {"prompt_len": 3, "chosen_ids": [1, 2, 3, 4, 5, 6], "rejected_ids": [1, 2, 3, 7, 8], "ref_chosen_logp": -2.5, "ref_rejected_logp": -3.0},
    ]
    batch = collate_dpo_batch(ex, max_seq_len=16, pad_token_id=0, pad_to_multiple=4)
    assert batch["chosen_input_ids"].shape == (2, 8)
    assert batch["rejected_input_ids"].shape == (2, 4)
    assert batch["ref_chosen_logps"].tolist() == pytest.approx([-1.5, -2.5])

    assert math.isclose(get_lr(0, 100, 10, 1e-6, "cosine"), 1e-7, rel_tol=1e-6)
    assert math.isclose(get_lr(9, 100, 10, 1e-6, "cosine"), 1e-6, rel_tol=1e-6)
    assert math.isclose(get_lr(100, 100, 10, 1e-6, "cosine"), 0.0, abs_tol=1e-12)
    assert math.isclose(get_lr(55, 100, 10, 1e-6, "linear"), 0.5e-6, rel_tol=1e-6)
