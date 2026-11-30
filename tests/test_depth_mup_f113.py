"""F113 Depth-uP (Yang et al., 2023, arXiv:2310.02244) unit tests.

Covers:
1. Flag-off bit-identical forward, backward, and Aurora optimizer step vs base.
2. Flag-on branch scaling factor alpha / sqrt(L) on both Attention and MLP branches.
3. Hidden-layer 2D LR scaling 1 / sqrt(L) vs O(1) non-hidden (embedding/head,
   1D params, attn_res_w*, engram, ln_f, lattice) LR invariance in Aurora & AdamW.
4. 3-way AttnRes + Depth-uP forward/backward finiteness and c_proj init rules.
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

from bla_gpt import GPT, GPTConfig
from optimizers import get_optimizer


def _small_config(**overrides) -> GPTConfig:
    base = dict(
        vocab_size=128,
        block_size=32,
        n_layer=4,
        n_head=4,
        n_kv_head=4,
        n_embd=64,
        dropout=0.0,
        bias=True,
        activation="gelu",
        attention="xsa",
        norm_layer="rmsnorm",
        pos_encoding="rotary",
        rope_theta=10000.0,
        rmsnorm_before_qk=True,
        tie_embed_weights=True,
        zero_init_proj_layers=True,
        use_gated_norm=True,
        gated_norm_rank=8,
        use_hybrid_norm=True,
        use_goat_sink_prior=True,
        use_composable_gated_attn=True,
        use_attn_res=True,
        attn_res_split_qkv=True,
        use_unet_skips=True,
        use_value_residual=True,
        use_engram=True,
        engram_variant="minimal",
        engram_vocab_mult=2,
        rove=True,
    )
    base.update(overrides)
    return GPTConfig(**base)


def test_flag_off_bit_identical_forward_backward_and_aurora_step():
    """use_depth_mup=False must be bit-identical to default (even if depth_mup_alpha != 1)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(42)
    m_base = GPT(_small_config()).to(device)
    torch.manual_seed(42)
    m_off = GPT(_small_config(use_depth_mup=False, depth_mup_alpha=2.5)).to(device)

    for (n1, p1), (n2, p2) in zip(m_base.named_parameters(), m_off.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2), f"init mismatch on {n1}"

    opt_base = get_optimizer("Aurora", {"weight_decay": 0.025, "mu": 0.95}, 0.03, m_base)
    opt_off = get_optimizer("Aurora", {"weight_decay": 0.025, "mu": 0.95}, 0.03, m_off)
    assert len(opt_base.param_groups) == len(opt_off.param_groups)

    torch.manual_seed(7)
    idx = torch.randint(0, 128, (2, 16), device=device)
    targets = torch.randint(0, 128, (2, 16), device=device)

    logits_base, loss_base = m_base(idx, targets)
    logits_off, loss_off = m_off(idx, targets)
    assert torch.equal(logits_base, logits_off)
    assert torch.equal(loss_base, loss_off)

    loss_base.backward()
    loss_off.backward()
    for (n1, p1), (n2, p2) in zip(m_base.named_parameters(), m_off.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert torch.equal(p1.grad, p2.grad), f"grad mismatch on {n1}"

    opt_base.step()
    opt_off.step()
    for (n1, p1), (n2, p2) in zip(m_base.named_parameters(), m_off.named_parameters()):
        assert torch.equal(p1, p2), f"post-step param mismatch on {n1}"


def test_branch_scaling_applied_to_both_attn_and_mlp():
    """Depth-uP scales both Attention and MLP branch outputs by alpha / sqrt(L)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_layer = 9
    alpha = 1.5
    expected_scale = alpha / math.sqrt(n_layer)

    torch.manual_seed(11)
    m_base = GPT(
        _small_config(
            n_layer=n_layer,
            zero_init_proj_layers=False,
            use_depth_mup=False,
        )
    ).to(device)
    m_mup = GPT(
        _small_config(
            n_layer=n_layer,
            zero_init_proj_layers=False,
            use_depth_mup=True,
            depth_mup_alpha=alpha,
        )
    ).to(device)
    # Copy exact weights so only the branch multiplier differs
    m_mup.load_state_dict(m_base.state_dict())

    blk_base = m_base.transformer.h[0]
    blk_mup = m_mup.transformer.h[0]
    assert blk_base.depth_mup_scale is None
    assert math.isclose(blk_mup.depth_mup_scale, expected_scale, rel_tol=1e-7)

    torch.manual_seed(123)
    x = torch.randn(2, 16, 64, device=device)

    # Attention branch delta
    with torch.no_grad():
        out_attn_base = blk_base._process_branch(x, blk_base.ln_1, blk_base.attn, blk_base.ln_3, blk_base.res_w1)
        out_attn_mup = blk_mup._process_branch(x, blk_mup.ln_1, blk_mup.attn, blk_mup.ln_3, blk_mup.res_w1)
        delta_attn_base = out_attn_base - x
        delta_attn_mup = out_attn_mup - x
        assert delta_attn_base.abs().max() > 1e-4
        assert torch.allclose(delta_attn_mup, delta_attn_base * expected_scale, atol=1e-5, rtol=1e-5)

        # MLP branch delta
        out_mlp_base = blk_base._process_branch(x, blk_base.ln_2, blk_base.mlp, blk_base.ln_4, blk_base.res_w2)
        out_mlp_mup = blk_mup._process_branch(x, blk_mup.ln_2, blk_mup.mlp, blk_mup.ln_4, blk_mup.res_w2)
        delta_mlp_base = out_mlp_base - x
        delta_mlp_mup = out_mlp_mup - x
        assert delta_mlp_base.abs().max() > 1e-4
        assert torch.allclose(delta_mlp_mup, delta_mlp_base * expected_scale, atol=1e-5, rtol=1e-5)


def test_hidden_lr_scaling_vs_non_hidden_invariance_aurora_and_adamw():
    """Hidden 2D matrices get base_lr / sqrt(L); embeddings, 1D, and routing keep base_lr."""
    n_layer = 16
    base_lr = 0.04
    expected_hidden_lr = base_lr / math.sqrt(n_layer)

    cfg = _small_config(n_layer=n_layer, use_depth_mup=True, depth_mup_alpha=1.0)
    model = GPT(cfg)

    # --- Aurora hybrid ---
    opt = get_optimizer("Aurora", {"weight_decay": 0.025, "mu": 0.95}, base_lr, model)
    param_to_lr = {}
    for g in opt.param_groups:
        for p in g["params"]:
            param_to_lr[id(p)] = g["lr"]

    hidden_checked = 0
    non_hidden_checked = 0
    for name, p in model.named_parameters():
        lr = param_to_lr[id(p)]
        if name.startswith("transformer.h.") and p.ndim >= 2:
            assert math.isclose(lr, expected_hidden_lr, rel_tol=1e-7), (
                f"hidden 2D {name} got lr={lr}, expected {expected_hidden_lr}"
            )
            assert opt.state[p]["use_aurora"] is True
            hidden_checked += 1
        else:
            assert math.isclose(lr, base_lr, rel_tol=1e-7), (
                f"non-hidden/1D {name} got lr={lr}, expected {base_lr}"
            )
            non_hidden_checked += 1

    assert hidden_checked > 0
    assert non_hidden_checked > 0

    # Explicitly verify key non-hidden tensors kept O(1) LR
    assert math.isclose(param_to_lr[id(model.transformer.wte.weight)], base_lr, rel_tol=1e-7)
    assert math.isclose(param_to_lr[id(model.attn_res_w)], base_lr, rel_tol=1e-7)
    assert math.isclose(param_to_lr[id(model.attn_res_w_k)], base_lr, rel_tol=1e-7)
    assert math.isclose(param_to_lr[id(model.attn_res_w_v)], base_lr, rel_tol=1e-7)
    assert math.isclose(param_to_lr[id(model.engram.embedding.weight)], base_lr, rel_tol=1e-7)

    # --- AdamW (configure_optimizers) ---
    adamw = model.configure_optimizers(0.1, base_lr, (0.9, 0.95), "cpu")
    adamw_lr = {id(p): g["lr"] for g in adamw.param_groups for p in g["params"]}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("transformer.h.") and p.dim() >= 2 and not getattr(p, "_no_weight_decay", False):
            assert math.isclose(adamw_lr[id(p)], expected_hidden_lr, rel_tol=1e-7), name
        else:
            assert math.isclose(adamw_lr[id(p)], base_lr, rel_tol=1e-7), name


def test_compiled_orig_mod_prefix_still_scales_hidden_lr():
    """torch.compile wraps modules under _orig_mod.; hidden 2D LR scaling must still match."""
    n_layer = 16
    base_lr = 0.04
    expected_hidden_lr = base_lr / math.sqrt(n_layer)
    cfg = _small_config(n_layer=n_layer, use_depth_mup=True, depth_mup_alpha=1.0, depth_mup_scale_lr=True)
    inner = GPT(cfg)

    class _CompiledWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self._orig_mod = m
            self.config = m.config
            self.lm_head = m.lm_head

    wrapped = _CompiledWrapper(inner)
    opt = get_optimizer("Aurora", {"weight_decay": 0.025, "mu": 0.95}, base_lr, wrapped)
    param_to_lr = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    hidden_count = 0
    for name, p in inner.named_parameters():
        lr = param_to_lr[id(p)]
        if name.startswith("transformer.h.") and p.ndim >= 2:
            assert math.isclose(lr, expected_hidden_lr, rel_tol=1e-7), name
            hidden_count += 1
        else:
            assert math.isclose(lr, base_lr, rel_tol=1e-7), name
    assert hidden_count > 0

    # depth_mup_scale_lr=False keeps all Aurora params at base_lr
    cfg_noscale = _small_config(n_layer=n_layer, use_depth_mup=True, depth_mup_alpha=1.0, depth_mup_scale_lr=False)
    m_ns = GPT(cfg_noscale)
    opt_ns = get_optimizer("Aurora", {"weight_decay": 0.025, "mu": 0.95}, base_lr, m_ns)
    for g in opt_ns.param_groups:
        assert math.isclose(g["lr"], base_lr, rel_tol=1e-7)


def test_c_proj_init_rules_and_attn_res_finiteness():
    """Verify zero_init_proj_layers=True stays zero; False avoids double 1/sqrt(L) scaling."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # zero_init_proj_layers=True stays zero
    m_zero = GPT(_small_config(n_layer=8, zero_init_proj_layers=True, use_depth_mup=True)).to(device)
    for name, p in m_zero.named_parameters():
        if name.endswith("c_proj.weight"):
            assert torch.equal(p, torch.zeros_like(p))

    # zero_init_proj_layers=False keeps std ~ 0.02 (not 0.02/sqrt(2L))
    torch.manual_seed(0)
    m_nz = GPT(_small_config(n_layer=16, n_embd=128, n_head=4, n_kv_head=4, zero_init_proj_layers=False, use_depth_mup=True))
    c_proj_stds = [p.std().item() for n, p in m_nz.named_parameters() if n.endswith("c_proj.weight")]
    mean_std = sum(c_proj_stds) / len(c_proj_stds)
    assert 0.015 < mean_std < 0.025, f"expected ~0.02, got {mean_std}"

    # Full forward + backward + Aurora step with 3-way AttnRes + Depth-uP is finite
    opt = get_optimizer("Aurora", {"weight_decay": 0.025, "mu": 0.95}, 0.03, m_zero)
    idx = torch.randint(0, 128, (2, 16), device=device)
    targets = torch.randint(0, 128, (2, 16), device=device)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        logits, loss = m_zero(idx, targets)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Primer_MLP + Lattice require CUDA")
def test_gpu_f111a_stack_with_depth_mup():
    """On GPU, verify full F111A stack (Primer_MLP + Lattice + 3-way AttnRes + Aurora) with Depth-uP."""
    cfg = _small_config(
        n_layer=4,
        n_embd=64,
        n_head=4,
        n_kv_head=4,
        activation="primer",
        mlp_expand=4,
        lattice_enabled=True,
        lattice_layers=[1, 2],
        lattice_dr=32,
        lattice_inj=True,
        lattice_film_after_qknorm=True,
        lattice_adamw=True,
        lattice_lr=0.001,
        lattice_wd=0.1,
        lattice_vstream=True,
        lattice_scan_impl="triton",
        lattice_film_impl="bf16cat",
        attn_res_split_qkv_triton=True,
        use_depth_mup=True,
        depth_mup_alpha=1.0,
    )
    model = GPT(cfg).cuda()
    base_lr = 0.03
    opt = get_optimizer("Aurora", {"weight_decay": 0.025, "mu": 0.95}, base_lr, model)

    param_to_lr = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    # Lattice params keep lattice_lr (0.001)
    for name, p in model.lattice.named_parameters():
        assert math.isclose(param_to_lr[id(p)], 0.001, rel_tol=1e-7), name
    # Primer_MLP c_fc / c_proj are 2D under transformer.h -> scaled by 1/sqrt(4) = 0.5
    assert math.isclose(param_to_lr[id(model.transformer.h[0].mlp.c_fc)], base_lr / 2.0, rel_tol=1e-7)
    assert math.isclose(param_to_lr[id(model.transformer.h[0].mlp.c_proj)], base_lr / 2.0, rel_tol=1e-7)
    # 1D scales keep base_lr
    assert math.isclose(param_to_lr[id(model.transformer.h[0].mlp.c_fc_scale)], base_lr, rel_tol=1e-7)

    idx = torch.randint(0, 128, (2, 16), device="cuda")
    targets = torch.randint(0, 128, (2, 16), device="cuda")
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(idx, targets)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
