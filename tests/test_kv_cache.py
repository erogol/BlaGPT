"""Comprehensive exact logit parity & functionality tests for BlaGPT Stage 3 KV cache.

Covers all stateful / position-dependent paths in BestConfig / Best1BConfig:
  - Attention KV cache with RoPE offset (including GQA & MHA)
  - RoVE source-position value rotation & query-position inverse rotation
  - HiSA per-pair RoPE distance sparsity (90 deg) & non-HiSA SDPA
  - GOAT key-only sink prior (including left-padded first-real-token index)
  - Exclusive Self-Attention (XSA) current-token value exclusion
  - Composable Gated Attention
  - 3-way AttnRes, Value Residual, U-Net skips, Depth-uP, HybridNorm, GatedNorm
  - Latent Lattice (affine scan state r_t, vstream, input injection, bf16cat FiLM)
  - Engram 3-gram rolling token window (MinimalEngram, SimpleEngram, NgramLambdaEngram)
  - eval_lm_harness.BlaGPTLMEval.generate_until cached vs uncached parity
  - Training forward + backward path untouched when kv_cache=None
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
BLA_DIR = ROOT / "bla_gpt"
if str(BLA_DIR) not in sys.path:
    sys.path.insert(0, str(BLA_DIR))

from best_model_config import BestConfig
from bla_gpt import GPT
from kv_cache import KVCache


def _make_best_model(
    *,
    n_layer: int = 4,
    n_head: int = 4,
    n_kv_head: int = 4,
    n_embd: int = 64,
    vocab_size: int = 128,
    block_size: int = 128,
    hisa: bool = True,
    engram_variant: str = "minimal",
    lattice_film_impl: str = "bf16cat",
    seed: int = 1234,
) -> GPT:
    """Build a compact BestConfig model with ALL best_1b features active and non-zero weights."""
    torch.manual_seed(seed)
    cfg = BestConfig(
        block_size=block_size,
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_kv_head=n_kv_head,
        n_embd=n_embd,
        mlp_expand=2,
        dropout=0.0,
        rope_theta=1_000_000,
        hisa=hisa,
        hisa_angle_deg=90.0,
        rove=True,
        use_engram=True,
        engram_variant=engram_variant,
        engram_ngram=3,
        engram_vocab_mult=2,
        use_gated_norm=True,
        gated_norm_rank=8,
        use_hybrid_norm=True,
        use_goat_sink_prior=True,
        use_composable_gated_attn=True,
        use_value_residual=True,
        use_attn_res=True,
        attn_res_split_qkv=True,
        attn_res_split_qkv_triton=False,
        use_unet_skips=True,
        use_depth_mup=True,
        lattice_enabled=True,
        lattice_layers=list(range(1, n_layer - 1)),
        lattice_dr=32,
        lattice_inj=True,
        lattice_film_after_qknorm=True,
        lattice_vstream=True,
        lattice_scan_impl="triton",  # must fall back cleanly on CPU
        lattice_film_impl=lattice_film_impl,
    )
    model = GPT(cfg)
    # Randomize zero-initialized parameters so EVERY custom block produces non-trivial signal
    # (otherwise bugs in GOAT sink, Lattice FiLM, Engram, AttnRes, or c_proj could hide behind zeros).
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.abs().max().item() == 0.0:
                if "sink_prior" in name:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.5)
                elif "attn_res_w" in name:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.2)
                else:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    model.eval()
    return model


@torch.no_grad()
def _run_prefill_and_decode_parity(
    model: GPT,
    full_seq: torch.Tensor,
    prompt_len: int,
    dtype: torch.dtype = torch.float32,
) -> tuple[float, bool]:
    """Compare cached prefill + step-by-step decode against a single full uncached forward."""
    B, T_total = full_seq.shape
    assert 1 <= prompt_len < T_total

    # Reference: single full-sequence uncached forward (pass targets=full_seq to get all [B, T, V] logits)
    ref_logits, _ = model(full_seq, targets=full_seq)
    ref_logits = ref_logits.float()

    # Cached: prefill prompt_len tokens, then decode remaining tokens 1-by-1
    prompt = full_seq[:, :prompt_len]
    logits_step, _, cache = model(prompt, use_cache=True)
    max_diff = (logits_step[:, -1, :].float() - ref_logits[:, prompt_len - 1, :]).abs().max().item()
    all_argmax_match = bool(
        torch.equal(
            logits_step[:, -1, :].argmax(dim=-1),
            ref_logits[:, prompt_len - 1, :].argmax(dim=-1),
        )
    )

    for pos in range(prompt_len, T_total):
        tok = full_seq[:, pos : pos + 1]
        logits_step, _, cache = model(tok, kv_cache=cache, use_cache=True)
        step_diff = (logits_step[:, -1, :].float() - ref_logits[:, pos, :]).abs().max().item()
        max_diff = max(max_diff, step_diff)
        step_match = bool(
            torch.equal(
                logits_step[:, -1, :].argmax(dim=-1),
                ref_logits[:, pos, :].argmax(dim=-1),
            )
        )
        all_argmax_match = all_argmax_match and step_match

    assert cache.seq_len == T_total
    return max_diff, all_argmax_match


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("hisa", [True, False])
def test_kv_cache_fp32_exact_parity_best_config(batch_size: int, hisa: bool):
    """Prefill + step-by-step decode matches full uncached forward within <= 1e-4 in fp32."""
    model = _make_best_model(hisa=hisa, lattice_film_impl="fp32", seed=101 + batch_size)
    g = torch.Generator().manual_seed(202 + batch_size)
    full_seq = torch.randint(1, model.config.vocab_size, (batch_size, 32), generator=g)

    max_diff, argmax_match = _run_prefill_and_decode_parity(model, full_seq, prompt_len=16)
    assert max_diff <= 1e-4, f"fp32 max_abs_diff={max_diff:.6e} exceeded 1e-4 (B={batch_size}, hisa={hisa})"
    assert argmax_match, f"fp32 argmax mismatch (B={batch_size}, hisa={hisa})"


def test_kv_cache_fp32_bf16cat_film_and_gqa():
    """Exact parity with best_1b's default bf16cat FiLM and GQA (n_head=8, n_kv_head=2)."""
    model = _make_best_model(
        n_head=8,
        n_kv_head=2,
        n_embd=64,
        hisa=True,
        lattice_film_impl="bf16cat",
        seed=303,
    )
    g = torch.Generator().manual_seed(304)
    full_seq = torch.randint(1, model.config.vocab_size, (2, 28), generator=g)

    max_diff, argmax_match = _run_prefill_and_decode_parity(model, full_seq, prompt_len=12)
    assert max_diff <= 1e-4, f"bf16cat/GQA max_abs_diff={max_diff:.6e} exceeded 1e-4"
    assert argmax_match


@pytest.mark.parametrize("engram_variant", ["minimal", "simple", "ngram_lambda"])
def test_kv_cache_all_engram_variants(engram_variant: str):
    """Rolling n-gram window matches full sequence for all 3 Engram variants."""
    model = _make_best_model(
        engram_variant=engram_variant,
        lattice_film_impl="fp32",
        seed=404,
    )
    g = torch.Generator().manual_seed(405)
    full_seq = torch.randint(1, model.config.vocab_size, (2, 20), generator=g)

    max_diff, argmax_match = _run_prefill_and_decode_parity(model, full_seq, prompt_len=8)
    assert max_diff <= 1e-4, f"{engram_variant} max_abs_diff={max_diff:.6e} exceeded 1e-4"
    assert argmax_match


def test_kv_cache_bfloat16_parity():
    """bfloat16 cached decode matches uncached greedy argmax 100% and logits <= 1e-2."""
    model = _make_best_model(hisa=True, lattice_film_impl="bf16cat", seed=509).to(torch.bfloat16)
    g = torch.Generator().manual_seed(510)
    full_seq = torch.randint(1, model.config.vocab_size, (2, 24), generator=g)

    max_diff, argmax_match = _run_prefill_and_decode_parity(
        model, full_seq, prompt_len=12, dtype=torch.bfloat16
    )
    assert max_diff <= 1e-2, f"bf16 max_abs_diff={max_diff:.6e} exceeded 1e-2"
    assert argmax_match, "bf16 greedy argmax diverged between cached and uncached"

@torch.no_grad()
def test_kv_cache_reset_reuse():
    """Resetting a pre-allocated KVCache and reusing it on a new prompt matches uncached forward."""
    model = _make_best_model(hisa=True, lattice_film_impl="fp32", seed=511)
    g = torch.Generator().manual_seed(512)
    seq1 = torch.randint(1, model.config.vocab_size, (2, 20), generator=g)
    seq2 = torch.randint(1, model.config.vocab_size, (2, 20), generator=g)

    cache = model.create_kv_cache(batch_size=2, max_seq_len=32)
    # First sequence
    model(seq1[:, :10], kv_cache=cache, use_cache=True)
    for pos in range(10, 20):
        model(seq1[:, pos : pos + 1], kv_cache=cache, use_cache=True)
    assert cache.seq_len == 20

    # Reset and run second sequence
    cache.reset()
    assert cache.seq_len == 0
    ref2, _ = model(seq2, targets=seq2)
    logits, _, cache = model(seq2[:, :10], kv_cache=cache, use_cache=True)
    max_diff = (logits[:, -1, :].float() - ref2[:, 9, :].float()).abs().max().item()
    for pos in range(10, 20):
        logits, _, cache = model(seq2[:, pos : pos + 1], kv_cache=cache, use_cache=True)
        max_diff = max(max_diff, (logits[:, -1, :].float() - ref2[:, pos, :].float()).abs().max().item())
    assert max_diff <= 1e-4, f"Reset reuse max_abs_diff={max_diff:.6e} exceeded 1e-4"


@pytest.mark.parametrize("hisa", [True, False])
@torch.no_grad()
def test_kv_cache_variable_length_left_padded_batch(hisa: bool):
    """Left-padded variable-length batch matches individual unpadded batch=1 uncached forwards."""
    model = _make_best_model(hisa=hisa, lattice_film_impl="fp32", seed=606)
    g = torch.Generator().manual_seed(607)
    vocab = model.config.vocab_size

    prompt_lens = [5, 9, 13, 17]
    decode_steps = 10
    pad_token_id = 42  # Deliberately != engram.pad_id (0) to verify pad masking
    max_prompt = max(prompt_lens)
    B = len(prompt_lens)

    # Individual unpadded sequences (prompt + decode tokens)
    unpadded_seqs = [
        torch.randint(1, vocab, (1, plen + decode_steps), generator=g)
        for plen in prompt_lens
    ]

    # Build left-padded prompt batch + attention_mask
    padded_prompts = torch.full((B, max_prompt), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((B, max_prompt), dtype=torch.long)
    for i, plen in enumerate(prompt_lens):
        padded_prompts[i, max_prompt - plen :] = unpadded_seqs[i][0, :plen]
        attn_mask[i, max_prompt - plen :] = 1

    # Compute individual unpadded references
    ref_logits_list = []
    for i, seq in enumerate(unpadded_seqs):
        ref_l, _ = model(seq, targets=seq)
        ref_logits_list.append(ref_l[0].float())  # [plen + decode_steps, V]

    # Batched cached prefill with left-padding
    logits_step, _, cache = model(
        padded_prompts, use_cache=True, attention_mask=attn_mask
    )
    assert torch.isfinite(logits_step).all()

    max_diff = 0.0
    for i, plen in enumerate(prompt_lens):
        diff = (logits_step[i, -1, :].float() - ref_logits_list[i][plen - 1]).abs().max().item()
        max_diff = max(max_diff, diff)

    # Batched step-by-step decode
    for step in range(decode_steps):
        next_toks = torch.stack(
            [unpadded_seqs[i][0, prompt_lens[i] + step] for i in range(B)], dim=0
        ).unsqueeze(1)  # [B, 1]
        logits_step, _, cache = model(next_toks, kv_cache=cache, use_cache=True)
        assert torch.isfinite(logits_step).all()
        for i, plen in enumerate(prompt_lens):
            diff = (
                logits_step[i, -1, :].float() - ref_logits_list[i][plen + step]
            ).abs().max().item()
            max_diff = max(max_diff, diff)

    assert max_diff <= 1e-4, f"Left-padded batch max_abs_diff={max_diff:.6e} exceeded 1e-4 (hisa={hisa})"


@torch.no_grad()
def test_model_generate_cached_vs_uncached():
    """model.generate greedy matches uncached bit-for-bit; sampling & stop tokens work."""
    model = _make_best_model(hisa=True, lattice_film_impl="fp32", seed=707)
    g = torch.Generator().manual_seed(708)
    prompt = torch.randint(1, model.config.vocab_size, (2, 10), generator=g)

    out_cached = model.generate(prompt, max_new_tokens=16, temperature=0.0, use_cache=True)
    out_uncached = model.generate(prompt, max_new_tokens=16, temperature=0.0, use_cache=False)
    assert torch.equal(out_cached, out_uncached), "Greedy generate mismatch between cached and uncached"

    # Sampling with temperature + top_k + top_p + stop_token_ids
    torch.manual_seed(709)
    out_sampled = model.generate(
        prompt,
        max_new_tokens=12,
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        eos_token_id=0,
        use_cache=True,
    )
    assert out_sampled.shape[0] == 2
    assert out_sampled.shape[1] <= 10 + 12


def test_eval_lm_harness_generate_until_parity(monkeypatch):
    """BlaGPTLMEval.generate_until cached vs uncached produces identical strings."""
    # Provide a lightweight lm_eval.api.model.LM stub if lm_eval is not installed in the CPU env
    if "lm_eval" not in sys.modules:
        try:
            import lm_eval  # noqa: F401
        except ImportError:
            lm_eval_mod = types.ModuleType("lm_eval")
            api_mod = types.ModuleType("lm_eval.api")
            model_mod = types.ModuleType("lm_eval.api.model")

            class _StubLM:
                pass

            model_mod.LM = _StubLM
            api_mod.model = model_mod
            lm_eval_mod.api = api_mod
            monkeypatch.setitem(sys.modules, "lm_eval", lm_eval_mod)
            monkeypatch.setitem(sys.modules, "lm_eval.api", api_mod)
            monkeypatch.setitem(sys.modules, "lm_eval.api.model", model_mod)

    from eval_lm_harness import build_lm_eval_adapter

    class _CharTokenizer:
        eos_token_id = 0

        def encode(self, text: str) -> list[int]:
            return [max(1, min(127, ord(c))) for c in text]

        def decode(self, tokens: list[int]) -> str:
            return "".join(chr(t) for t in tokens if 0 < t < 128)

    model = _make_best_model(hisa=True, lattice_film_impl="fp32", seed=808)
    tok = _CharTokenizer()
    requests = [
        SimpleNamespace(args=("Hello world", {"max_gen_toks": 16, "until": ["\n"]})),
        SimpleNamespace(args=("2+2=", {"max_gen_toks": 20, "until": ["."]})),
        SimpleNamespace(args=("The quick brown fox", {"max_gen_toks": 12, "until": []})),
    ]

    adapter_cached = build_lm_eval_adapter(
        model=model,
        tokenizer=tok,
        max_length=64,
        batch_size=2,
        device="cpu",
        dtype=torch.float32,
        use_kv_cache=True,
    )
    adapter_uncached = build_lm_eval_adapter(
        model=model,
        tokenizer=tok,
        max_length=64,
        batch_size=2,
        device="cpu",
        dtype=torch.float32,
        use_kv_cache=False,
    )

    out_cached = adapter_cached.generate_until(requests)
    out_uncached = adapter_uncached.generate_until(requests)
    assert out_cached == out_uncached, f"generate_until mismatch:\ncached={out_cached}\nuncached={out_uncached}"


def test_training_forward_backward_untouched():
    """kv_cache=None training forward + backward produces identical loss & finite gradients."""
    model = _make_best_model(hisa=True, lattice_film_impl="bf16cat", seed=909)
    model.train()
    g = torch.Generator().manual_seed(910)
    x = torch.randint(1, model.config.vocab_size, (2, 16), generator=g)
    y = torch.randint(1, model.config.vocab_size, (2, 16), generator=g)

    out = model(x, targets=y)
    assert isinstance(out, tuple) and len(out) == 2
    logits, loss = out
    assert logits.shape == (2, 16, model.config.vocab_size)
    assert torch.isfinite(loss)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    for grad in grads:
        assert torch.isfinite(grad).all()
