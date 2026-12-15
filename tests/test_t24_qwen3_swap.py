"""Unit tests for T24 Qwen3 tokenizer swap: uint32 shards, hybrid init, freeze_trunk, and top-K KL."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from bla_gpt import GPT, GPTConfig
from convert_qwen3_tokenizer import build_hybrid_qwen3_embeddings
from data_loaders import (
    CachedHFValidationLoader,
    DataShard,
    HFDatasetConfig,
    TokenShardDataLoader,
    compute_bpb,
)
from losses import compute_topk_kl_loss, extract_teacher_topk_logprobs
from optimizers import freeze_trunk, get_optimizer


def _write_uint32_shards(tmp_path: Path, n_shards: int = 3, blocks_per_shard: int = 4, block_size: int = 16):
    rng = np.random.default_rng(42)
    for sid in range(n_shards):
        # Include token IDs well above uint16 max (65535) up to 151935
        arr = rng.integers(65536, 151936, size=(blocks_per_shard, block_size), dtype=np.uint32)
        arr[0, 0] = 151643
        arr[0, 1] = 151935
        arr.tofile(tmp_path / f"shard_{sid:04d}_tokens.bin")
    manifest = {
        "num_shards": n_shards,
        "blocks_per_shard": blocks_per_shard,
        "block_size": block_size,
        "token_dtype": "uint32",
        "vocab_size": 151936,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_uint32_token_shard_loader_and_resume(tmp_path: Path):
    """TokenShardDataLoader auto-detects uint32 from manifest, preserves >65535 IDs, and resumes exactly."""
    _write_uint32_shards(tmp_path, n_shards=3, blocks_per_shard=4, block_size=16)

    loader0 = TokenShardDataLoader(
        data_dir=str(tmp_path),
        batch_size=2,
        seq_length=8,
        process_rank=0,
        num_processes=2,
        device="cpu",
    )
    loader1 = TokenShardDataLoader(
        data_dir=str(tmp_path),
        batch_size=2,
        seq_length=8,
        process_rank=1,
        num_processes=2,
        device="cpu",
    )
    assert loader0.token_dtype == np.uint32
    assert loader0.total_blocks == 12
    assert loader0.ntok_total == 12 * 16

    x0, y0 = loader0.next_batch()
    x1, y1 = loader1.next_batch()
    assert x0.shape == (2, 8) and y0.shape == (2, 8)
    assert x0.dtype == torch.int64
    assert int(x0[0, 0]) == 151643
    assert int(x0[0, 1]) == 151935
    assert int(x0.max()) > 65535
    assert not torch.equal(x0, x1)

    # Advance across shard boundary, save state, resume in fresh loader
    for _ in range(3):
        loader0.next_batch()
    saved = loader0.state_dict()
    expected_x, expected_y = loader0.next_batch()

    resumed = TokenShardDataLoader(
        data_dir=str(tmp_path),
        batch_size=2,
        seq_length=8,
        process_rank=0,
        num_processes=2,
        device="cpu",
    )
    resumed.load_state_dict(saved)
    got_x, got_y = resumed.next_batch()
    assert torch.equal(got_x, expected_x)
    assert torch.equal(got_y, expected_y)


def test_uint32_val_cache_and_bpb(tmp_path: Path):
    """CachedHFValidationLoader writes/reads uint32 DataShard v2 for >65535 vocabs and computes exact BPB."""

    class FakeQwenTokenizer:
        vocab_size = 151936
        eos_token_id = 151643

        def encode(self, text: str):
            # Emit high token IDs > 65535
            return [70000 + (ord(c) % 80000) for c in text]

    samples = [{"text": f"Hello world sample {i} with UTF-8 café"} for i in range(20)]
    cfg = HFDatasetConfig(
        dataset_name="fake/val",
        dataset_config=None,
        split="train",
        text_column="text",
        take_samples=None,
        cache_tokens=True,
        cache_dir=str(tmp_path),
    )
    tok = FakeQwenTokenizer()
    loader = CachedHFValidationLoader(
        config=cfg,
        tokenizer=tok,
        batch_size=2,
        seq_length=16,
        process_rank=0,
        num_processes=1,
        tokenizer_backend="huggingface",
        tokenizer_name="Qwen/Qwen3-8B",
        device="cpu",
        base_dataset=samples,
    )
    assert loader._tokens.dtype == np.uint32
    assert int(loader._tokens.max()) >= 151643

    # Reload from disk via DataShard v2
    reloaded = DataShard.load_data_shard(loader.cache_path)
    assert reloaded.dtype == np.uint32
    assert np.array_equal(reloaded, loader._tokens)

    expected_bytes = sum(len(s["text"].encode("utf-8")) for s in samples)
    assert loader.total_utf8_bytes == expected_bytes
    bpb = loader.bpb_from_loss(2.5)
    assert math.isclose(bpb, compute_bpb(2.5, loader.ntok_total, expected_bytes), rel_tol=1e-9)


def test_hybrid_qwen3_embeddings_invariants():
    """Hybrid init preserves exact copies, special tokens, FVT non-UTF8, norm_ratio~1.0, and finiteness."""
    rng = np.random.default_rng(7)
    d_in, d_out = 32, 24
    target_v = 400

    # Create synthetic shared + non-shared byte vocabularies
    cosmo_b2id = {bytes([b]): b + 10 for b in range(256)}
    qwen_b2id = {bytes([b]): b for b in range(256)}
    # Add 40 shared multi-byte ASCII tokens
    for i in range(40):
        tok_b = f"word_{i}".encode("utf-8")
        cosmo_b2id[tok_b] = 300 + i
        qwen_b2id[tok_b] = 256 + i
    # Add 20 Qwen-only valid UTF-8 tokens
    for i in range(20):
        tok_b = f"qwen_only_{i}".encode("utf-8")
        qwen_b2id[tok_b] = 300 + i
    # Add 5 Qwen-only non-UTF-8 partial byte sequences
    non_utf8_seqs = [b"\xff\xfe", b"\x80\x81", b"\xc3\x28", b"\xe2\x28\xa1", b"\xf0\x28\x8c\xbc"]
    for i, seq in enumerate(non_utf8_seqs):
        qwen_b2id[seq] = 320 + i

    wte_qwen = rng.normal(0.0, 0.5, size=(target_v, d_in)).astype(np.float32)
    # Linear map + small noise so Ridge has strong signal
    true_w = rng.normal(0.0, 0.3, size=(d_in, d_out))
    wte_bla = rng.normal(0.0, 1.0, size=(360, d_out)).astype(np.float32)
    for b, qid in qwen_b2id.items():
        if b in cosmo_b2id:
            wte_bla[cosmo_b2id[b]] = (wte_qwen[qid] @ true_w + rng.normal(0.0, 0.05, size=d_out)).astype(np.float32)

    special_map = {0: 350, 1: 351, 2: 352}
    new_wte, stats = build_hybrid_qwen3_embeddings(
        wte_blagpt=wte_bla,
        wte_qwen3=wte_qwen,
        cosmo_b2id=cosmo_b2id,
        qwen_b2id=qwen_b2id,
        target_vocab_size=target_v,
        ridge_lam=10.0,
        special_token_map=special_map,
    )

    assert new_wte.shape == (target_v, d_out)
    assert np.all(np.isfinite(new_wte))
    # Exact byte-match copy invariant
    for b in set(cosmo_b2id) & set(qwen_b2id):
        np.testing.assert_allclose(new_wte[qwen_b2id[b]], wte_bla[cosmo_b2id[b]], rtol=0, atol=1e-6)
    # Special token copy invariant
    for src_id, dst_id in special_map.items():
        np.testing.assert_allclose(new_wte[dst_id], wte_bla[src_id], rtol=0, atol=1e-6)
    # Non-UTF-8 FVT invariant: mean of constituent single-byte embeddings
    for i, seq in enumerate(non_utf8_seqs):
        expected_fvt = np.mean([wte_bla[cosmo_b2id[bytes([x])]] for x in seq], axis=0)
        np.testing.assert_allclose(new_wte[320 + i], expected_fvt, rtol=1e-5, atol=1e-5)
    # Frobenius norm ratio on shared tokens == 1.000
    assert math.isclose(stats["shared_ridge_norm_ratio"], 1.0, rel_tol=1e-5)
    assert stats["fvt_non_utf8_count"] == len(non_utf8_seqs)
    assert stats["ridge_scale_utf8_count"] == 20


def test_freeze_trunk_and_engram_table_size_override():
    """freeze_trunk trains ONLY wte/lm_head + Engram; trunk/lattice/norms stay bit-identical after Aurora step."""
    cfg = GPTConfig(
        block_size=32,
        vocab_size=512,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=32,
        mlp_expand=2,
        activation="primer",
        tie_embed_weights=True,
        use_engram=True,
        engram_variant="minimal",
        engram_ngram=3,
        engram_table_size=128,  # Decoupled from 5 * 512 = 2560
        lattice_enabled=True,
        lattice_layers=[0, 1],
        lattice_adamw=True,
        use_unet_skips=True,
        dropout=0.0,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    assert model.engram.embedding.num_embeddings == 128

    trainable, frozen = freeze_trunk(model)
    assert len(trainable) > 0 and len(frozen) > 0
    for name in trainable:
        assert ("wte" in name) or ("lm_head" in name) or ("engram" in name), f"Unexpected trainable: {name}"
    for name in frozen:
        assert ("wte" not in name) and ("lm_head" not in name) and ("engram" not in name), f"Unexpected frozen: {name}"

    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = get_optimizer("Aurora", {"weight_decay": 0.0, "mu": 0.9}, lr=0.01, model=model)

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(x, targets=y)
    loss.backward()

    for n, p in model.named_parameters():
        if n in frozen:
            assert p.grad is None, f"Frozen param {n} received gradient"
        else:
            assert p.grad is not None, f"Trainable param {n} missing gradient"

    opt.step()

    for n, p in model.named_parameters():
        if n in frozen:
            assert torch.equal(p.detach(), before[n]), f"Frozen param {n} changed after step"
    assert not torch.equal(model.transformer.wte.weight.detach(), before["transformer.wte.weight"])


def test_qwen3_topk_kl_finite_and_teacher_frozen():
    """Online top-K KL with frozen teacher yields finite loss and leaves teacher weights unchanged."""

    class TinyTeacher(nn.Module):
        def __init__(self, vocab: int = 1024, dim: int = 32):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, idx):
            return self.lm_head(self.emb(idx))

    torch.manual_seed(1)
    vocab = 1024
    teacher = TinyTeacher(vocab=vocab, dim=32).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_before = {n: p.detach().clone() for n, p in teacher.named_parameters()}

    student_logits = torch.randn(2, 8, vocab, requires_grad=True)
    idx = torch.randint(0, vocab, (2, 8))
    targets = torch.randint(0, vocab, (2, 8))

    topk_idx, topk_logp = extract_teacher_topk_logprobs(teacher, idx, topk=256, temperature=1.0)
    assert topk_idx.shape == (2, 8, 256)
    assert topk_logp.shape == (2, 8, 256)
    assert torch.isfinite(topk_logp).all()

    kl = compute_topk_kl_loss(student_logits, targets, topk_idx, topk_logp, temperature=1.0)
    assert torch.isfinite(kl) and float(kl.item()) >= 0.0
    kl.backward()
    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()

    for n, p in teacher.named_parameters():
        assert p.grad is None
        assert torch.equal(p.detach(), teacher_before[n])
