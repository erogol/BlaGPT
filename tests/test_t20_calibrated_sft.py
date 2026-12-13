"""Unit tests for T20 Option A calibrated SFT components.

Covers:
1. Single-conversation length-bucketed SFT loader (isolation, padding, >max_seq_len filter, resume).
2. Active-token-weighted replay (~20% of non-masked active loss tokens across ranks).
3. Global token-averaged loss gradient parity across grad_accum=1 vs grad_accum=3.
4. Engram embedding table freeze (grad is None) while Engram gate_proj remains trainable.
5. AdamW weight_decay=0.0 on embeddings and Engram params, 0.01 on trunk weights.
6. WiSE-FT linear merge excluding <|im_start|> (1) and <|im_end|> (2) from base interpolation.
7. Exact analytical per-sample logit-gradient norm parity vs PyTorch autograd (T17 telemetry).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

BLA_GPT_DIR = str(Path(__file__).resolve().parent.parent / "bla_gpt")
if BLA_GPT_DIR not in sys.path:
    sys.path.insert(0, BLA_GPT_DIR)

from data_loaders import (
    SFTBucketedDataLoader,
    render_chatml_with_mask,
    save_bucketed_sft_dataset,
)
from engram import MinimalEngram
from merge_wise_ft import merge_wise_ft_checkpoints, merge_wise_ft_state_dicts
from optimizers import freeze_engram_table, get_optimizer
from tokenizers_config import TokenizerConfig, TokenizerWrapper
from train_flex import compute_per_sample_logit_grad_norms


@pytest.fixture(scope="module")
def cosmo2_tokenizer():
    return TokenizerWrapper(
        TokenizerConfig(backend="huggingface", name="HuggingFaceTB/cosmo2-tokenizer")
    )


def test_bucketed_single_conversation_isolation_and_filter(tmp_path, cosmo2_tokenizer):
    """One conversation per row, right-padded with -1 targets, >max_seq_len filtered out."""
    short_msgs = [
        {"role": "user", "content": "Say hi."},
        {"role": "assistant", "content": "Hello!"},
    ]
    med_msgs = [
        {"role": "user", "content": "Explain gravity " * 12},
        {"role": "assistant", "content": "Gravity pulls masses together. " * 10},
    ]
    too_long_msgs = [
        {"role": "user", "content": "word " * 200},
        {"role": "assistant", "content": "reply " * 200},
    ]
    samples = []
    for _ in range(8):
        samples.append(render_chatml_with_mask(short_msgs, cosmo2_tokenizer))
    for _ in range(8):
        samples.append(render_chatml_with_mask(med_msgs, cosmo2_tokenizer))
    # Too long (>128) and zero-assistant sample must be filtered out
    samples.append(render_chatml_with_mask(too_long_msgs, cosmo2_tokenizer))
    samples.append(render_chatml_with_mask([{"role": "user", "content": "No reply"}], cosmo2_tokenizer))

    sft_dir = tmp_path / "sft_bucketed"
    manifest = save_bucketed_sft_dataset(
        samples,
        out_dir=str(sft_dir),
        max_seq_len=128,
        buckets=(32, 128),
        pad_token_id=cosmo2_tokenizer.eos_token_id,
    )
    assert manifest["num_conversations"] == 16
    assert manifest["dropped_too_long"] == 1
    assert manifest["dropped_no_asst"] == 1

    loader = SFTBucketedDataLoader(
        sft_data_dir=str(sft_dir),
        micro_token_budget=128,
        max_seq_len=128,
        process_rank=0,
        num_processes=2,
        buckets=(32, 128),
        pad_token_id=cosmo2_tokenizer.eos_token_id,
        seed=42,
        device="cpu",
    )
    loader_r1 = SFTBucketedDataLoader(
        sft_data_dir=str(sft_dir),
        micro_token_budget=128,
        max_seq_len=128,
        process_rank=1,
        num_processes=2,
        buckets=(32, 128),
        pad_token_id=cosmo2_tokenizer.eos_token_id,
        seed=42,
        device="cpu",
    )

    seen_buckets = set()
    for _ in range(6):
        x0, y0 = loader.next_batch()
        x1, y1 = loader_r1.next_batch()
        # Both ranks must get identical shapes on every microbatch
        assert x0.shape == x1.shape == y0.shape == y1.shape
        seen_buckets.add(x0.shape[1])
        for row_idx in range(x0.shape[0]):
            meta = loader.last_batch_meta[row_idx]
            lx = meta["conv_len"]
            # Right padding must be pad_token_id in x and -1 in y
            if lx < x0.shape[1]:
                assert (x0[row_idx, lx:] == cosmo2_tokenizer.eos_token_id).all()
                assert (y0[row_idx, lx:] == -1).all()
            # Unmasked tokens must decode to EXACTLY one assistant turn + <|im_end|>
            unmasked = [int(t) for t in y0[row_idx].tolist() if t != -1]
            decoded = cosmo2_tokenizer.decode(unmasked)
            assert decoded.endswith("<|im_end|>")
            assert decoded.count("<|im_end|>") == 1
            assert 1 not in unmasked  # <|im_start|> never unmasked
    assert seen_buckets == {32, 128}

    # Deterministic resume
    st = loader.state_dict()
    xr1, yr1 = loader.next_batch()
    xr2, yr2 = loader.next_batch()
    loader_res = SFTBucketedDataLoader(
        sft_data_dir=str(sft_dir),
        micro_token_budget=128,
        max_seq_len=128,
        process_rank=0,
        num_processes=2,
        buckets=(32, 128),
        pad_token_id=cosmo2_tokenizer.eos_token_id,
        seed=42,
        device="cpu",
    )
    loader_res.load_state_dict(st)
    xg1, yg1 = loader_res.next_batch()
    xg2, yg2 = loader_res.next_batch()
    assert torch.equal(xr1, xg1) and torch.equal(yr1, yg1)
    assert torch.equal(xr2, xg2) and torch.equal(yr2, yg2)


def test_bucketed_loader_active_token_replay_fraction(tmp_path):
    """Replay ratio controls fraction of ACTIVE (non-masked) loss tokens (~20%), not row count."""
    # SFT convs: length 40 (bucket 64), only 10 active assistant tokens each (~15.6% density)
    sft_samples = []
    for i in range(64):
        toks = list(range(100 + (i % 50), 100 + (i % 50) + 41))
        msk = [0] * 31 + [1] * 10
        sft_samples.append((toks, msk))

    sft_dir = tmp_path / "sft"
    save_bucketed_sft_dataset(sft_samples, str(sft_dir), max_seq_len=64, buckets=(64,))

    # Replay shards: block_size=64, full-token loss (63 active tokens per 64-tok row = 6.3x SFT!)
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    (replay_dir / "manifest.json").write_text(json.dumps({"block_size": 64}))
    replay_blocks = np.arange(5000, 5000 + 200 * 64, dtype=np.uint16).reshape(200, 64)
    replay_blocks.tofile(replay_dir / "shard_0000_tokens.bin")

    loaders = [
        SFTBucketedDataLoader(
            sft_data_dir=str(sft_dir),
            micro_token_budget=128,
            max_seq_len=64,
            process_rank=r,
            num_processes=2,
            buckets=(64,),
            replay_data_dir=str(replay_dir),
            replay_ratio=0.20,
            seed=123,
            device="cpu",
        )
        for r in range(2)
    ]

    sft_active = 0
    replay_active = 0
    sft_rows = 0
    replay_rows = 0
    for _ in range(120):
        for ld in loaders:
            x, y = ld.next_batch()
            valid_toks = int((y != -1).sum().item())
            if ld.last_batch_meta[0]["is_replay"]:
                replay_active += valid_toks
                replay_rows += x.shape[0]
            else:
                sft_active += valid_toks
                sft_rows += x.shape[0]

    active_frac = replay_active / (sft_active + replay_active)
    row_frac = replay_rows / (sft_rows + replay_rows)
    assert 0.18 <= active_frac <= 0.22, f"Expected ~0.20 active-token replay, got {active_frac:.4f}"
    # Because replay has 6.3x more active tokens per row, row_frac must be much smaller than 0.20
    assert row_frac < 0.08, f"Expected row_frac << 0.20 (token-weighted), got {row_frac:.4f}"


def test_global_token_averaged_loss_parity_across_grad_accum():
    """Global token-averaged loss across grad_accum=3 matches single giant batch grad_accum=1."""
    torch.manual_seed(7)
    vocab, dim = 32, 16
    m1 = nn.Sequential(nn.Embedding(vocab, dim), nn.Linear(dim, vocab, bias=False))
    m3 = nn.Sequential(nn.Embedding(vocab, dim), nn.Linear(dim, vocab, bias=False))
    m3.load_state_dict(m1.state_dict())

    # 3 microbatches with wildly different valid token counts: 2, 11, and 5
    xs = [torch.randint(0, vocab, (2, 8)) for _ in range(3)]
    ys = [torch.full((2, 8), -1, dtype=torch.long) for _ in range(3)]
    ys[0][0, :2] = torch.randint(0, vocab, (2,))
    ys[1][0, :8] = torch.randint(0, vocab, (8,))
    ys[1][1, :3] = torch.randint(0, vocab, (3,))
    ys[2][1, :5] = torch.randint(0, vocab, (5,))

    # Reference: single giant batch (grad_accum = 1)
    x_all = torch.cat(xs, dim=0)
    y_all = torch.cat(ys, dim=0)
    loss_ref = F.cross_entropy(m1(x_all).view(-1, vocab), y_all.view(-1), ignore_index=-1)
    loss_ref.backward()

    # Global token-averaged accumulation (grad_accum = 3, world_size = 1)
    total_valid = 0.0
    total_loss_sum = 0.0
    for x_i, y_i in zip(xs, ys):
        logits_i = m3(x_i)
        n_valid_i = y_i.ne(-1).sum().float()
        loss_i = F.cross_entropy(logits_i.view(-1, vocab), y_i.view(-1), ignore_index=-1)
        scaled = loss_i * n_valid_i
        scaled.backward()
        total_valid += float(n_valid_i.item())
        total_loss_sum += float(scaled.detach().item())

    grads = [p.grad for p in m3.parameters() if p.grad is not None]
    torch._foreach_mul_(grads, 1.0 / total_valid)

    assert abs((total_loss_sum / total_valid) - float(loss_ref.item())) < 1e-6
    for p1, p3 in zip(m1.parameters(), m3.parameters()):
        assert torch.allclose(p1.grad, p3.grad, atol=1e-6, rtol=1e-5)


def test_freeze_engram_table_and_zero_wd_param_groups():
    """freeze_engram_table freezes engram.embedding.weight (grad is None) while keeping gate_proj trainable; AdamW gives WD=0 to embeddings and Engram."""
    class MiniEngramModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.ModuleDict({"wte": nn.Embedding(64, 16)})
            self.engram = MinimalEngram(hidden_size=16, table_size=128, ngram=3)
            self.trunk = nn.Linear(16, 16, bias=False)
            self.lm_head = nn.Linear(16, 64, bias=False)
            self.lm_head.weight = self.transformer["wte"].weight

        def forward(self, idx):
            h = self.transformer["wte"](idx)
            h = h + self.engram(h, idx)
            h = self.trunk(h)
            return self.lm_head(h)

    model = MiniEngramModel()
    nn.init.normal_(model.engram.embedding.weight, std=0.02)
    orig_engram_table = model.engram.embedding.weight.detach().clone()

    frozen = freeze_engram_table(model)
    assert frozen == ["engram.embedding.weight"]
    assert not model.engram.embedding.weight.requires_grad
    assert model.engram.gate_proj.weight.requires_grad
    assert model.engram.gate_proj.bias.requires_grad

    opt = get_optimizer("AdamW", {"weight_decay": 0.01}, lr=1e-3, model=model)
    wd_by_id = {}
    for g in opt.param_groups:
        for p in g["params"]:
            wd_by_id[id(p)] = g["weight_decay"]

    assert id(model.engram.embedding.weight) not in wd_by_id
    assert wd_by_id[id(model.transformer["wte"].weight)] == 0.0
    assert wd_by_id[id(model.engram.gate_proj.weight)] == 0.0
    assert wd_by_id[id(model.engram.gate_proj.bias)] == 0.0
    assert wd_by_id[id(model.trunk.weight)] == 0.01

    idx = torch.randint(0, 64, (2, 12))
    loss = model(idx).pow(2).mean()
    loss.backward()
    assert model.engram.embedding.weight.grad is None
    assert model.engram.gate_proj.weight.grad is not None
    opt.step()
    assert torch.equal(model.engram.embedding.weight, orig_engram_table)


def test_wise_ft_merge_excludes_special_tokens(tmp_path):
    """WiSE-FT linearly interpolates all weights EXCEPT <|im_start|> (1) and <|im_end|> (2) embedding rows."""
    base_sd = {
        "_orig_mod.transformer.wte.weight": torch.zeros(10, 4, dtype=torch.bfloat16),
        "_orig_mod.trunk.weight": torch.zeros(4, 4, dtype=torch.float32),
        "_orig_mod.engram.multipliers": torch.tensor([3, 5, 7], dtype=torch.long),
    }
    sft_sd = {
        "_orig_mod.transformer.wte.weight": torch.ones(10, 4, dtype=torch.bfloat16) * 2.0,
        "_orig_mod.trunk.weight": torch.ones(4, 4, dtype=torch.float32) * 2.0,
        "_orig_mod.engram.multipliers": torch.tensor([3, 5, 7], dtype=torch.long),
    }
    merged = merge_wise_ft_state_dicts(base_sd, sft_sd, alpha=0.5, exclude_token_ids=(1, 2))
    wte = merged["transformer.wte.weight"]
    assert wte.dtype == torch.bfloat16
    # Excluded special tokens stay at 100% SFT (2.0)
    assert torch.allclose(wte[1].float(), torch.full((4,), 2.0))
    assert torch.allclose(wte[2].float(), torch.full((4,), 2.0))
    # Normal tokens interpolate at alpha=0.5 -> 1.0
    assert torch.allclose(wte[0].float(), torch.full((4,), 1.0))
    assert torch.allclose(wte[5].float(), torch.full((4,), 1.0))
    assert torch.allclose(merged["trunk.weight"], torch.ones(4, 4))
    assert torch.equal(merged["engram.multipliers"], torch.tensor([3, 5, 7], dtype=torch.long))

    # Checkpoint round-trip
    bp = tmp_path / "base.pt"
    sp = tmp_path / "sft.pt"
    op = tmp_path / "merged.pt"
    torch.save({"model": base_sd, "step": 10}, bp)
    torch.save({"model": sft_sd, "step": 20}, sp)
    merge_wise_ft_checkpoints(str(bp), str(sp), str(op), alpha=0.7)
    out = torch.load(op, map_location="cpu", weights_only=False)
    assert out["wise_ft_alpha"] == 0.7
    assert torch.allclose(out["model"]["transformer.wte.weight"][1].float(), torch.full((4,), 2.0))
    assert torch.allclose(out["model"]["trunk.weight"], torch.full((4, 4), 1.4), atol=1e-5)


def test_per_sample_logit_grad_norms_match_autograd():
    """Analytical per-sample ||d(sum CE)/d(logits)||_2 matches exact PyTorch autograd."""
    torch.manual_seed(0)
    logits = torch.randn(3, 6, 17, requires_grad=True)
    targets = torch.tensor(
        [
            [1, 2, -1, 5, -1, -1],
            [-1, -1, -1, -1, -1, -1],
            [0, 16, 4, 3, 2, 1],
        ],
        dtype=torch.long,
    )
    got_norms, got_losses, got_counts = compute_per_sample_logit_grad_norms(logits, targets)
    assert got_counts == [3, 0, 6]
    assert got_norms[1] == 0.0 and got_losses[1] == 0.0

    # Autograd reference for sum-reduced CE over all valid tokens
    loss_sum = F.cross_entropy(logits.view(-1, 17), targets.view(-1), ignore_index=-1, reduction="sum")
    loss_sum.backward()
    for b in (0, 2):
        ref_norm = float(logits.grad[b].pow(2).sum().sqrt().item())
        assert abs(got_norms[b] - ref_norm) < 1e-5, f"Sample {b}: {got_norms[b]} vs {ref_norm}"
