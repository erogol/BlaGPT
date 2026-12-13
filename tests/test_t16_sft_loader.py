"""Unit tests for T16 SFT packed data loader, assistant-only mask, replay, and AdamW path."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

BLA_GPT_DIR = str(Path(__file__).resolve().parent.parent / "bla_gpt")
if BLA_GPT_DIR not in sys.path:
    sys.path.insert(0, BLA_GPT_DIR)

from data_loaders import (
    SFTPackedDataLoader,
    pack_sft_sequences,
    render_chatml_with_mask,
)
from optimizers import get_optimizer
from tokenizers_config import TokenizerConfig, TokenizerWrapper


@pytest.fixture(scope="module")
def cosmo2_tokenizer():
    return TokenizerWrapper(
        TokenizerConfig(backend="huggingface", name="HuggingFaceTB/cosmo2-tokenizer")
    )


def test_chatml_mask_alignment_three_samples(cosmo2_tokenizer):
    """Decode unmasked target tokens of 3 samples and verify they are EXACTLY assistant turns + <|im_end|>."""
    samples = [
        [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "4"},
        ],
        [
            {"role": "user", "content": "Name two primary colors."},
            {"role": "assistant", "content": "Red and blue."},
            {"role": "user", "content": "Add a third."},
            {"role": "assistant", "content": "Yellow."},
        ],
        [
            {"role": "system", "content": "Reply in JSON."},
            {"role": "user", "content": "Say hello."},
            {"role": "assistant", "content": '{"greeting": "hello"}'},
        ],
    ]

    for msgs in samples:
        toks, mask = render_chatml_with_mask(msgs, cosmo2_tokenizer)
        assert len(toks) == len(mask)

        # Simulate causal next-token prediction shift: x = toks[:-1], y = toks[1:] masked by mask[1:]
        y = [t if m == 1 else -1 for t, m in zip(toks[1:], mask[1:])]
        unmasked_ids = [t for t in y if t != -1]
        decoded = cosmo2_tokenizer.decode(unmasked_ids)

        expected = "".join(
            f"{m['content']}<|im_end|>" for m in msgs if m["role"] == "assistant"
        )
        assert decoded == expected, f"Mismatch: {decoded!r} != {expected!r}"
        # Confirm <|im_start|> (1) and <|endoftext|> (0) are never unmasked
        assert 1 not in unmasked_ids
        assert 0 not in unmasked_ids


def test_pack_sft_sequences_and_no_all_masked_blocks(cosmo2_tokenizer):
    """Packing separates samples with EOS (masked=0) and drops all-masked blocks."""
    msgs = [
        {"role": "user", "content": "Hello world " * 10},
        {"role": "assistant", "content": "Hi there!"},
    ]
    t, m = render_chatml_with_mask(msgs, cosmo2_tokenizer)
    # Also include a sample with only user text (all masked) to verify drop
    user_only_t, user_only_m = render_chatml_with_mask(
        [{"role": "user", "content": "x " * 80}], cosmo2_tokenizer
    )
    toks_arr, mask_arr = pack_sft_sequences(
        [(user_only_t, user_only_m), (t, m), (t, m), (t, m)],
        seq_len=32,
        eos_token_id=cosmo2_tokenizer.eos_token_id,
    )
    assert toks_arr.shape[1] == 33
    assert mask_arr.shape == toks_arr.shape
    assert toks_arr.shape[0] >= 1
    for i in range(toks_arr.shape[0]):
        assert mask_arr[i, 1:].sum() > 0


def test_sft_loader_replay_fraction_and_resume_determinism(tmp_path):
    """Verify exact replay fraction, full-token replay targets, and deterministic cursor resume."""
    seq_len = 16
    block_len = seq_len + 1
    n_sft = 40

    # SFT data: tokens in [100..199], only half of target positions unmasked
    sft_dir = tmp_path / "sft"
    sft_dir.mkdir()
    sft_toks = np.full((n_sft, block_len), 150, dtype=np.uint16)
    for i in range(n_sft):
        sft_toks[i] = np.arange(100 + i, 100 + i + block_len, dtype=np.uint16)
    sft_mask = np.zeros((n_sft, block_len), dtype=np.uint8)
    sft_mask[:, 8:] = 1  # mask first half, unmask second half
    sft_toks.tofile(sft_dir / "sft_tokens.bin")
    sft_mask.tofile(sft_dir / "sft_mask.bin")

    # Replay data: SLMShardDataLoader format, block_size=32 (2 seqs per block), tokens in [5000..5999]
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    (replay_dir / "manifest.json").write_text(json.dumps({"block_size": 32}))
    replay_blocks = np.arange(5000, 5000 + 20 * 32, dtype=np.uint16).reshape(20, 32)
    replay_blocks.tofile(replay_dir / "shard_0000_tokens.bin")

    loader = SFTPackedDataLoader(
        sft_data_dir=str(sft_dir),
        batch_size=2,
        seq_length=seq_len,
        process_rank=0,
        num_processes=2,
        replay_data_dir=str(replay_dir),
        replay_ratio=0.10,
        device="cpu",
    )
    loader_r1 = SFTPackedDataLoader(
        sft_data_dir=str(sft_dir),
        batch_size=2,
        seq_length=seq_len,
        process_rank=1,
        num_processes=2,
        replay_data_dir=str(replay_dir),
        replay_ratio=0.10,
        device="cpu",
    )

    n_replay = 0
    n_total = 0
    for step in range(25):  # 25 * 4 = 100 global sequences
        for ld in (loader, loader_r1):
            x, y = ld.next_batch()
            assert x.shape == (2, seq_len)
            assert y.shape == (2, seq_len)
            for b in range(2):
                n_total += 1
                if int(x[b, 0].item()) >= 5000:
                    n_replay += 1
                    # Replay has full-token loss (at most last token of 32-block is -1)
                    assert (y[b, :-1] != -1).all()
                else:
                    # SFT sequence has first 7 target positions masked to -1
                    assert (y[b, :7] == -1).all()
                    assert (y[b, 7:] != -1).all()

    assert n_total == 100
    assert n_replay == 10, f"Expected exact 10% replay (10/100), got {n_replay}/{n_total}"

    # Resume determinism test
    state = loader.state_dict()
    x_ref, y_ref = loader.next_batch()
    x_ref2, y_ref2 = loader.next_batch()

    loader_resumed = SFTPackedDataLoader(
        sft_data_dir=str(sft_dir),
        batch_size=2,
        seq_length=seq_len,
        process_rank=0,
        num_processes=2,
        replay_data_dir=str(replay_dir),
        replay_ratio=0.10,
        device="cpu",
    )
    loader_resumed.load_state_dict(state)
    x_got, y_got = loader_resumed.next_batch()
    x_got2, y_got2 = loader_resumed.next_batch()
    assert torch.equal(x_ref, x_got) and torch.equal(y_ref, y_got)
    assert torch.equal(x_ref2, x_got2) and torch.equal(y_ref2, y_got2)


def test_adamw_optimizer_filters_aurora_kwargs_and_splits_decay():
    """get_optimizer('AdamW', ...) ignores Aurora-only kwargs and splits decay/no-decay params."""
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 32, bias=True),
        torch.nn.LayerNorm(32),
        torch.nn.Linear(32, 16, bias=False),
    )
    aurora_leftover_args = {
        "weight_decay": 0.01,
        "mu": 0.95,
        "nesterov": True,
        "pp_iterations": 2,
        "pp_beta": 0.5,
        "betas": [0.9, 0.95],
    }
    opt = get_optimizer("AdamW", aurora_leftover_args, lr=3e-4, model=model)
    assert isinstance(opt, torch.optim.AdamW)
    assert len(opt.param_groups) == 2
    wds = sorted(g["weight_decay"] for g in opt.param_groups)
    assert wds == [0.0, 0.01]
    assert opt.param_groups[0]["betas"] == (0.9, 0.95)
    # Step works cleanly
    x = torch.randn(2, 16)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()
