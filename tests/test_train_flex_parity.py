"""Unit tests for T2: BestConfig parity in train_flex.py and Best1BConfig registration."""

import json
import math
import os
import sys
from contextlib import nullcontext
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

import pytest
import torch

from best_model_config import Best1BConfig, BestConfig
from bla_gpt import GPT
from optimizers import describe_update_paths, get_optimizer
from train_flex import (
    Hyperparameters,
    Trainer,
    _apply_json_overrides,
    compute_step_batch_config,
    compute_wsd_lr_multiplier,
    parse_context_schedule,
    resolve_context_length,
)
from utils import get_model


class TestBest1BConfig:
    """Verify Best1BConfig registration, locked hyperparameters, and exact parameter counts."""

    def test_best_1b_registered(self):
        cfg, cls = get_model("best_1b")
        assert isinstance(cfg, Best1BConfig)
        assert cls is GPT
        assert cfg.n_layer == 18
        assert cfg.n_embd == 2048
        assert cfg.n_head == 16
        assert cfg.n_kv_head == 16
        assert cfg.mlp_expand == 4
        assert cfg.vocab_size == 49152
        assert cfg.block_size == 4096
        assert cfg.rope_theta == 1_000_000
        assert cfg.tokenizer_backend == "huggingface"
        assert cfg.tokenizer_name == "HuggingFaceTB/cosmo2-tokenizer"
        assert cfg.context_schedule == "0:512,2000:2048,38147:4096"
        assert cfg.optimizer_name == "Aurora"
        assert cfg.use_depth_mup is True
        assert cfg.use_attn_res is True
        assert cfg.attn_res_split_qkv is True
        assert cfg.use_engram is True
        assert cfg.engram_vocab_mult == 5
        assert cfg.engram_share_embedding is True
        assert cfg.lattice_enabled is True
        assert cfg.lattice_adamw is True

    def test_best_1b_meta_instantiation_and_exact_param_counts(self):
        cfg, cls = get_model("best_1b")
        with torch.device("meta"):
            model = cls(cfg)

        total = sum(p.numel() for p in model.parameters())
        engram_all = sum(p.numel() for n, p in model.named_parameters() if "engram" in n)
        lattice_all = sum(p.numel() for n, p in model.named_parameters() if "lattice" in n)
        embed_tied = sum(p.numel() for n, p in model.named_parameters() if "wte" in n or "lm_head" in n)
        active = total - engram_all

        # Shared Engram table is 49152 * 5 * 2048 = 503,316,480 plus tiny per-layer gates
        assert engram_all >= 49152 * 5 * 2048
        assert engram_all < 504_000_000
        # Active params (~1.16B including 100.66M tied embedding and 75.41M lattice)
        assert active == 1_160_379_468
        assert engram_all == 503_320_577
        assert total == 1_663_700_045
        assert lattice_all == 75_407_360
        assert embed_tied == 49152 * 2048
        # Verify architecture modules are wired
        assert len(model.transformer.h) == 18
        assert model.lattice is not None
        assert getattr(model, "shared_engram_embedding", None) is not None or any(
            "engram" in n for n, _ in model.named_parameters()
        )


class TestOptimizerParity:
    """Verify Aurora + Lattice AdamW + Depth-uP optimizer routing matches train.py."""

    def test_aurora_lattice_adamw_and_depth_mup_groups(self):
        cfg = BestConfig(
            n_layer=4,
            n_embd=64,
            n_head=4,
            n_kv_head=4,
            mlp_expand=2,
            vocab_size=128,
            block_size=32,
            engram_layers=[1, 2],
            engram_vocab_mult=2,
            lattice_layers=[1, 2],
            lattice_dr=16,
            lattice_scan_impl="hs",
            lattice_film_impl="fp32",
            attn_res_split_qkv_triton=False,
        )
        model = GPT(cfg)
        opt = get_optimizer(cfg.optimizer_name, cfg.optimizer_args, cfg.learning_rate, model)

        # Verify Lattice AdamW groups exist and have lattice_lr / lattice_wd
        lattice_groups = [g for g in opt.param_groups if g.get("lattice")]
        assert len(lattice_groups) == 2
        assert all(g["lr"] == cfg.lattice_lr for g in lattice_groups)
        assert sorted(g["adamw_wd"] for g in lattice_groups) == [0.0, cfg.lattice_wd]

        # All Lattice parameters must be marked use_aurora=False
        for g in lattice_groups:
            for p in g["params"]:
                assert opt.state[p]["use_aurora"] is False

        # One forward/backward/step on CPU + describe_update_paths probe
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        y = torch.randint(0, cfg.vocab_size, (2, 16))
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        lines = describe_update_paths(model, opt)
        assert len(lines) >= 1
        assert any("wte" in line for line in lines)


class TestWSDAndContextSchedule:
    """Verify WSD LR schedule and 512 -> 2048 -> 4096 context schedule math."""

    def test_wsd_schedule_matches_train_py(self):
        total = 47684
        warmup = 1000
        warmdown = 7153
        # Warmup
        assert math.isclose(compute_wsd_lr_multiplier(0, total, warmup, warmdown), 1 / 1000)
        assert math.isclose(compute_wsd_lr_multiplier(999, total, warmup, warmdown), 1.0)
        # Stable plateau
        assert compute_wsd_lr_multiplier(1000, total, warmup, warmdown) == 1.0
        assert compute_wsd_lr_multiplier(40530, total, warmup, warmdown) == 1.0
        # Cooldown with floor
        mid = total - warmdown // 2
        val = compute_wsd_lr_multiplier(mid, total, warmup, warmdown, final_lr_frac=0.1)
        expected = 0.1 + 0.9 * ((total - mid) / warmdown)
        assert math.isclose(val, expected)
        assert math.isclose(compute_wsd_lr_multiplier(total, total, warmup, warmdown, final_lr_frac=0.1), 0.1)
        # Zero warmup/warmdown edge cases do not divide by zero
        assert compute_wsd_lr_multiplier(0, 100, 0, 0) == 1.0
        assert compute_wsd_lr_multiplier(100, 100, 0, 0) == 1.0

    def test_three_stage_context_schedule_and_constant_tokens_per_step(self):
        stages = parse_context_schedule("0:512,2000:2048,40531:4096")
        assert stages == [(0, 512), (2000, 2048), (40531, 4096)]

        assert resolve_context_length(0, 2048, stages) == (512, False)
        assert resolve_context_length(1999, 2048, stages) == (512, False)
        assert resolve_context_length(2000, 2048, stages) == (2048, False)
        assert resolve_context_length(40530, 2048, stages) == (2048, False)
        assert resolve_context_length(40531, 2048, stages) == (4096, False)
        assert resolve_context_length(47684, 2048, stages) == (4096, False)

        # 1M tokens/step on 8 GPUs stays exact across all 3 stages
        target_tokens = 1_048_576
        for seq_len in (512, 2048, 4096):
            dev_bs, accum = compute_step_batch_config(
                target_tokens_per_step=target_tokens,
                active_seq_len=seq_len,
                max_device_batch_size=8,
                world_size=8,
                max_device_tokens=8 * 2048,
            )
            assert dev_bs * accum * 8 * seq_len == target_tokens
            assert dev_bs <= 8
            assert dev_bs * seq_len <= 8 * 2048
        # Specifically at 4096 with max_device_tokens=16384, dev_bs scales down to 4 (accum=8)
        assert compute_step_batch_config(target_tokens, 4096, 8, 8, max_device_tokens=16384) == (4, 8)

    def test_legacy_seq_curriculum_fallback(self):
        assert resolve_context_length(0, 1024, [], seq_curriculum_steps=1200, seq_curriculum_len=384) == (384, True)
        assert resolve_context_length(1199, 1024, [], seq_curriculum_steps=1200, seq_curriculum_len=384) == (384, True)
        assert resolve_context_length(1200, 1024, [], seq_curriculum_steps=1200, seq_curriculum_len=384) == (1024, False)

    def test_json_overrides_parity(self, tmp_path):
        cfg_file = tmp_path / "override.json"
        cfg_file.write_text(json.dumps({"learning_rate": 0.015, "final_lr_frac": 0.1, "unknown_key": 123}))
        args = Hyperparameters()
        _apply_json_overrides(args, str(cfg_file))
        assert args.learning_rate == 0.015
        assert args.final_lr_frac == 0.1


class TestTrainStepParity:
    """Verify train_step advances batches (no stale micro-batch 0) and applies prefix slicing."""

    def test_train_step_advances_batch_and_slices_prefix(self):
        trainer = Trainer.__new__(Trainer)
        trainer.args = Hyperparameters(sequence_length=32, device_batch_size=2, batch_size=4)
        trainer.model_config = MagicMock(seq_curriculum_steps=5, seq_curriculum_len=16)
        trainer.world_size = 1
        trainer.is_master = True
        trainer.train_accumulation_steps = 2
        trainer.target_tokens_per_step = 4 * 32
        trainer.context_schedule = []
        trainer._active_seq_length = 32
        trainer.ctx = nullcontext()

        seen_shapes = []
        seen_first_tokens = []

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1))

            def no_sync(self):
                return nullcontext()

            def forward(self, x, y):
                seen_shapes.append(tuple(x.shape))
                seen_first_tokens.append(int(x[0, 0].item()))
                logits = torch.zeros(x.size(0), x.size(1), 8) + self.w
                loss = (logits.sum() * 0.0) + (self.w ** 2).sum()
                return logits, loss

        model = DummyModel()
        trainer.model = model
        trainer.raw_model = model
        trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda it: 1.0)

        batch_counter = {"n": 0}

        class DummyLoader:
            def next_batch(self):
                batch_counter["n"] += 1
                val = batch_counter["n"]
                x = torch.full((2, 32), val, dtype=torch.long)
                y = torch.full((2, 32), val, dtype=torch.long)
                return x, y

        trainer.train_loader = DummyLoader()

        x, y = trainer.train_loader.next_batch()  # batch 1
        trainer.train_step(x, y, step=0)
        assert trainer._last_logit_norm is not None
        x, y = trainer._next_batch  # must be batch 3, NOT stale batch 1!
        assert int(x[0, 0].item()) == 3
        trainer.train_step(x, y, step=5)  # past seq_curriculum_steps -> full len 32
        assert trainer._last_logit_norm is None

        # Step 0 used prefix len 16 on batches 1 and 2; step 5 used full len 32 on batches 3 and 4
        assert seen_shapes == [(2, 16), (2, 16), (2, 32), (2, 32)]
        assert seen_first_tokens == [1, 2, 3, 4]


class TestLongContextAndHiSA128:
    """Regression tests for Rotary block_size=4096 and HiSA head_dim=128 support."""

    def test_rotary_and_rove_match_block_size_4096(self):
        from attentions import ExclusiveSelfAttention
        from best_model_config import Best1BConfig

        cfg = Best1BConfig(n_layer=2, n_embd=256, n_head=2, n_kv_head=2, block_size=4096, hisa=False)
        attn = ExclusiveSelfAttention(cfg)
        assert attn.rotary.cos.shape[0] == 4096
        assert attn.rotary.sin.shape[0] == 4096
        assert attn.rove_rotary.cos.shape[0] == 4096
        assert attn.rove_rotary.sin.shape[0] == 4096

    def test_hisa_triton_chunk_permutation_64_and_128(self):
        from kernels.hisa_triton import SUPPORTED_HEAD_DIMS, chunk_permutation

        assert 64 in SUPPORTED_HEAD_DIMS and 128 in SUPPORTED_HEAD_DIMS
        for d in (64, 128):
            perm = chunk_permutation(d)
            assert perm.shape == (d,)
            assert sorted(perm.tolist()) == list(range(d))
            # Each of the 4 chunks holds d//8 pairs: [c*cp .. c*cp+cp-1] and [P+c*cp .. P+c*cp+cp-1]
            c_size = d // 4
            cp = c_size // 2
            p = d // 2
            for c in range(4):
                chunk = perm[c * c_size : (c + 1) * c_size].tolist()
                expected = list(range(c * cp, (c + 1) * cp)) + list(range(p + c * cp, p + (c + 1) * cp))
                assert chunk == expected


class TestCompiledCheckpointLoad:
    """Regression test: load_checkpoint handles torch.compile _orig_mod wrappers and CPU RNG."""

    def test_load_checkpoint_unwraps_orig_mod_target(self, tmp_path):
        import random
        import numpy as np

        class FakeCompiled(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module):
                super().__init__()
                self._orig_mod = inner

        inner = torch.nn.Linear(4, 4)
        with torch.no_grad():
            inner.weight.fill_(2.5)
            inner.bias.fill_(0.25)

        ckpt_path = tmp_path / "compiled_ckpt.pt"
        # Save with _orig_mod. prefix (matching a torch.compile checkpoint)
        torch.save(
            {
                "step": 250,
                "model": {f"_orig_mod.{k}": v for k, v in inner.state_dict().items()},
                "optimizer": torch.optim.SGD(inner.parameters(), lr=0.1).state_dict(),
                "rng_state": {
                    "torch": torch.get_rng_state(),
                    "torch_cuda": [],
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
            },
            ckpt_path,
        )

        # Restore into a fresh compiled-wrapped target model
        fresh_inner = torch.nn.Linear(4, 4)
        with torch.no_grad():
            fresh_inner.weight.zero_()
            fresh_inner.bias.zero_()
        trainer = Trainer.__new__(Trainer)
        trainer.is_master = False
        trainer.device = "cpu"
        trainer.rank = 0
        trainer.raw_model = FakeCompiled(fresh_inner)
        trainer.optimizer = torch.optim.SGD(fresh_inner.parameters(), lr=0.1)
        trainer.scheduler = None
        trainer.train_loader = MagicMock()

        step = trainer.load_checkpoint(str(ckpt_path))
        assert step == 250
        assert torch.allclose(fresh_inner.weight, torch.full((4, 4), 2.5))
        assert torch.allclose(fresh_inner.bias, torch.full((4,), 0.25))
