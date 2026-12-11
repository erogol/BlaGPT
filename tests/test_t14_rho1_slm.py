"""Unit tests for T14 Rho-1 Selective Language Modeling (SLM):
(a) SLMShardDataLoader shard/ref_loss alignment, DDP partitioning, shard-boundary crossing, and resume determinism.
(b) Top-60% excess-loss masking math, detached metrics, and exact zero gradient on dropped tokens.
(c) Zero Tensor.item() calls inside GPT.forward and torch.compile (0 graph breaks).
(d) Validation (model.eval()) stays strictly pure unmasked NTP cross-entropy.
(e) Trainer.init_from_checkpoint + train_step SLM integration and WSD cooldown schedule.
"""

from contextlib import nullcontext
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

from bla_gpt import GPT, GPTConfig
from data_loaders import SLMShardDataLoader
from train_flex import (
    Hyperparameters,
    Trainer,
    compute_wsd_lr_multiplier,
)


def _make_tiny_gpt(**overrides) -> GPT:
    cfg = GPTConfig(
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=32,
        vocab_size=64,
        block_size=16,
        use_engram=False,
        lattice_enabled=False,
        **overrides,
    )
    return GPT(cfg)


def _write_synthetic_slm_shards(
    tmp_dir: str, num_shards: int = 2, blocks_per_shard: int = 5, block_size: int = 16
):
    rng = np.random.default_rng(12345)
    all_tok = []
    all_ref = []
    for s in range(num_shards):
        tok = rng.integers(0, 64, size=(blocks_per_shard, block_size), dtype=np.uint16)
        ref = rng.uniform(0.1, 5.0, size=(blocks_per_shard, block_size)).astype(np.float16)
        ref[:, -1] = 0.0  # T12 contract: no next-token target at block_size - 1
        tok.tofile(os.path.join(tmp_dir, f"shard_{s:04d}_tokens.bin"))
        ref.tofile(os.path.join(tmp_dir, f"shard_{s:04d}_ref_loss.bin"))
        all_tok.append(tok)
        all_ref.append(ref)
    with open(os.path.join(tmp_dir, "manifest.json"), "w") as f:
        json.dump({"block_size": block_size, "num_shards": num_shards}, f)
    return np.concatenate(all_tok, axis=0), np.concatenate(all_ref, axis=0)


class TestSLMShardDataLoader:
    def test_full_block_alignment_and_boundary_crossing(self, tmp_path):
        all_tok, all_ref = _write_synthetic_slm_shards(
            str(tmp_path), num_shards=2, blocks_per_shard=3, block_size=16
        )
        loader = SLMShardDataLoader(
            str(tmp_path),
            batch_size=2,
            seq_length=16,
            process_rank=0,
            num_processes=1,
            device="cpu",
        )
        assert loader.total_blocks == 6
        assert loader.ntok_total == 6 * 16

        # Batch 0: blocks 0, 1 (shard 0)
        x0, y0, r0 = loader.next_batch()
        assert x0.shape == (2, 16)
        assert y0.shape == (2, 16)
        assert r0.shape == (2, 16)
        assert x0.dtype == torch.long
        assert y0.dtype == torch.long
        assert r0.dtype == torch.float16
        for i in range(2):
            assert torch.equal(x0[i], torch.from_numpy(all_tok[i].astype(np.int64)))
            assert torch.equal(y0[i, :-1], torch.from_numpy(all_tok[i, 1:].astype(np.int64)))
            assert int(y0[i, -1]) == -1
            assert torch.equal(r0[i], torch.from_numpy(all_ref[i]))

        # Batch 1: blocks 2 (shard 0) and 3 (shard 1) -> crosses shard boundary cleanly
        x1, y1, r1 = loader.next_batch()
        for i, blk_idx in enumerate((2, 3)):
            assert torch.equal(x1[i], torch.from_numpy(all_tok[blk_idx].astype(np.int64)))
            assert torch.equal(y1[i, :-1], torch.from_numpy(all_tok[blk_idx, 1:].astype(np.int64)))
            assert int(y1[i, -1]) == -1
            assert torch.equal(r1[i], torch.from_numpy(all_ref[blk_idx]))

    def test_sub_block_alignment(self, tmp_path):
        all_tok, all_ref = _write_synthetic_slm_shards(
            str(tmp_path), num_shards=1, blocks_per_shard=2, block_size=16
        )
        loader = SLMShardDataLoader(
            str(tmp_path),
            batch_size=2,
            seq_length=8,
            process_rank=0,
            num_processes=1,
            device="cpu",
        )
        x, y, r = loader.next_batch()
        # First sub-block [0:8]: all 8 targets are valid (tok[1:9])
        assert torch.equal(x[0], torch.from_numpy(all_tok[0, 0:8].astype(np.int64)))
        assert torch.equal(y[0], torch.from_numpy(all_tok[0, 1:9].astype(np.int64)))
        assert torch.equal(r[0], torch.from_numpy(all_ref[0, 0:8]))
        # Second sub-block [8:16]: last target is -1
        assert torch.equal(x[1], torch.from_numpy(all_tok[0, 8:16].astype(np.int64)))
        assert torch.equal(y[1, :-1], torch.from_numpy(all_tok[0, 9:16].astype(np.int64)))
        assert int(y[1, -1]) == -1
        assert torch.equal(r[1], torch.from_numpy(all_ref[0, 8:16]))

    def test_ddp_disjoint_and_resume_determinism(self, tmp_path):
        _write_synthetic_slm_shards(
            str(tmp_path), num_shards=2, blocks_per_shard=6, block_size=16
        )
        r0 = SLMShardDataLoader(str(tmp_path), 2, 16, process_rank=0, num_processes=2, device="cpu")
        r1 = SLMShardDataLoader(str(tmp_path), 2, 16, process_rank=1, num_processes=2, device="cpu")

        x0_a, y0_a, ref0_a = r0.next_batch()
        x1_a, _, _ = r1.next_batch()
        assert not torch.equal(x0_a, x1_a)

        # Save state after 1 step, advance both, then restore into fresh loader
        saved_r0 = r0.state_dict()
        x0_expected, y0_expected, ref0_expected = r0.next_batch()

        r0_resumed = SLMShardDataLoader(
            str(tmp_path), 2, 16, process_rank=0, num_processes=2, device="cpu"
        )
        r0_resumed.load_state_dict(saved_r0)
        x0_got, y0_got, ref0_got = r0_resumed.next_batch()

        assert torch.equal(x0_got, x0_expected)
        assert torch.equal(y0_got, y0_expected)
        assert torch.equal(ref0_got, ref0_expected)


class TestRho1SLMMasking:
    def test_top_60_excess_loss_math_and_dropped_token_zero_grad(self):
        torch.manual_seed(7)
        model = _make_tiny_gpt(slm_keep_ratio=0.60, z_loss_weight=0.0)
        model.train()

        # Construct 2 sequences of length 11 with last position ignored (-1) -> 20 valid tokens,
        # so top 60% = exact 12 kept tokens and 8 dropped tokens.
        idx = torch.randint(0, 64, (2, 11))
        targets = torch.randint(0, 64, (2, 11))
        targets[:, -1] = -1
        ref_loss = torch.linspace(0.0, 4.0, steps=22).view(2, 11).half()
        ref_loss[:, -1] = 0.0

        logits, loss_dict = model(idx, targets, ref_loss=ref_loss)
        assert isinstance(loss_dict, dict)
        assert "ntp_loss" in loss_dict
        assert "slm_keep_frac" in loss_dict
        assert "slm_excess_mean" in loss_dict
        assert "total" in loss_dict

        # Verify exact match against manual reference calculation
        with torch.no_grad():
            per_tok = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                reduction="none",
            )
            valid = targets.view(-1).ne(-1)
            excess = per_tok - ref_loss.reshape(-1).float()
            valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            k = int(valid.sum().item() * 0.60)
            assert k == 12
            top_rel = torch.topk(excess[valid_idx], k=k, largest=True).indices
            kept_idx = valid_idx[top_rel]
            expected_ntp = per_tok[kept_idx].mean()
            expected_excess = excess[kept_idx].mean()

        assert torch.allclose(loss_dict["ntp_loss"], expected_ntp, atol=1e-5)
        assert torch.allclose(loss_dict["total"].detach(), expected_ntp, atol=1e-5)
        assert abs(loss_dict["slm_keep_frac"].item() - 0.60) < 1e-6
        assert torch.allclose(loss_dict["slm_excess_mean"], expected_excess, atol=1e-5)

        # Verify exact zero gradient on dropped tokens & ignored tokens w.r.t. logits
        logits.retain_grad()
        loss_dict["total"].backward()
        grad_norms = logits.grad.view(-1, logits.size(-1)).abs().sum(dim=-1)
        kept_mask = torch.zeros_like(valid)
        kept_mask[kept_idx] = True
        assert torch.all(grad_norms[~kept_mask] == 0.0)
        assert torch.all(grad_norms[kept_mask] > 0.0)

    def test_zero_item_calls_and_torch_compile_no_graph_breaks(self, monkeypatch):
        torch.manual_seed(0)
        model = _make_tiny_gpt(slm_keep_ratio=0.60, z_loss_weight=1e-4)
        model.train()
        idx = torch.randint(0, 64, (2, 16))
        targets = torch.randint(0, 64, (2, 16))
        targets[:, -1] = -1
        ref_loss = torch.rand(2, 16, dtype=torch.float16) * 3.0
        ref_loss[:, -1] = 0.0

        def _forbid_item(self):
            raise AssertionError("Tensor.item() must not be called inside GPT.forward")

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        _, loss_dict = model(idx, targets, ref_loss=ref_loss)
        for key in ("ntp_loss", "slm_keep_frac", "slm_excess_mean", "z_loss", "logit_norm", "total"):
            assert key in loss_dict
            assert torch.is_tensor(loss_dict[key])
            assert loss_dict[key].ndim == 0

        # Restore item before torch._dynamo.explain
        monkeypatch.undo()
        explanation = torch._dynamo.explain(model)(idx, targets, ref_loss=ref_loss)
        assert explanation.graph_break_count == 0, (
            f"Expected 0 graph breaks, got {explanation.graph_break_count}: "
            f"{explanation.break_reasons}"
        )

    def test_validation_stays_pure_unmasked_ntp(self):
        torch.manual_seed(3)
        model_slm = _make_tiny_gpt(slm_keep_ratio=0.60, z_loss_weight=1e-4)
        model_plain = _make_tiny_gpt(slm_keep_ratio=1.0, z_loss_weight=0.0)
        model_plain.load_state_dict(model_slm.state_dict())

        idx = torch.randint(0, 64, (2, 16))
        targets = torch.randint(0, 64, (2, 16))
        targets[:, -1] = -1
        ref_loss = torch.rand(2, 16, dtype=torch.float16) * 5.0

        model_slm.eval()
        model_plain.eval()
        with torch.no_grad():
            _, loss_eval_no_ref = model_slm(idx, targets)
            _, loss_eval_with_ref = model_slm(idx, targets, ref_loss=ref_loss)
            _, loss_plain = model_plain(idx, targets)

        assert torch.is_tensor(loss_eval_no_ref) and loss_eval_no_ref.ndim == 0
        assert torch.is_tensor(loss_eval_with_ref) and loss_eval_with_ref.ndim == 0
        assert torch.allclose(loss_eval_no_ref, loss_plain, atol=1e-6)
        assert torch.allclose(loss_eval_with_ref, loss_plain, atol=1e-6)


class TestBranchBInitAndTrainStep:
    def test_init_from_checkpoint_and_train_step_slm_metrics(self, tmp_path):
        torch.manual_seed(11)
        src_model = _make_tiny_gpt(slm_keep_ratio=1.0, z_loss_weight=1e-4)
        src_opt = torch.optim.AdamW(src_model.parameters(), lr=0.005, weight_decay=0.02)
        # Run 1 step so optimizer has populated state buffers
        x0 = torch.randint(0, 64, (2, 16))
        y0 = torch.randint(0, 64, (2, 16))
        _, out0 = src_model(x0, y0)
        out0["total"].backward()
        src_opt.step()
        src_opt.zero_grad()

        ckpt_path = str(tmp_path / "state_step038000.pt")
        torch.save(
            {
                "step": 38000,
                "model": src_model.state_dict(),
                "optimizer": src_opt.state_dict(),
                "best_val_loss": 2.19,
            },
            ckpt_path,
        )

        # Build branched trainer with slm_keep_ratio=0.60 and fresh cooldown schedule
        model = _make_tiny_gpt(slm_keep_ratio=0.60, z_loss_weight=1e-4)
        model.no_sync = lambda: nullcontext()
        opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.008)

        trainer = Trainer.__new__(Trainer)
        trainer.model = model
        trainer.raw_model = model
        trainer.optimizer = opt
        trainer.ctx = nullcontext()
        trainer.is_master = True
        trainer.world_size = 1
        trainer.train_accumulation_steps = 2
        trainer.target_tokens_per_step = 64
        trainer.context_schedule = []
        trainer._active_seq_length = 16
        trainer.model_config = SimpleNamespace(seq_curriculum_steps=0, seq_curriculum_len=16)
        trainer.args = Hyperparameters(
            num_iterations=9537,
            warmup_iters=0,
            warmdown_iters=9537,
            final_lr_frac=0.0,
            sequence_length=16,
            grad_clip=1.0,
            slm_keep_ratio=0.60,
        )
        trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(
            trainer.optimizer, trainer.get_lr_schedule()
        )
        trainer.init_from_checkpoint(ckpt_path, load_optimizer=True)

        # Weights match source; LR and WD match new cooldown config; best_val_loss reset
        for p_src, p_dst in zip(src_model.parameters(), model.parameters()):
            assert torch.equal(p_src, p_dst)
        assert abs(trainer.optimizer.param_groups[0]["lr"] - 0.01) < 1e-9
        assert abs(trainer.optimizer.param_groups[0]["weight_decay"] - 0.008) < 1e-9
        assert trainer.best_val_loss == float("inf")

        # Verify WSD cooldown schedule: 1.0 at step 0 -> 0.5 at mid -> 0.0 at 9537
        assert compute_wsd_lr_multiplier(0, 9537, 0, 9537, 0.0) == 1.0
        assert abs(compute_wsd_lr_multiplier(4768, 9537, 0, 9537, 0.0) - 0.5000524) < 1e-4
        assert compute_wsd_lr_multiplier(9537, 9537, 0, 9537, 0.0) == 0.0

        # Run train_step with synthetic SLMShardDataLoader
        _write_synthetic_slm_shards(str(tmp_path), num_shards=1, blocks_per_shard=8, block_size=16)
        trainer.train_loader = SLMShardDataLoader(
            str(tmp_path), batch_size=2, seq_length=16, process_rank=0, num_processes=1, device="cpu"
        )
        x, y, ref_loss = trainer._unpack_batch(trainer.train_loader.next_batch())
        loss, metrics = trainer.train_step(x, y, step=0, ref_loss=ref_loss)
        assert torch.isfinite(loss)
        assert isinstance(metrics, dict)
        assert "slm_keep_frac" in metrics
        assert "slm_excess_mean" in metrics
        assert abs(metrics["slm_keep_frac"] - 0.60) < 0.05
