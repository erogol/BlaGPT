"""Unit tests for T8 throughput optimizations (DDP no_sync, graph-break removal,
seq_len=512 microbatch scaling, and Aurora optimizer optimizations)."""

import os
import sys
from contextlib import contextmanager, nullcontext
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

import pytest
import torch
import torch.nn as nn

from best_model_config import BestConfig
from bla_gpt import GPT
from optimizers.aurora import Aurora, _assign_aurora_owners, aurora
from train_flex import Hyperparameters, Trainer, compute_step_batch_config


class TestBatchScalingAndDDPDefaults:
    def test_seq_len_512_scales_up_under_max_device_tokens(self):
        target_tokens = 1_048_576
        world_size = 8
        max_device_tokens = 8 * 2048  # 16,384 tokens per rank per microbatch

        dev_bs_512, accum_512 = compute_step_batch_config(
            target_tokens_per_step=target_tokens,
            active_seq_len=512,
            max_device_batch_size=None,
            world_size=world_size,
            max_device_tokens=max_device_tokens,
        )
        assert dev_bs_512 == 32
        assert accum_512 == 8
        assert dev_bs_512 * accum_512 * world_size * 512 == target_tokens

        dev_bs_2048, accum_2048 = compute_step_batch_config(
            target_tokens_per_step=target_tokens,
            active_seq_len=2048,
            max_device_batch_size=None,
            world_size=world_size,
            max_device_tokens=max_device_tokens,
        )
        assert dev_bs_2048 == 8
        assert accum_2048 == 8

        dev_bs_4096, accum_4096 = compute_step_batch_config(
            target_tokens_per_step=target_tokens,
            active_seq_len=4096,
            max_device_batch_size=None,
            world_size=world_size,
            max_device_tokens=max_device_tokens,
        )
        assert dev_bs_4096 == 4
        assert accum_4096 == 8

    def test_explicit_max_device_batch_size_still_caps(self):
        dev_bs, accum = compute_step_batch_config(
            target_tokens_per_step=1_048_576,
            active_seq_len=512,
            max_device_batch_size=8,
            world_size=8,
            max_device_tokens=16_384,
        )
        assert dev_bs == 8
        assert accum == 32

    def test_find_unused_parameters_defaults_false(self):
        hp = Hyperparameters()
        assert hp.find_unused_parameters is False
        hp_true = Hyperparameters(find_unused_parameters=True)
        assert hp_true.find_unused_parameters is True

    def test_train_step_wraps_forward_and_backward_in_no_sync(self):
        events: list[str] = []
        in_no_sync = {"active": False}
        captured_grad = {}

        class DummyDDP(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(4, 4))

            @contextmanager
            def no_sync(self):
                in_no_sync["active"] = True
                events.append("enter_no_sync")
                try:
                    yield
                finally:
                    events.append("exit_no_sync")
                    in_no_sync["active"] = False

            def forward(self, x, y):
                events.append(f"fwd:no_sync={in_no_sync['active']}")
                loss = (self.w * x.float().mean()).sum()
                return None, loss

        trainer = object.__new__(Trainer)
        trainer.model = DummyDDP()
        trainer.train_accumulation_steps = 3
        trainer.is_master = False
        trainer.ctx = nullcontext()
        trainer._apply_context_schedule_for_step = lambda step: (8, False, False)

        batch_x = torch.ones(2, 8, dtype=torch.long)
        batch_y = torch.ones(2, 8, dtype=torch.long)
        trainer.train_loader = MagicMock()
        trainer.train_loader.next_batch.return_value = (batch_x, batch_y)
        trainer.optimizer = MagicMock()
        trainer.optimizer.step.side_effect = lambda: captured_grad.update(
            {"w": trainer.model.w.grad.clone()}
        )
        trainer.scheduler = MagicMock()

        trainer.train_step(batch_x, batch_y, step=0)

        # Microbatches 1 and 2 must run forward inside no_sync; microbatch 3 outside.
        fwd_events = [e for e in events if e.startswith("fwd:")]
        assert fwd_events == [
            "fwd:no_sync=True",
            "fwd:no_sync=True",
            "fwd:no_sync=False",
        ]
        assert events.count("enter_no_sync") == 2
        assert events.count("exit_no_sync") == 2
        # Gradient divided by train_accumulation_steps (3) before optimizer.step()
        assert "w" in captured_grad
        assert torch.allclose(captured_grad["w"], torch.ones_like(trainer.model.w))


class TestGPTGraphBreakFixes:
    def _make_tiny_gpt(self, **overrides) -> GPT:
        cfg = BestConfig(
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

    def test_ntp_only_forward_does_not_call_tensor_item(self, monkeypatch):
        model = self._make_tiny_gpt(z_loss_weight=0.0, fsp_weight=0.0, top_loss_weight=0.0)
        model.train()
        idx = torch.randint(0, 64, (2, 8))
        targets = torch.randint(0, 64, (2, 8))

        def _forbid_item(self):
            raise AssertionError("Tensor.item() must not be called on NTP-only forward path")

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        logits, loss = model(idx, targets)
        assert torch.is_tensor(loss)
        assert loss.ndim == 0
        assert logits.shape == (2, 8, 64)

    def test_aux_loss_still_returns_loss_dict(self):
        model = self._make_tiny_gpt(z_loss_weight=1e-4, fsp_weight=0.0, top_loss_weight=0.0)
        model.train()
        idx = torch.randint(0, 64, (2, 8))
        targets = torch.randint(0, 64, (2, 8))
        _, loss = model(idx, targets)
        assert isinstance(loss, dict)
        assert "ntp_loss" in loss and "z_loss" in loss and "total" in loss
        assert torch.is_tensor(loss["total"])

    def test_v_res_holder_pre_initialized(self):
        model = self._make_tiny_gpt(use_value_residual=True)
        assert set(model._v_res_holder.keys()) == {"v1", "lam1", "lam2"}


class TestAuroraOptimizations:
    def test_assign_aurora_owners_balances_and_covers_all(self):
        shapes = [(2048, 2048)] * 16 + [(8192, 2048)] * 8 + [(512, 2048)] * 8
        params = [torch.empty(s) for s in shapes]
        owners = _assign_aurora_owners(params, world_size=8)
        assert len(owners) == len(params)
        assert set(owners) == set(range(8))

        loads = [0] * 8
        for p, r in zip(params, owners):
            m, n = p.size(0), p.numel() // p.size(0)
            loads[r] += m * n * min(m, n)
        # All 8 ranks must receive identical load on this symmetric parameter set
        assert max(loads) == min(loads)

    def test_skip_momentum_update_and_finite_acc_parity(self):
        torch.manual_seed(42)
        w1 = torch.randn(32, 16)
        w2 = w1.clone()
        g = torch.randn(32, 16)
        m1 = torch.zeros_like(w1)
        m2 = torch.zeros_like(w2)
        mu = 0.95

        aurora(w1, g.clone(), m1, eta=0.02, weight_decay=0.01, mu=mu, pp_iterations=2)

        finite_acc = []
        g2 = g.clone()
        torch._foreach_lerp_([m2], [g2], 1 - mu)
        aurora(
            w2,
            g2,
            m2,
            eta=0.02,
            weight_decay=0.01,
            mu=mu,
            pp_iterations=2,
            skip_momentum_update=True,
            finite_acc=finite_acc,
        )

        assert torch.equal(w1, w2)
        assert torch.equal(m1, m2)
        assert len(finite_acc) == 1
        assert finite_acc[0][0] == (32, 16)
        assert bool(finite_acc[0][1].item()) is True

    def test_deferred_finite_check_raises_on_nan_grad(self):
        w = nn.Parameter(torch.randn(16, 16))
        opt = Aurora(aurora_params=[w], adamw_params=[], lr=0.02)
        w.grad = torch.full_like(w, float("nan"))
        with pytest.raises(RuntimeError, match="non-finite update"):
            opt.step()
