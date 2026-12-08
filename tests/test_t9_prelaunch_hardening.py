"""Unit tests for T9 pre-launch hardening: milestone checkpoint retention,
grad_norm logging, and AdamW-targeted gradient clipping.
"""

from contextlib import nullcontext
from types import SimpleNamespace
import math
import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

from best_model_config import Best1BConfig
from optimizers.aurora import Aurora
from train_flex import (
    Hyperparameters,
    Trainer,
    clip_adamw_or_all_grads,
    compute_total_grad_norm,
    parse_milestone_steps,
    select_checkpoints_to_delete,
)


class TestMilestoneCheckpointRetention:
    def test_periodic_milestones_preserved_and_step_zero_not_milestone(self):
        steps = [0, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 22000, 24000]
        paths = [f"/logs/state_step{s:06d}.pt" for s in steps]
        to_delete = select_checkpoints_to_delete(
            paths,
            keep_last_n=3,
            save_milestone_every=10000,
        )
        deleted_steps = [int(os.path.basename(p)[10:16]) for p in to_delete]
        remaining_steps = [s for s in steps if s not in deleted_steps]
        # Last 3 (20000, 22000, 24000) + milestone 10000 kept; step 0 deleted
        assert remaining_steps == [10000, 20000, 22000, 24000]
        assert 0 in deleted_steps

    def test_explicit_milestone_steps_and_auto_pre_cooldown_preserved(self):
        steps = [36000, 38000, 40000, 42000, 44000, 46000, 47684]
        paths = [f"/logs/state_step{s:06d}.pt" for s in steps]
        # 50B WSD cooldown starts at 47684 - 7153 = 40531 -> pre-cooldown saved step is 40000
        to_delete = select_checkpoints_to_delete(
            paths,
            keep_last_n=2,
            save_milestone_every=0,
            milestone_steps="38000",
            num_iterations=47684,
            warmdown_iters=7153,
            save_every=2000,
        )
        deleted_steps = [int(os.path.basename(p)[10:16]) for p in to_delete]
        remaining_steps = [s for s in steps if s not in deleted_steps]
        assert remaining_steps == [38000, 40000, 46000, 47684]

    def test_auto_pre_cooldown_non_10k_multiple(self):
        steps = [38000, 40000, 42000, 44000, 46000, 47684]
        paths = [f"/logs/state_step{s:06d}.pt" for s in steps]
        # decay_start = 47684 - 5000 = 42684 -> pre-cooldown saved step is 42000
        to_delete = select_checkpoints_to_delete(
            paths,
            keep_last_n=2,
            save_milestone_every=10000,
            num_iterations=47684,
            warmdown_iters=5000,
            save_every=2000,
        )
        deleted_steps = [int(os.path.basename(p)[10:16]) for p in to_delete]
        remaining_steps = [s for s in steps if s not in deleted_steps]
        assert remaining_steps == [40000, 42000, 46000, 47684]

    def test_parse_milestone_steps(self):
        assert parse_milestone_steps(None) == set()
        assert parse_milestone_steps("") == set()
        assert parse_milestone_steps("10000, 40000") == {10000, 40000}
        assert parse_milestone_steps([5000, 40000]) == {5000, 40000}

    def test_trainer_save_checkpoint_preserves_milestones_on_disk(self, tmp_path):
        model = nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
        trainer = Trainer.__new__(Trainer)
        trainer.logdir = str(tmp_path)
        trainer.raw_model = model
        trainer.model_config = SimpleNamespace(to_dict=lambda: {})
        trainer.optimizer = opt
        trainer.scheduler = sched
        trainer.best_val_loss = float("inf")
        trainer.train_loader = SimpleNamespace()
        trainer.args = Hyperparameters(
            keep_last_n_checkpoints=2,
            save_milestone_every=10000,
            num_iterations=47684,
            warmdown_iters=7153,
            save_every=2000,
        )

        for step in [8000, 10000, 12000, 14000, 16000]:
            trainer.save_checkpoint(step)

        files = sorted(os.listdir(tmp_path))
        assert files == [
            "state_step010000.pt",
            "state_step014000.pt",
            "state_step016000.pt",
        ]


class TestGradNormAndClipping:
    def test_compute_total_grad_norm_matches_exact_l2(self):
        p1 = nn.Parameter(torch.zeros(3, 4))
        p2 = nn.Parameter(torch.zeros(5))
        p1.grad = torch.full((3, 4), 2.0)  # sum sq = 12 * 4 = 48
        p2.grad = torch.full((5,), 3.0)    # sum sq = 5 * 9 = 45
        norm = compute_total_grad_norm([p1, p2])
        assert torch.is_tensor(norm)
        assert not norm.requires_grad
        assert math.isclose(norm.item(), math.sqrt(93.0), rel_tol=1e-5)

    def test_compute_total_grad_norm_empty_returns_none(self):
        p = nn.Parameter(torch.zeros(4))
        assert compute_total_grad_norm([p]) is None

    def test_clip_adamw_only_under_aurora(self):
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.matrix = nn.Parameter(torch.randn(8, 8))
                self.gain = nn.Parameter(torch.ones(8))

        model = TinyModel()
        opt = Aurora(lr=0.03, aurora_params=[model.matrix], adamw_params=[model.gain])
        model.matrix.grad = torch.full_like(model.matrix, 10.0)
        model.gain.grad = torch.full_like(model.gain, 10.0)

        aurora_norm_before = model.matrix.grad.norm().item()
        clip_adamw_or_all_grads(model, opt, max_norm=1.0)
        aurora_norm_after = model.matrix.grad.norm().item()
        adamw_norm_after = model.gain.grad.norm().item()

        # Aurora 2D matrix param is untouched; AdamW param is clipped to <= 1.0
        assert math.isclose(aurora_norm_after, aurora_norm_before, rel_tol=1e-6)
        assert math.isclose(adamw_norm_after, 1.0, rel_tol=1e-5)

    def test_clip_all_grads_under_standard_adamw(self):
        model = nn.Linear(4, 4)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for p in model.parameters():
            p.grad = torch.full_like(p, 5.0)
        clip_adamw_or_all_grads(model, opt, max_norm=1.0)
        total_after = compute_total_grad_norm(model.parameters()).item()
        assert math.isclose(total_after, 1.0, rel_tol=1e-5)

    def test_train_step_records_and_logs_grad_norm(self, capsys):
        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(4, 4)

            def forward(self, x, y):
                logits = self.lin(x)
                loss = ((logits - y) ** 2).mean()
                return logits, loss

            def no_sync(self):
                return nullcontext()

        model = DummyModel()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)

        trainer = Trainer.__new__(Trainer)
        trainer.model = model
        trainer.raw_model = model
        trainer.optimizer = opt
        trainer.scheduler = sched
        trainer.ctx = nullcontext()
        trainer.is_master = True
        trainer.world_size = 1
        trainer.train_accumulation_steps = 1
        trainer.target_tokens_per_step = 16
        trainer.context_schedule = []
        trainer._active_seq_length = 4
        trainer.model_config = SimpleNamespace(seq_curriculum_steps=0, seq_curriculum_len=4)
        trainer.args = Hyperparameters(num_iterations=10, sequence_length=4, grad_clip=1.0)
        trainer.train_loader = SimpleNamespace(
            next_batch=lambda: (torch.randn(2, 4), torch.randn(2, 4))
        )

        x, y = torch.randn(2, 4), torch.randn(2, 4)
        loss, _ = trainer.train_step(x, y, step=1)
        assert trainer._last_grad_norm is not None
        assert trainer._last_grad_norm.item() > 0.0

        trainer._log_training_progress(
            step=1,
            train_loss=loss,
            training_time_ms=10.0,
            t0=0.0,
            timed_steps=1,
        )
        out = capsys.readouterr().out
        assert "grad_norm:" in out

    def test_best_1b_config_hardening_defaults(self):
        cfg = Best1BConfig()
        assert cfg.save_milestone_every == 10000
        assert cfg.grad_clip == 1.0
        hp = Hyperparameters()
        assert hp.save_milestone_every == 10000
        assert hp.grad_clip == 0.0
