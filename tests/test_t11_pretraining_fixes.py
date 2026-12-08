"""Unit tests for T11 PRETRAINING.md best-practice fixes:
- Rule 3.6 & 3.7: z_loss gated to self.training, zero .item() in BlaGPT.forward,
  RMS logit_norm + z_loss returned as detached tensors and logged once/step on master.
- Rule 2.2: step-scaled Aurora weight_decay=0.008 on Best1BConfig and JSON override propagation.
- Rule 2.5: 20% WSD cooldown (warmdown_iters=9537, context_schedule 38147:4096,
  pre-cooldown checkpoint step 38000 auto-protected).
"""

from contextlib import nullcontext
import json
import math
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

from best_model_config import Best1BConfig, BestConfig
from bla_gpt import GPT, GPTConfig
from optimizers import get_optimizer
from train_flex import (
    Hyperparameters,
    Trainer,
    _apply_json_overrides,
    select_checkpoints_to_delete,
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


class TestZLossAndLogitNorm:
    def test_z_loss_gated_to_training_only(self):
        torch.manual_seed(0)
        model_z = _make_tiny_gpt(z_loss_weight=1e-4)
        model_plain = _make_tiny_gpt(z_loss_weight=0.0)
        model_plain.load_state_dict(model_z.state_dict())

        idx = torch.randint(0, 64, (2, 8))
        targets = torch.randint(0, 64, (2, 8))

        # Eval mode: z_loss must NOT run, loss is plain scalar NTP cross-entropy
        model_z.eval()
        model_plain.eval()
        with torch.no_grad():
            _, loss_z_eval = model_z(idx, targets)
            _, loss_plain_eval = model_plain(idx, targets)

        assert torch.is_tensor(loss_z_eval)
        assert loss_z_eval.ndim == 0
        assert torch.allclose(loss_z_eval, loss_plain_eval, atol=1e-6)

        # Train mode: z_loss IS active and returned in loss_dict
        model_z.train()
        _, loss_z_train = model_z(idx, targets)
        assert isinstance(loss_z_train, dict)
        assert "z_loss" in loss_z_train
        assert "logit_norm" in loss_z_train
        assert "ntp_loss" in loss_z_train
        assert "total" in loss_z_train
        assert loss_z_train["total"].item() > loss_z_train["ntp_loss"].item()

    def test_forward_with_z_loss_never_calls_tensor_item(self, monkeypatch):
        model = _make_tiny_gpt(z_loss_weight=1e-4)
        model.train()
        idx = torch.randint(0, 64, (2, 8))
        targets = torch.randint(0, 64, (2, 8))

        def _forbid_item(self):
            raise AssertionError("Tensor.item() must not be called inside BlaGPT.forward")

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        logits, loss_dict = model(idx, targets)

        assert isinstance(loss_dict, dict)
        for key in ("ntp_loss", "z_loss", "logit_norm", "total"):
            assert key in loss_dict
            assert torch.is_tensor(loss_dict[key])
            assert loss_dict[key].ndim == 0
        assert not loss_dict["ntp_loss"].requires_grad
        assert not loss_dict["z_loss"].requires_grad
        assert not loss_dict["logit_norm"].requires_grad
        assert loss_dict["total"].requires_grad

        expected_rms = logits.detach().float().pow(2).mean().sqrt()
        assert torch.allclose(loss_dict["logit_norm"], expected_rms, atol=1e-6)

    def test_train_step_logs_logit_norm_and_z_loss_cleanly(self, capsys):
        torch.manual_seed(42)
        model = _make_tiny_gpt(z_loss_weight=1e-4)
        model.no_sync = lambda: nullcontext()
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
        trainer.train_accumulation_steps = 2
        trainer.target_tokens_per_step = 32
        trainer.context_schedule = []
        trainer._active_seq_length = 8
        trainer.model_config = SimpleNamespace(seq_curriculum_steps=0, seq_curriculum_len=8)
        trainer.args = Hyperparameters(num_iterations=10, sequence_length=8, grad_clip=1.0)
        trainer.train_loader = SimpleNamespace(
            next_batch=lambda: (
                torch.randint(0, 64, (2, 8)),
                torch.randint(0, 64, (2, 8)),
            )
        )

        x, y = trainer.train_loader.next_batch()
        loss, metrics = trainer.train_step(x, y, step=1)
        assert isinstance(trainer._last_logit_norm, float)
        assert trainer._last_logit_norm > 0.0
        assert isinstance(trainer._last_z_loss, float)
        assert trainer._last_z_loss >= 0.0
        assert isinstance(metrics, dict)
        assert "ntp_loss" in metrics
        assert isinstance(metrics["ntp_loss"], float)
        assert "logit_norm" not in metrics
        assert "z_loss" not in metrics

        trainer._log_training_progress(
            step=1,
            train_loss=loss,
            training_time_ms=10.0,
            t0=0.0,
            timed_steps=1,
            metrics=metrics,
        )
        out = capsys.readouterr().out
        assert "logit_norm:" in out
        assert "z_loss:" in out
        assert "tensor(" not in out


class TestBest1BPretrainingRules:
    def test_best_1b_defaults_and_best_config_preserved(self):
        cfg_1b = Best1BConfig()
        cfg_404m = BestConfig()

        # Rule 3.7: z_loss_weight=1e-4 on Best1BConfig, 0.0 preserved on BestConfig
        assert cfg_1b.z_loss_weight == 1e-4
        assert cfg_404m.z_loss_weight == 0.0

        # Rule 2.2: step-scaled Aurora weight_decay=0.008 on Best1BConfig, 0.025 preserved on BestConfig
        assert math.isclose(cfg_1b.optimizer_args["weight_decay"], 0.008, rel_tol=1e-9)
        assert math.isclose(cfg_404m.optimizer_args["weight_decay"], 0.025, rel_tol=1e-9)

        # Rule 2.5: 20% WSD cooldown (9537 of 47684 steps, 4096 context starts at 38147)
        assert cfg_1b.num_iterations == 47684
        assert cfg_1b.warmdown_iters == 9537
        assert cfg_1b.context_schedule == "0:512,2000:2048,38147:4096"

    def test_pre_cooldown_step_38000_auto_protected(self):
        steps = [34000, 36000, 38000, 40000, 42000, 44000, 46000, 47684]
        paths = [f"/logs/state_step{s:06d}.pt" for s in steps]
        to_delete = select_checkpoints_to_delete(
            paths,
            keep_last_n=3,
            save_milestone_every=10000,
            num_iterations=47684,
            warmdown_iters=9537,
            save_every=2000,
        )
        deleted_steps = [int(os.path.basename(p)[10:16]) for p in to_delete]
        remaining_steps = [s for s in steps if s not in deleted_steps]
        # Pre-cooldown step 38000, 10k milestone 40000, and last 3 (44000, 46000, 47684) kept
        assert remaining_steps == [38000, 40000, 44000, 46000, 47684]

    def test_json_weight_decay_override_propagates_to_aurora_optimizer_args(self, tmp_path):
        cfg_file = tmp_path / "run_50b.json"
        cfg_file.write_text(json.dumps({"weight_decay": 0.008, "learning_rate": 0.01}))

        args = Hyperparameters()
        args.optimizer_name = "Aurora"
        args.optimizer_args = {
            "weight_decay": 0.025,
            "mu": 0.95,
            "nesterov": True,
            "pp_iterations": 2,
            "pp_beta": 0.5,
        }
        _apply_json_overrides(args, str(cfg_file))
        assert math.isclose(args.weight_decay, 0.008, rel_tol=1e-9)
        assert math.isclose(args.optimizer_args["weight_decay"], 0.008, rel_tol=1e-9)

        model = _make_tiny_gpt()
        opt = get_optimizer("Aurora", args.optimizer_args, args.learning_rate, model)
        aurora_groups = [g for g in opt.param_groups if "weight_decay" in g]
        assert aurora_groups
        assert math.isclose(aurora_groups[0]["weight_decay"], 0.008, rel_tol=1e-9)
