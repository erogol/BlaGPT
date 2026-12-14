"""Unit tests for T22 Online Token-Level Logit Distillation and TokenShardDataLoader:
(a) Top-K + tail-mass KL math: identical logits -> KL == 0, non-identical -> KL > 0,
    matches manual (K+1)-category KL, finite in fp32, ignores targets == -1,
    gradient flows to student only and teacher weights remain completely untouched.
(b) kd_alpha == 0.0 matches pure CE (+ z_loss) exactly.
(c) Combined loss formula: (1 - alpha) * CE + alpha * T^2 * KL + z_loss_weight * z_loss,
    and validation (model.eval()) remains pure unmasked CE.
(d) Chunked HF-style teacher extraction (.model + .lm_head) matches full logits extraction.
(e) TokenShardDataLoader alignment, shard-boundary crossing, DDP disjointness, and resume determinism.
"""

import json
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

from bla_gpt import GPT, GPTConfig
from data_loaders import TokenShardDataLoader
from losses import compute_topk_kl_loss, extract_teacher_topk_logprobs
from train_flex import Hyperparameters, Trainer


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


class _DummyHFTeacher(nn.Module):
    """Minimal HF-style CausalLM exposing .model (backbone) and .lm_head."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 32):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_size)
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def model(self, idx: torch.Tensor, use_cache: bool = False):
        h = torch.tanh(self.proj(self.emb(idx)))
        return SimpleNamespace(last_hidden_state=h)

    def forward(self, idx: torch.Tensor):
        h = self.model(idx, use_cache=False).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def _write_synthetic_token_shards(
    tmp_dir: str, num_shards: int = 2, blocks_per_shard: int = 5, block_size: int = 16
) -> np.ndarray:
    rng = np.random.default_rng(4242)
    all_tok = []
    for s in range(num_shards):
        tok = rng.integers(0, 64, size=(blocks_per_shard, block_size), dtype=np.uint16)
        tok.tofile(os.path.join(tmp_dir, f"shard_{s:04d}_tokens.bin"))
        all_tok.append(tok)
    with open(os.path.join(tmp_dir, "manifest.json"), "w") as f:
        json.dump({"block_size": block_size, "num_shards": num_shards}, f)
    return np.concatenate(all_tok, axis=0)


class TestTopKKLMath:
    def test_identical_logits_give_zero_kl(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 12, 64)
        targets = torch.randint(0, 64, (2, 12))
        targets[:, -1] = -1

        for topk in (8, 16, 64):
            t_lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            t_vals, t_idx = torch.topk(logits, k=topk, dim=-1)
            t_logp = t_vals - t_lse
            kl = compute_topk_kl_loss(logits, targets, t_idx, t_logp, temperature=1.0)
            assert torch.isfinite(kl)
            assert kl.item() < 1e-6, f"Expected ~0 KL for identical logits (topk={topk}), got {kl.item()}"

    def test_non_identical_logits_positive_and_matches_manual_k_plus_1_kl(self):
        torch.manual_seed(1)
        s_logits = torch.randn(2, 10, 64, requires_grad=True)
        t_logits = torch.randn(2, 10, 64)
        targets = torch.randint(0, 64, (2, 10))
        targets[:, -1] = -1
        temp = 1.5
        k = 12

        t_scaled = t_logits / temp
        t_lse = torch.logsumexp(t_scaled, dim=-1, keepdim=True)
        t_vals, t_idx = torch.topk(t_scaled, k=k, dim=-1)
        t_logp = t_vals - t_lse

        kl = compute_topk_kl_loss(s_logits, targets, t_idx, t_logp, temperature=temp)
        assert torch.isfinite(kl)
        assert kl.item() > 0.0

        # Manual (K+1)-category KL reference
        with torch.no_grad():
            s_scaled = s_logits.detach() / temp
            s_probs = F.softmax(s_scaled, dim=-1)
            t_probs = F.softmax(t_scaled, dim=-1)
            t_top_p = t_probs.gather(-1, t_idx)
            s_top_p = s_probs.gather(-1, t_idx)
            t_tail_p = (1.0 - t_top_p.sum(-1, keepdim=True)).clamp(min=1e-12)
            s_tail_p = (1.0 - s_top_p.sum(-1, keepdim=True)).clamp(min=1e-12)
            p_t = torch.cat([t_top_p, t_tail_p], dim=-1)
            p_s = torch.cat([s_top_p, s_tail_p], dim=-1)
            manual_per_tok = (p_t * (p_t.log() - p_s.log())).sum(dim=-1)
            valid = targets.ne(-1).float()
            expected = (manual_per_tok * valid).sum() / valid.sum()

        assert torch.allclose(kl, expected, atol=1e-5)

        # Gradient flows to student logits, and ignored positions (-1) receive zero gradient
        kl.backward()
        assert s_logits.grad is not None
        assert torch.isfinite(s_logits.grad).all()
        assert s_logits.grad[:, -1, :].abs().max().item() == 0.0
        assert s_logits.grad[:, :-1, :].abs().sum().item() > 0.0

    def test_chunked_hf_teacher_extraction_matches_full_and_keeps_teacher_frozen(self):
        torch.manual_seed(2)
        teacher = _DummyHFTeacher(vocab_size=64, hidden_size=32)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        before = {k: v.clone() for k, v in teacher.state_dict().items()}

        idx = torch.randint(0, 64, (2, 16))
        topk_idx, topk_logp = extract_teacher_topk_logprobs(
            teacher, idx, topk=16, temperature=1.2, chunk_tokens=7
        )
        assert topk_idx.shape == (2, 16, 16)
        assert topk_logp.shape == (2, 16, 16)
        assert topk_logp.dtype == torch.float32
        assert not topk_logp.requires_grad

        # Compare against unchunked full forward
        with torch.no_grad():
            full_logits = teacher(idx).logits.float() / 1.2
            full_lse = torch.logsumexp(full_logits, dim=-1, keepdim=True)
            exp_vals, exp_idx = torch.topk(full_logits, k=16, dim=-1)
            exp_logp = exp_vals - full_lse
        assert torch.equal(topk_idx, exp_idx)
        assert torch.allclose(topk_logp, exp_logp, atol=1e-5)

        # Student backward must not touch teacher params
        student = _make_tiny_gpt(kd_alpha=0.5, kd_temperature=1.2, z_loss_weight=1e-4)
        student.train()
        targets = torch.randint(0, 64, (2, 16))
        targets[:, -1] = -1
        _, loss_dict = student(idx, targets, kd_teacher_topk=(topk_idx, topk_logp))
        loss_dict["total"].backward()

        for name, p in teacher.named_parameters():
            assert p.grad is None
            assert torch.equal(p, before[name])
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in student.parameters())


class TestGPTOnlineKDIntegration:
    def test_kd_alpha_zero_matches_pure_ce_exactly(self):
        torch.manual_seed(10)
        idx = torch.randint(0, 64, (2, 12))
        targets = torch.randint(0, 64, (2, 12))
        targets[:, -1] = -1

        m_ce = _make_tiny_gpt(kd_alpha=0.0, z_loss_weight=1e-4)
        m_kd0 = _make_tiny_gpt(kd_alpha=0.0, z_loss_weight=1e-4)
        m_kd0.load_state_dict(m_ce.state_dict())
        m_ce.train()
        m_kd0.train()

        teacher = _DummyHFTeacher(vocab_size=64, hidden_size=32).eval()
        kd_topk = extract_teacher_topk_logprobs(teacher, idx, topk=16, temperature=1.0)

        _, loss_ce = m_ce(idx, targets)
        _, loss_kd0 = m_kd0(idx, targets, kd_teacher_topk=kd_topk)
        assert torch.allclose(loss_ce["total"], loss_kd0["total"], atol=1e-6)
        assert "kl_loss" not in loss_kd0

    def test_combined_loss_formula_and_eval_pure_ce(self):
        torch.manual_seed(11)
        alpha = 0.5
        temp = 1.5
        z_w = 1e-4
        model = _make_tiny_gpt(kd_alpha=alpha, kd_temperature=temp, z_loss_weight=z_w)
        teacher = _DummyHFTeacher(vocab_size=64, hidden_size=32).eval()

        idx = torch.randint(0, 64, (2, 12))
        targets = torch.randint(0, 64, (2, 12))
        targets[:, -1] = -1
        kd_topk = extract_teacher_topk_logprobs(teacher, idx, topk=16, temperature=temp)

        model.train()
        _, loss_dict = model(idx, targets, kd_teacher_topk=kd_topk)
        for key in ("ce_loss", "kl_loss", "total_loss", "z_loss", "total"):
            assert key in loss_dict
        expected_total = (
            (1.0 - alpha) * loss_dict["ce_loss"]
            + alpha * (temp * temp) * loss_dict["kl_loss"]
            + z_w * loss_dict["z_loss"]
        )
        assert torch.allclose(loss_dict["total"].detach(), expected_total, atol=1e-5)
        assert torch.allclose(loss_dict["total"].detach(), loss_dict["total_loss"], atol=1e-6)

        # Validation (model.eval()) must stay pure unmasked CE even if kd_teacher_topk is passed
        model.eval()
        with torch.no_grad():
            logits_eval, eval_loss = model(idx, targets, kd_teacher_topk=kd_topk)
            pure_ce = F.cross_entropy(logits_eval.view(-1, 64), targets.view(-1), ignore_index=-1)
        assert not isinstance(eval_loss, dict)
        assert torch.allclose(eval_loss, pure_ce, atol=1e-6)

    def test_trainer_train_step_with_frozen_kd_teacher(self):
        torch.manual_seed(12)
        student = _make_tiny_gpt(kd_alpha=0.5, kd_temperature=1.0, z_loss_weight=1e-4)
        teacher = _DummyHFTeacher(vocab_size=64, hidden_size=32).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        trainer = Trainer.__new__(Trainer)
        trainer.model = student
        trainer.raw_model = student
        trainer.model_config = student.config
        trainer.kd_teacher = teacher
        trainer.args = Hyperparameters(
            kd_teacher_model="dummy",
            kd_alpha=0.5,
            kd_temperature=1.0,
            kd_topk=16,
            kd_chunk_tokens=8,
            sequence_length=12,
            device_batch_size=2,
            grad_clip=1.0,
        )
        trainer.is_master = True
        trainer.rank = 0
        trainer.world_size = 1
        trainer.device = "cpu"
        trainer.ctx = nullcontext()
        trainer.train_accumulation_steps = 1
        trainer.target_tokens_per_step = 24
        trainer.context_schedule = []
        trainer._active_seq_length = 12
        trainer.optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda _: 1.0)

        x = torch.randint(0, 64, (2, 12))
        y = torch.randint(0, 64, (2, 12))
        y[:, -1] = -1

        class _FakeLoader:
            def next_batch(self):
                return x.clone(), y.clone()

        trainer.train_loader = _FakeLoader()
        train_loss, metrics = trainer.train_step(x, y, step=1)
        assert torch.isfinite(train_loss)
        assert isinstance(metrics, dict)
        assert "ce_loss" in metrics
        assert "kl_loss" in metrics
        assert "total_loss" in metrics


class TestTokenShardDataLoader:
    def test_alignment_boundary_crossing_ddp_and_resume(self, tmp_path):
        all_tok = _write_synthetic_token_shards(
            str(tmp_path), num_shards=2, blocks_per_shard=4, block_size=16
        )
        loader = TokenShardDataLoader(
            str(tmp_path),
            batch_size=2,
            seq_length=16,
            process_rank=0,
            num_processes=1,
            device="cpu",
        )
        assert loader.total_blocks == 8
        assert loader.ntok_total == 8 * 16

        x0, y0 = loader.next_batch()
        for i in range(2):
            assert torch.equal(x0[i], torch.from_numpy(all_tok[i].astype(np.int64)))
            assert torch.equal(y0[i, :-1], torch.from_numpy(all_tok[i, 1:].astype(np.int64)))
            assert int(y0[i, -1]) == -1

        # Cross shard boundary (blocks 2,3 then 4,5)
        loader.next_batch()
        x2, y2 = loader.next_batch()
        assert torch.equal(x2[0], torch.from_numpy(all_tok[4].astype(np.int64)))

        # DDP disjointness and exact resume determinism
        r0 = TokenShardDataLoader(str(tmp_path), 2, 16, process_rank=0, num_processes=2, device="cpu")
        r1 = TokenShardDataLoader(str(tmp_path), 2, 16, process_rank=1, num_processes=2, device="cpu")
        x0_a, _ = r0.next_batch()
        x1_a, _ = r1.next_batch()
        assert not torch.equal(x0_a, x1_a)

        saved = r0.state_dict()
        x_exp, y_exp = r0.next_batch()

        r0_resumed = TokenShardDataLoader(str(tmp_path), 2, 16, process_rank=0, num_processes=2, device="cpu")
        r0_resumed.load_state_dict(saved)
        x_got, y_got = r0_resumed.next_batch()
        assert torch.equal(x_got, x_exp)
        assert torch.equal(y_got, y_exp)
