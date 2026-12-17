"""Unit tests for T31 fixes:
1. BPE newline-boundary token healing and per-sample completion logging
   in bla_gpt/eval_gen_cached.py and bla_gpt/eval_code_math.py.
2. Recency-weighted checkpoint averaging in bla_gpt/average_checkpoints.py.
3. Dense late-cooldown checkpoint saving in bla_gpt/train_flex.py.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

from average_checkpoints import (
    average_checkpoints,
    average_state_dicts,
    parse_weights,
    validate_weights,
)
from eval_code_math import (
    _generate_one_uncached,
    build_arg_parser as build_code_math_parser,
)
from eval_gen_cached import (
    _generate_with_optional_healing,
    build_arg_parser as build_gen_cached_parser,
    default_samples_path,
    restore_healed_completion,
    should_heal_code_prompt,
    strip_trailing_newlines_for_healing,
    tokenizer_merges_newline_indent,
)
from train_flex import Hyperparameters, should_save_checkpoint


class _MergingTokenizer:
    """Mock cosmo2-like tokenizer that merges '\\n' + leading spaces into one token."""

    eos_token_id = 0

    def __init__(self) -> None:
        self._vocab = {
            "def f():\n    \"\"\"doc\"\"\"": 1,
            "\n": 2,
            "    ": 3,
            "\n    ": 4,
            "return 1": 5,
            "\ndef": 6,
            "   ": 7,
            "\n   ": 8,
            "  ": 9,
            "\n  ": 10,
        }
        self._rev = {v: k for k, v in self._vocab.items()}

    def encode(self, text: str) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        if text.endswith("\n") and text[:-1] in self._vocab:
            return [self._vocab[text[:-1]], self._vocab["\n"]]
        return [1]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._rev.get(i, "") for i in ids)


class _NonMergingTokenizer(_MergingTokenizer):
    """Mock Qwen3-like tokenizer that keeps '\\n' and leading spaces separate."""

    def encode(self, text: str) -> list[int]:
        if text in ("\n    ", "\n   ", "\n  "):
            return [self._vocab["\n"], self._vocab[text[1:]]]
        return super().encode(text)


class _BoundarySensitiveDummyLM(torch.nn.Module):
    """Toy LM mimicking cosmo2 BPE boundary sensitivity:
    - After standalone '\\n' (id=2), predicts '\\ndef' (id=6) -> cut to empty by until=['\\ndef'].
    - After healed prompt ending at id=1, predicts '\\n    ' (id=4) -> 'return 1' (id=5) -> EOS (0).
    """

    def __init__(self, vocab_size: int = 16) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, idx: torch.Tensor, targets=None):
        B, T = idx.shape
        logits = torch.full((B, T, self.vocab_size), -10.0, dtype=torch.float32, device=idx.device)
        last = int(idx[0, -1].item())
        nxt = {1: 4, 4: 5, 5: 0, 2: 6, 6: 0}.get(last, 0)
        logits[0, -1, nxt] = 10.0
        return logits, None


class TestBPETokenHealingAndSampleLogging:
    def test_detect_newline_indent_merge(self):
        assert tokenizer_merges_newline_indent(_MergingTokenizer()) is True
        assert tokenizer_merges_newline_indent(_NonMergingTokenizer()) is False

    def test_should_heal_code_prompt_modes(self):
        merging = _MergingTokenizer()
        non_merging = _NonMergingTokenizer()

        assert should_heal_code_prompt("auto", "humaneval", merging) is True
        assert should_heal_code_prompt("auto", "humaneval_instruct", merging) is True
        assert should_heal_code_prompt("auto", "gsm8k", merging) is False
        assert should_heal_code_prompt("auto", "humaneval", non_merging) is False
        assert should_heal_code_prompt("on", "gsm8k", non_merging) is True
        assert should_heal_code_prompt("off", "humaneval", merging) is False
        with pytest.raises(ValueError):
            should_heal_code_prompt("invalid", "humaneval", merging)

    def test_strip_and_restore_preserves_byte_equivalence(self):
        orig = 'def f():\n    """doc"""\n'
        healed, suffix = strip_trailing_newlines_for_healing(orig)
        assert healed == 'def f():\n    """doc"""'
        assert suffix == "\n"

        raw_completion = "\n    return 1\n"
        restored = restore_healed_completion(raw_completion, suffix)
        assert restored == "    return 1\n"
        assert orig + restored == healed + raw_completion

        # If completion does not start with newline, do not strip anything
        assert restore_healed_completion("    return 1", "\n") == "    return 1"

    def test_generate_cached_and_uncached_healing_recovers_completion(self):
        tok = _MergingTokenizer()
        model = _BoundarySensitiveDummyLM()
        prompt = 'def f():\n    """doc"""\n'
        until = ["\ndef", "\n#"]

        # Unhealed hits standalone '\n' -> predicts '\ndef' -> empty after until truncation
        rec_raw_cached = _generate_with_optional_healing(
            model, tok, prompt, max_length=32, max_new=8, until=until, stop_ids={0}, device="cpu", heal_prompt=False
        )
        assert rec_raw_cached["healed"] is False
        assert rec_raw_cached["completion"] == ""

        # Healed strips trailing '\n', model emits '\n    return 1', restored cleanly to '    return 1'
        rec_healed_cached = _generate_with_optional_healing(
            model, tok, prompt, max_length=32, max_new=8, until=until, stop_ids={0}, device="cpu", heal_prompt=True
        )
        assert rec_healed_cached["healed"] is True
        assert rec_healed_cached["raw_completion"] == "\n    return 1"
        assert rec_healed_cached["completion"] == "    return 1"
        assert rec_healed_cached["num_gen_tokens"] == 2

        # Same exact behavior in eval_code_math uncached path
        rec_raw_uncached = _generate_one_uncached(
            model, tok, prompt, max_length=32, max_new=8, until=until, device="cpu", heal_prompt=False
        )
        assert rec_raw_uncached["completion"] == ""

        rec_healed_uncached = _generate_one_uncached(
            model, tok, prompt, max_length=32, max_new=8, until=until, device="cpu", heal_prompt=True
        )
        assert rec_healed_uncached["healed"] is True
        assert rec_healed_uncached["completion"] == "    return 1"

    def test_default_samples_path_and_cli_flags(self):
        assert default_samples_path("/tmp/evals/humaneval.json", None) == "/tmp/evals/samples_humaneval.json"
        assert default_samples_path("/tmp/evals/humaneval.json", "/tmp/custom.json") == "/tmp/custom.json"
        assert default_samples_path("/tmp/evals/humaneval.json", "none") is None

        args_cached = build_gen_cached_parser().parse_args(
            ["--checkpoint", "a.pt", "--task", "humaneval", "--output", "out.json", "--heal_code_prompt"]
        )
        assert args_cached.heal_code_prompt == "on"

        args_cm = build_code_math_parser().parse_args(
            ["--checkpoint", "a.pt", "--tasks", "humaneval", "--output", "out.json", "--save_samples", "s.json"]
        )
        assert args_cm.heal_code_prompt == "auto"
        assert args_cm.save_samples == "s.json"


class TestRecencyWeightedCheckpointAveraging:
    def test_parse_and_validate_weights(self):
        assert parse_weights(None, 3) == pytest.approx([1 / 3, 1 / 3, 1 / 3])
        assert parse_weights("0.10,0.20,0.70", 3) == pytest.approx([0.10, 0.20, 0.70])
        with pytest.raises(ValueError, match="sum to 1.0"):
            parse_weights("0.10,0.20,0.50", 3)
        with pytest.raises(ValueError, match="match number of checkpoints"):
            parse_weights("0.5,0.5", 3)
        with pytest.raises(ValueError, match=">= 0.0"):
            validate_weights([-0.2, 0.6, 0.6], 3)

    def test_average_state_dicts_fp32_and_non_float_buffers(self):
        sd1 = {
            "_orig_mod.w": torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
            "_orig_mod.engram.multipliers": torch.tensor([11, 22], dtype=torch.int64),
        }
        sd2 = {
            "w": torch.tensor([3.0, 4.0], dtype=torch.bfloat16),
            "engram.multipliers": torch.tensor([33, 44], dtype=torch.int64),
        }
        sd3 = {
            "w": torch.tensor([10.0, 20.0], dtype=torch.bfloat16),
            "engram.multipliers": torch.tensor([55, 66], dtype=torch.int64),
        }
        merged = average_state_dicts([sd1, sd2, sd3], weights=[0.10, 0.20, 0.70])
        assert set(merged.keys()) == {"w", "engram.multipliers"}
        assert merged["w"].dtype == torch.bfloat16
        # 0.1*1 + 0.2*3 + 0.7*10 = 7.7; 0.1*2 + 0.2*4 + 0.7*20 = 15.0
        expected = torch.tensor([7.7, 15.0], dtype=torch.bfloat16)
        assert torch.allclose(merged["w"], expected, atol=1e-2)
        assert merged["engram.multipliers"].dtype == torch.int64
        assert torch.equal(merged["engram.multipliers"], torch.tensor([55, 66], dtype=torch.int64))

    def test_average_checkpoints_streaming_disk_roundtrip(self, tmp_path):
        p1 = tmp_path / "ckpt1.pt"
        p2 = tmp_path / "ckpt2.pt"
        p3 = tmp_path / "ckpt3.pt"
        out = tmp_path / "avg.pt"

        torch.save(
            {
                "step": 16000,
                "model": {
                    "weight": torch.tensor([0.0, 10.0], dtype=torch.float32),
                    "engram.multipliers": torch.tensor([1, 2], dtype=torch.int64),
                },
            },
            p1,
        )
        torch.save(
            {
                "step": 18000,
                "model": {
                    "weight": torch.tensor([5.0, 10.0], dtype=torch.float32),
                    "engram.multipliers": torch.tensor([3, 4], dtype=torch.int64),
                },
            },
            p2,
        )
        torch.save(
            {
                "step": 19074,
                "model_config": {"n_layer": 18},
                "model": {
                    "weight": torch.tensor([10.0, 20.0], dtype=torch.float32),
                    "engram.multipliers": torch.tensor([5, 6], dtype=torch.int64),
                },
            },
            p3,
        )

        saved = average_checkpoints([str(p1), str(p2), str(p3)], str(out), weights=[0.10, 0.20, 0.70])
        loaded = torch.load(saved, map_location="cpu", weights_only=False)
        assert loaded["step"] == 19074
        assert loaded["model_config"] == {"n_layer": 18}
        assert loaded["averaged_weights"] == pytest.approx([0.10, 0.20, 0.70])
        assert torch.allclose(loaded["model"]["weight"], torch.tensor([8.0, 17.0]))
        assert torch.equal(loaded["model"]["engram.multipliers"], torch.tensor([5, 6], dtype=torch.int64))

    def test_average_checkpoints_tied_float32_weights_not_double_counted(self, tmp_path):
        """Regression test: tied float32 weights (wte/lm_head) must not alias one accumulator."""
        p1, p2, p3 = tmp_path / "t1.pt", tmp_path / "t2.pt", tmp_path / "t3.pt"
        out = tmp_path / "avg_tied.pt"
        for p, val in [(p1, 1.0), (p2, 2.0), (p3, 10.0)]:
            w = torch.tensor([val, val * 2.0], dtype=torch.float32)
            torch.save({"step": 1, "model": {"transformer.wte.weight": w, "lm_head.weight": w}}, p)

        saved = average_checkpoints([str(p1), str(p2), str(p3)], str(out), weights=[0.10, 0.20, 0.70])
        loaded = torch.load(saved, map_location="cpu", weights_only=False)["model"]
        # 0.1*1 + 0.2*2 + 0.7*10 = 7.5; 0.1*2 + 0.2*4 + 0.7*20 = 15.0
        expected = torch.tensor([7.5, 15.0], dtype=torch.float32)
        assert torch.allclose(loaded["transformer.wte.weight"], expected, atol=1e-6)
        assert torch.allclose(loaded["lm_head.weight"], expected, atol=1e-6)


class TestLateCooldownDenseCheckpointSaving:
    def test_defaults_disabled_do_not_change_existing_behavior(self):
        hp = Hyperparameters()
        assert hp.save_late_every == 0
        assert hp.save_late_frac == 0.0
        assert should_save_checkpoint(step=950, stop_now=False, save_every=500, num_iterations=1000) is False
        assert should_save_checkpoint(step=500, stop_now=False, save_every=500, num_iterations=1000) is True
        assert should_save_checkpoint(step=999, stop_now=True, save_every=500, num_iterations=1000) is True

    def test_dense_saves_only_in_final_fraction(self):
        # num_iterations=1000, save_every=500, save_late_every=50, save_late_frac=0.10 -> late_start=900
        saved_steps = [
            s
            for s in range(1, 1001)
            if should_save_checkpoint(
                step=s,
                stop_now=(s == 1000),
                save_every=500,
                num_iterations=1000,
                save_late_every=50,
                save_late_frac=0.10,
            )
        ]
        assert saved_steps == [500, 900, 950, 1000]

    def test_zero_step_not_triggered_by_late_save(self):
        assert (
            should_save_checkpoint(
                step=0,
                stop_now=False,
                save_every=0,
                num_iterations=1000,
                save_late_every=50,
                save_late_frac=1.0,
            )
            is False
        )
