"""Unit tests for bla_gpt/eval_lm_harness.py."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

from eval_lm_harness import (
    DEFAULT_TASKS,
    score_loglikelihood_batch,
    strip_orig_mod_prefix,
)


class _DummyCausalLM(torch.nn.Module):
    """Tiny causal LM that predicts token `(input_id + 1) % vocab_size` with high logit."""

    def __init__(self, vocab_size: int = 32):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, idx: torch.Tensor, targets=None):
        B, T = idx.shape
        if targets is None:
            # Mimic BlaGPT.forward optimization: only last token when targets=None
            logits = torch.zeros(B, 1, self.vocab_size, dtype=torch.float32, device=idx.device)
            return logits, None
        logits = torch.zeros(B, T, self.vocab_size, dtype=torch.float32, device=idx.device)
        next_tok = (idx + 1) % self.vocab_size
        logits.scatter_(-1, next_tok.unsqueeze(-1), 10.0)
        return logits, None


def test_strip_orig_mod_prefix():
    sd = {"_orig_mod.transformer.wte.weight": torch.zeros(2), "plain.weight": torch.ones(2)}
    clean = strip_orig_mod_prefix(sd)
    assert set(clean.keys()) == {"transformer.wte.weight", "plain.weight"}


def test_default_tasks_match_spec():
    for task in ("hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "lambada_openai", "mmlu"):
        assert task in DEFAULT_TASKS


def test_score_loglikelihood_batch_exact_greedy_and_nongreedy():
    model = _DummyCausalLM(vocab_size=32)
    # Pair 0: context [1, 2], continuation [3, 4] -> matches (id + 1) => greedy=True, high logprob
    # Pair 1: context [1, 2], continuation [9, 10] -> mismatches at 2->9 => greedy=False, lower logprob
    results = score_loglikelihood_batch(
        model,
        pairs=[([1, 2], [3, 4]), ([1, 2], [9, 10])],
        max_length=16,
        eos_token_id=0,
        device="cpu",
        autocast_dtype=None,
    )
    ll_good, greedy_good = results[0]
    ll_bad, greedy_bad = results[1]
    assert greedy_good is True
    assert greedy_bad is False
    assert ll_good > ll_bad
    assert ll_good < 0.0
