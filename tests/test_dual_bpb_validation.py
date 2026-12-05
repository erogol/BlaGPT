"""Unit tests for T4: dual BPB validation (Atlantic-CC + FineWeb) and zero train/val overlap."""

import math
import os
import sys
from contextlib import nullcontext

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

import pytest
import torch

from data_loaders import (
    CachedHFValidationLoader,
    HFDatasetConfig,
    HFStreamingDataLoader,
    compute_bpb,
)
from train_flex import Hyperparameters, Trainer

class WordChunkTokenizer:
    """Deterministic tokenizer mapping 2-byte chunks + UTF-8 multibyte text to distinct IDs."""

    eos_token_id = 0
    vocab_size = 65535

    def encode(self, text: str):
        raw = text.encode("utf-8")
        # Group into 2-byte tokens so total_tokens != total_utf8_bytes (tests exact BPB scaling)
        out = []
        for i in range(0, len(raw), 2):
            chunk = raw[i : i + 2]
            tok = chunk[0] + (chunk[1] << 8 if len(chunk) > 1 else 0)
            out.append(max(1, tok % 60000))
        return out

class MockHFStream:
    """Mock HF IterableDataset supporting skip, take, shuffle, and multi-node split."""

    def __init__(self, docs, skip_n=0, take_n=None, rank=0, world_size=1):
        self._docs = list(docs)
        self._skip = skip_n
        self._take = take_n
        self._rank = rank
        self._world_size = world_size

    def skip(self, n):
        return MockHFStream(self._docs, self._skip + n, self._take, self._rank, self._world_size)

    def take(self, n):
        return MockHFStream(self._docs, self._skip, n, self._rank, self._world_size)

    def shuffle(self, seed=42, buffer_size=10):
        # Deterministic reverse-within-chunks to simulate buffer shuffle without leaking skipped docs
        return self

    def __iter__(self):
        sliced = self._docs[self._skip :]
        if self._take is not None:
            sliced = sliced[: self._take]
        for idx, doc in enumerate(sliced):
            if idx % self._world_size == self._rank:
                yield {"text": doc}

class TestBPBMath:
    """Verify exact tokenizer-independent BPB math: loss_nats * total_tokens / (total_utf8_bytes * ln(2))."""

    def test_exact_bpb_formula(self):
        loss_nats = 2.45
        total_tokens = 12345
        total_utf8_bytes = 54321
        expected = loss_nats * total_tokens / (total_utf8_bytes * math.log(2.0))
        assert math.isclose(compute_bpb(loss_nats, total_tokens, total_utf8_bytes), expected, rel_tol=1e-12)

    def test_bpb_tokenizer_invariance(self):
        """Same total negative log-likelihood in nats over the same UTF-8 bytes yields identical BPB across tokenizers."""
        total_bytes = 10_000
        total_nll_nats = 6_500.0
        # Tokenizer A: 2,500 tokens (4 bytes/tok), mean loss = 6500 / 2500 = 2.6 nats/tok
        bpb_a = compute_bpb(total_nll_nats / 2500, 2500, total_bytes)
        # Tokenizer B: 5,000 tokens (2 bytes/tok), mean loss = 6500 / 5000 = 1.3 nats/tok
        bpb_b = compute_bpb(total_nll_nats / 5000, 5000, total_bytes)
        assert math.isclose(bpb_a, bpb_b, rel_tol=1e-12)
        assert math.isclose(bpb_a, total_nll_nats / (total_bytes * math.log(2.0)), rel_tol=1e-12)

    def test_bpb_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            compute_bpb(2.0, 0, 100)
        with pytest.raises(ValueError):
            compute_bpb(2.0, 100, 0)

class TestZeroTrainValOverlap:
    """Verify first N Atlantic-CC docs go strictly to validation and are skipped in training."""

    def test_zero_overlap_raw_and_tokenized_including_multibyte_and_empty_rows(self, monkeypatch, tmp_path):
        # Include empty rows and multi-byte UTF-8 text to test edge cases
        atlantic_docs = [
            f"ATLANTIC_DOC_{i:04d} café naïve 日本語 payload {i * 13}."
            if i % 7 != 3
            else ""
            for i in range(60)
        ]
        n_val = 15

        import datasets
        import datasets.distributed as ddist

        monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: MockHFStream(atlantic_docs))
        monkeypatch.setattr(
            ddist,
            "split_dataset_by_node",
            lambda ds, rank, world_size: MockHFStream(ds._docs, ds._skip, ds._take, rank, world_size),
        )

        tok = WordChunkTokenizer()
        val_cfg = HFDatasetConfig(
            dataset_name="commoncrawl/atlantic-cc-v1.0",
            dataset_config="default",
            split="train",
            shuffle_buffer_size=0,
            take_samples=n_val,
            cache_tokens=True,
            cache_dir=str(tmp_path / "val_cache"),
        )
        val_loader = CachedHFValidationLoader(
            val_cfg, tok, batch_size=2, seq_length=16,
            process_rank=0, num_processes=1,
            tokenizer_backend="mock", tokenizer_name="wordchunk", device="cpu",
        )

        # Verify exact UTF-8 byte count and token count of the first n_val docs (excluding empty)
        expected_val_docs = [d for d in atlantic_docs[:n_val] if d]
        expected_val_bytes = sum(len(d.encode("utf-8")) for d in expected_val_docs)
        expected_val_tokens = sum(len(tok.encode(d)) + 1 for d in expected_val_docs)
        assert val_loader.num_docs == len(expected_val_docs)
        assert val_loader.total_utf8_bytes == expected_val_bytes
        assert val_loader.ntok_total == expected_val_tokens

        # Reload from disk cache and verify metadata persists identically
        val_loader_reloaded = CachedHFValidationLoader(
            val_cfg, tok, batch_size=2, seq_length=16,
            process_rank=0, num_processes=1,
            tokenizer_backend="mock", tokenizer_name="wordchunk", device="cpu",
        )
        assert val_loader_reloaded.total_utf8_bytes == expected_val_bytes
        assert val_loader_reloaded.ntok_total == expected_val_tokens
        assert val_loader_reloaded.num_docs == len(expected_val_docs)

        # Verify training stream skips the first n_val docs across 2 DDP ranks
        seen_train_docs = set()
        for rank in (0, 1):
            train_cfg = HFDatasetConfig(
                dataset_name="commoncrawl/atlantic-cc-v1.0",
                dataset_config="default",
                split="train",
                shuffle_buffer_size=10,
                skip_samples=n_val,
                prefetch_batches=0,
            )
            train_loader = HFStreamingDataLoader(
                train_cfg, tok, batch_size=2, seq_length=16,
                process_rank=rank, num_processes=2, device="cpu",
            )
            for ex in train_loader._dataset:
                if ex["text"]:
                    seen_train_docs.add(ex["text"])
            train_loader.close()

        val_doc_set = set(expected_val_docs)
        expected_train_set = {d for d in atlantic_docs[n_val:] if d}
        assert val_doc_set.isdisjoint(seen_train_docs)
        assert seen_train_docs == expected_train_set

class TestDualBPBValidation:
    """Verify dual cached validation (Atlantic-CC + FineWeb) in Trainer.validate_all() and logging."""

    def test_dual_validation_computes_exact_bpb_and_logs_both(self, monkeypatch, tmp_path):
        atlantic_docs = [f"Atlantic held-out doc {i}: " + ("alpha beta gamma " * 4) for i in range(25)]
        fineweb_docs = [f"FineWeb held-out doc {i}: " + ("delta epsilon zeta " * 5) for i in range(25)]

        import datasets

        def mock_load_dataset(name, config=None, split="train", streaming=True):
            if "atlantic" in name:
                return MockHFStream(atlantic_docs)
            if "fineweb" in name:
                return MockHFStream(fineweb_docs)
            raise ValueError(f"Unexpected dataset: {name}")

        monkeypatch.setattr(datasets, "load_dataset", mock_load_dataset)

        tok = WordChunkTokenizer()
        cache_dir = str(tmp_path / "dual_cache")

        atl_loader = CachedHFValidationLoader(
            HFDatasetConfig(
                dataset_name="commoncrawl/atlantic-cc-v1.0",
                dataset_config="default",
                take_samples=10,
                cache_tokens=True,
                cache_dir=cache_dir,
            ),
            tok, batch_size=2, seq_length=16, process_rank=0, num_processes=1,
            tokenizer_backend="mock", tokenizer_name="wordchunk", device="cpu",
        )
        fw_loader = CachedHFValidationLoader(
            HFDatasetConfig(
                dataset_name="HuggingFaceFW/fineweb",
                dataset_config="sample-10BT",
                take_samples=10,
                cache_tokens=True,
                cache_dir=cache_dir,
            ),
            tok, batch_size=2, seq_length=16, process_rank=0, num_processes=1,
            tokenizer_backend="mock", tokenizer_name="wordchunk", device="cpu",
        )

        # Constant-loss model returning 2.0 nats/token on every batch
        class ConstantLossModel(torch.nn.Module):
            def forward(self, x, y):
                return None, torch.tensor(2.0)

        trainer = Trainer.__new__(Trainer)
        trainer.args = Hyperparameters(num_iterations=100)
        trainer.model = ConstantLossModel()
        trainer.ctx = nullcontext()
        trainer.device = "cpu"
        trainer.val_steps = 100
        trainer.val_loader = atl_loader
        trainer.val_loaders = {"atlantic_cc": atl_loader, "fineweb": fw_loader}
        trainer.logfile = str(tmp_path / "val.log")

        primary_loss = trainer.validate()
        assert math.isclose(primary_loss, 2.0, rel_tol=1e-6)

        metrics = trainer._last_val_metrics
        assert set(metrics.keys()) == {"atlantic_cc", "fineweb"}

        expected_atl_bpb = 2.0 * atl_loader.ntok_total / (atl_loader.total_utf8_bytes * math.log(2.0))
        expected_fw_bpb = 2.0 * fw_loader.ntok_total / (fw_loader.total_utf8_bytes * math.log(2.0))
        assert math.isclose(metrics["atlantic_cc"]["bpb"], expected_atl_bpb, rel_tol=1e-12)
        assert math.isclose(metrics["fineweb"]["bpb"], expected_fw_bpb, rel_tol=1e-12)

        trainer._log_validation_results(step=10, val_loss=primary_loss, training_time_ms=1000.0, timed_steps=10)
        log_text = (tmp_path / "val.log").read_text()
        assert "val_atlantic_cc_loss:2.0000" in log_text
        assert f"val_atlantic_cc_bpb:{expected_atl_bpb:.4f}" in log_text
        assert "val_fineweb_loss:2.0000" in log_text
        assert f"val_fineweb_bpb:{expected_fw_bpb:.4f}" in log_text