"""Unit tests for T3: HFStreamingDataLoader prefetch, retry/backoff, and cursor checkpoint/resume."""

import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bla_gpt"))

import pytest
import torch

from data_loaders import HFDatasetConfig, HFStreamingDataLoader, _is_transient_hf_error
from train_flex import Hyperparameters, Trainer


class MockCharTokenizer:
    """Deterministic lightweight tokenizer for unit tests."""

    eos_token_id = 0
    vocab_size = 256

    def encode(self, text: str):
        return [max(1, b) for b in text.encode("utf-8")]


class DeterministicIterableDataset:
    """Mock HF IterableDataset supporting skip, take, shuffle, set_epoch, and optional faults."""

    def __init__(self, docs, fail_plan=None, delay_s=0.0):
        self._docs = list(docs)
        self._fail_plan = fail_plan  # dict: global_attempt_idx -> Exception
        self._delay_s = delay_s
        self._epoch = 0
        self._skip = 0
        self._take = None
        self._calls = {"iter_next": 0}

    def skip(self, n):
        clone = DeterministicIterableDataset(self._docs, self._fail_plan, self._delay_s)
        clone._skip = self._skip + n
        clone._take = self._take
        clone._calls = self._calls
        return clone

    def take(self, n):
        clone = DeterministicIterableDataset(self._docs, self._fail_plan, self._delay_s)
        clone._skip = self._skip
        clone._take = n
        clone._calls = self._calls
        return clone

    def shuffle(self, seed=42, buffer_size=10):
        # Keep deterministic order in mock tests while validating API compatibility
        return self

    def set_epoch(self, epoch):
        self._epoch = epoch

    def __iter__(self):
        docs = self._docs[self._skip :]
        if self._take is not None:
            docs = docs[: self._take]
        for doc in docs:
            if self._delay_s > 0:
                time.sleep(self._delay_s)
            idx = self._calls["iter_next"]
            self._calls["iter_next"] += 1
            if self._fail_plan and idx in self._fail_plan:
                raise self._fail_plan[idx]
            yield {"text": doc}


class TestPrefetchQueue:
    """Verify background prefetch thread overlaps fetching/tokenization and closes cleanly."""

    def test_prefetch_populates_queue_in_background(self, monkeypatch):
        docs = [f"Doc {i}: " + ("abcdef " * 10) for i in range(60)]
        ds = DeterministicIterableDataset(docs)

        import datasets

        monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: ds)

        cfg = HFDatasetConfig(shuffle_buffer_size=0, prefetch_batches=3)
        loader = HFStreamingDataLoader(
            cfg, MockCharTokenizer(), batch_size=2, seq_length=16,
            process_rank=0, num_processes=1, device="cpu",
        )
        try:
            assert loader._prefetch_thread is not None
            assert loader._prefetch_thread.is_alive()
            assert loader._prefetch_thread.name != threading.current_thread().name

            # Wait briefly for background thread to fill the queue ahead of consumer
            deadline = time.time() + 2.0
            while loader._prefetch_queue.qsize() < 3 and time.time() < deadline:
                time.sleep(0.01)
            assert loader._prefetch_queue.qsize() == 3

            x, y = loader.next_batch()
            assert x.shape == (2, 16)
            assert y.shape == (2, 16)
            assert (y[:, :-1] == x[:, 1:]).all()
            assert loader.ntok_total == 32
        finally:
            loader.close()
            assert loader._prefetch_thread is None

    def test_prefetch_matches_synchronous_batches_exactly(self, monkeypatch):
        docs = [f"Unique document number {i} payload xyz! " * 4 for i in range(50)]

        import datasets

        monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: DeterministicIterableDataset(docs))

        tok = MockCharTokenizer()
        sync_loader = HFStreamingDataLoader(
            HFDatasetConfig(shuffle_buffer_size=0, prefetch_batches=0),
            tok, batch_size=2, seq_length=24, process_rank=0, num_processes=1, device="cpu",
        )
        async_loader = HFStreamingDataLoader(
            HFDatasetConfig(shuffle_buffer_size=0, prefetch_batches=4),
            tok, batch_size=2, seq_length=24, process_rank=0, num_processes=1, device="cpu",
        )
        try:
            for _ in range(10):
                sx, sy = sync_loader.next_batch()
                ax, ay = async_loader.next_batch()
                assert torch.equal(sx, ax)
                assert torch.equal(sy, ay)
        finally:
            sync_loader.close()
            async_loader.close()


class TestRetryAndBackoff:
    """Verify exponential backoff retry on transient HF Hub / network errors."""

    def test_transient_error_classifier(self):
        assert _is_transient_hf_error(ConnectionError("reset")) is True
        assert _is_transient_hf_error(TimeoutError("read timed out")) is True
        assert _is_transient_hf_error(RuntimeError("HTTP 429 rate limit exceeded")) is True
        assert _is_transient_hf_error(RuntimeError("503 Service Temporarily Unavailable")) is True
        assert _is_transient_hf_error(ValueError("bad schema")) is False
        assert _is_transient_hf_error(KeyError("missing_col")) is False

    def test_stream_recovers_from_transient_errors_with_exponential_backoff(self, monkeypatch):
        docs = [f"Document-{i:03d}: " + ("hello world " * 6) for i in range(40)]
        # Fail on stream fetch calls 2 and 4 with transient network errors
        fail_plan = {
            2: ConnectionError("Connection reset by peer"),
            4: TimeoutError("HF Hub read timed out"),
        }
        shared_calls = {"iter_next": 0}

        def make_ds(*args, **kwargs):
            ds = DeterministicIterableDataset(docs, fail_plan=fail_plan)
            ds._calls = shared_calls
            return ds

        import datasets

        monkeypatch.setattr(datasets, "load_dataset", make_ds)

        sleeps = []
        tok = MockCharTokenizer()

        # Baseline without failures
        clean_loader = HFStreamingDataLoader(
            HFDatasetConfig(shuffle_buffer_size=0, prefetch_batches=0),
            tok, batch_size=2, seq_length=20, process_rank=0, num_processes=1, device="cpu",
        )
        # Swap load_dataset to clean for baseline
        monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: DeterministicIterableDataset(docs))
        clean_loader.reset()
        expected_batches = [clean_loader.next_batch() for _ in range(6)]
        clean_loader.close()

        # Now run with transient failures
        monkeypatch.setattr(datasets, "load_dataset", make_ds)
        flaky_loader = HFStreamingDataLoader(
            HFDatasetConfig(
                shuffle_buffer_size=0,
                prefetch_batches=2,
                max_retries=4,
                retry_base_delay=0.5,
                retry_max_delay=4.0,
            ),
            tok,
            batch_size=2,
            seq_length=20,
            process_rank=0,
            num_processes=1,
            sleep_fn=sleeps.append,
            device="cpu",
        )
        try:
            got_batches = [flaky_loader.next_batch() for _ in range(6)]
            assert flaky_loader.retry_count == 2
            assert sleeps == [0.5, 1.0]
            for (ex, ey), (gx, gy) in zip(expected_batches, got_batches):
                assert torch.equal(ex, gx)
                assert torch.equal(ey, gy)
        finally:
            flaky_loader.close()

    def test_exponential_backoff_doubles_and_raises_after_max_retries(self, monkeypatch):
        import datasets

        def always_fail(*args, **kwargs):
            raise ConnectionError("503 upstream down")

        monkeypatch.setattr(datasets, "load_dataset", always_fail)
        sleeps = []
        cfg = HFDatasetConfig(
            shuffle_buffer_size=0,
            prefetch_batches=0,
            max_retries=3,
            retry_base_delay=1.0,
            retry_max_delay=3.0,
        )
        with pytest.raises(ValueError, match="Failed to load dataset"):
            HFStreamingDataLoader(
                cfg, MockCharTokenizer(), batch_size=2, seq_length=16,
                process_rank=0, num_processes=1, sleep_fn=sleeps.append, device="cpu",
            )
        # 1.0, 2.0, min(3.0, 4.0)=3.0
        assert sleeps == [1.0, 2.0, 3.0]


class TestCheckpointableCursor:
    """Verify deterministic state_dict() / load_state_dict() and Trainer checkpoint wiring."""

    @pytest.mark.parametrize("prefetch_batches", [0, 4])
    def test_deterministic_resume_without_repeating_data(self, monkeypatch, prefetch_batches):
        docs = [f"Stream item #{i:04d} with unique tokens {i * 7}! " * 3 for i in range(80)]

        import datasets

        monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: DeterministicIterableDataset(docs))

        tok = MockCharTokenizer()
        cfg = HFDatasetConfig(shuffle_buffer_size=0, prefetch_batches=prefetch_batches)

        # Reference uninterrupted run for 10 batches
        ref = HFStreamingDataLoader(cfg, tok, batch_size=2, seq_length=24, process_rank=0, num_processes=1, device="cpu")
        ref_batches = [ref.next_batch() for _ in range(10)]
        ref.close()

        # Run 4 batches, save cursor (even while background thread has prefetched ahead!), then resume in a fresh loader
        loader1 = HFStreamingDataLoader(cfg, tok, batch_size=2, seq_length=24, process_rank=0, num_processes=1, device="cpu")
        first_part = [loader1.next_batch() for _ in range(4)]
        if prefetch_batches > 0:
            time.sleep(0.05)  # let background thread prefetch ahead of batch 4
        cursor = loader1.state_dict()
        loader1.close()

        loader2 = HFStreamingDataLoader(cfg, tok, batch_size=2, seq_length=24, process_rank=0, num_processes=1, device="cpu")
        loader2.load_state_dict(cursor)
        second_part = [loader2.next_batch() for _ in range(6)]
        assert loader2.ntok_total == 10 * 2 * 24
        loader2.close()

        combined = first_part + second_part
        for idx, ((rx, ry), (cx, cy)) in enumerate(zip(ref_batches, combined)):
            assert torch.equal(rx, cx), f"Mismatch in x at batch {idx}"
            assert torch.equal(ry, cy), f"Mismatch in y at batch {idx}"

    def test_trainer_save_and_load_checkpoint_restores_stream_cursor(self, monkeypatch, tmp_path):
        docs = [f"Checkpoint doc {i:03d} payload! " * 4 for i in range(60)]

        import datasets

        monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: DeterministicIterableDataset(docs))

        tok = MockCharTokenizer()
        cfg = HFDatasetConfig(shuffle_buffer_size=0, prefetch_batches=3)

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 4)

        def make_trainer(loader):
            t = Trainer.__new__(Trainer)
            t.args = Hyperparameters(keep_last_n_checkpoints=2)
            t.model_config = type("Cfg", (), {"to_dict": lambda self: {"vocab_size": 256}})()
            t.raw_model = TinyModel()
            t.optimizer = torch.optim.SGD(t.raw_model.parameters(), lr=0.01)
            t.scheduler = torch.optim.lr_scheduler.LambdaLR(t.optimizer, lambda s: 1.0)
            t.best_val_loss = 3.14
            t.logdir = str(tmp_path)
            t.device = "cpu"
            t.rank = 0
            t.world_size = 1
            t.is_master = True
            t.train_loader = loader
            return t

        loader_a = HFStreamingDataLoader(cfg, tok, batch_size=2, seq_length=20, process_rank=0, num_processes=1, device="cpu")
        trainer_a = make_trainer(loader_a)
        for _ in range(3):
            loader_a.next_batch()
        trainer_a.save_checkpoint(step=3)
        expected_next_x, expected_next_y = loader_a.next_batch()
        loader_a.close()

        loader_b = HFStreamingDataLoader(cfg, tok, batch_size=2, seq_length=20, process_rank=0, num_processes=1, device="cpu")
        trainer_b = make_trainer(loader_b)
        ckpt_path = os.path.join(str(tmp_path), "state_step000003.pt")
        loaded_step = trainer_b.load_checkpoint(ckpt_path)
        assert loaded_step == 3
        resumed_x, resumed_y = loader_b.next_batch()
        loader_b.close()

        assert torch.equal(expected_next_x, resumed_x)
        assert torch.equal(expected_next_y, resumed_y)

    def test_ddp_rank0_broadcast_avoids_multi_rank_load_dataset_calls(self, monkeypatch):
        docs = [f"DDP broadcast doc {i:03d} payload! " * 4 for i in range(40)]
        load_calls = {"count": 0}

        import datasets
        import data_loaders as dl_mod

        def fake_load_dataset(*args, **kwargs):
            load_calls["count"] += 1
            ds = DeterministicIterableDataset(docs)
            ds._ex_iterable = object()  # mark as HF-like template for caching
            return ds

        monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
        monkeypatch.setattr(
            datasets.distributed,
            "split_dataset_by_node",
            lambda ds, rank, world_size: ds,
        )

        # Simulate DDP broadcast: rank 0 produces object, rank 1 receives it
        shared = {}

        class FakeDist:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def is_initialized():
                return True

            @staticmethod
            def broadcast_object_list(obj_list, src=0):
                if obj_list[0] is not None:
                    shared["obj"] = obj_list[0]
                else:
                    obj_list[0] = shared["obj"]

        monkeypatch.setattr(dl_mod, "dist", FakeDist)

        tok = MockCharTokenizer()
        cfg = HFDatasetConfig(shuffle_buffer_size=0, prefetch_batches=0)

        loader_r0 = HFStreamingDataLoader(cfg, tok, batch_size=2, seq_length=16, process_rank=0, num_processes=2, device="cpu")
        loader_r1 = HFStreamingDataLoader(cfg, tok, batch_size=2, seq_length=16, process_rank=1, num_processes=2, device="cpu")
        assert load_calls["count"] == 1
        assert loader_r0._base_dataset_template is not None
        assert loader_r1._base_dataset_template is not None

        # Context switch should reuse cached template without calling load_dataset again
        loader_r0.set_batch_seq(1, 32)
        assert load_calls["count"] == 1
        loader_r0.close()
        loader_r1.close()
